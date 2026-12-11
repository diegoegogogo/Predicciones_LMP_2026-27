"""Regenera app/index.html (tabla 2026-27 y predicción de campeón) a partir de los datos actuales.

Uso (desde la raíz del proyecto):
    python scripts/generar_app_lmp.py              # usa la caché data/raw_mlb_api/
    python scripts/generar_app_lmp.py --actualizar # vuelve a descargar los datos 2026 de statsapi.mlb.com

- Reutiliza la lógica de scripts/predecir_2026_27.py (Elo histórico, reglas de puntos, siembra).
- Exporta el estado de la temporada 2026-27 y lo incrusta en app/plantilla.html.
- No modifica results/ ni data/: solo escribe app/index.html (y la caché 2026 si se usa --actualizar).
"""
import argparse
import csv
import json
import sys
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import benchmark_modelos_juego as bmj  # noqa: E402
import predecir_2026_27 as m  # noqa: E402

RAW_DIR = ROOT / "data" / "raw_mlb_api"
STANDINGS_CSV = ROOT / "data" / "standings_lmp.csv"
PLANTILLA = ROOT / "app" / "plantilla.html"
SALIDA = ROOT / "app" / "index.html"

BASE = "https://statsapi.mlb.com/api/v1"
FUENTES = {
    "2026_standings.json": f"{BASE}/standings?leagueId=132&season=2026&standingsTypes=regularSeason",
    "2026_firstHalf.json": f"{BASE}/standings?leagueId=132&season=2026&standingsTypes=firstHalf",
    "2026_secondHalf.json": f"{BASE}/standings?leagueId=132&season=2026&standingsTypes=secondHalf",
    "2026_schedule_R.json": f"{BASE}/schedule?sportId=17&leagueId=132&startDate=2026-10-01&endDate=2027-01-05&gameType=R",
}


def obtener(fname, actualizar):
    """Lee de caché o descarga (y guarda en caché) el JSON indicado."""
    path = RAW_DIR / fname
    if actualizar or not path.exists():
        req = urllib.request.Request(FUENTES[fname], headers={"User-Agent": "lmp-research-script/1.0"})
        with urllib.request.urlopen(req, timeout=25) as r:
            raw = r.read()
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return json.loads(path.read_text(encoding="utf-8"))


def exportar_estado(actualizar):
    ratings, last_idx, cur_s_idx, H, coef, intercept = m.train_historical_elo()
    std = obtener("2026_standings.json", actualizar)
    h1 = obtener("2026_firstHalf.json", actualizar)
    h2 = obtener("2026_secondHalf.json", actualizar)
    sch = obtener("2026_schedule_R.json", actualizar)

    pts_1v, w2, l2 = {}, {}, {}
    for tr in h1["records"][0]["teamRecords"]:
        pts_1v[m.norm_team(tr["team"]["name"])] = m.ESCALA_PUNTOS_10[int(tr["leagueRank"]) - 1]
    for tr in h2["records"][0]["teamRecords"]:
        eq = m.norm_team(tr["team"]["name"])
        w2[eq], l2[eq] = int(tr["wins"]), int(tr["losses"])
    gen = {}
    for tr in std["records"][0]["teamRecords"]:
        eq = m.norm_team(tr["team"]["name"])
        gen[eq] = dict(g=int(tr["wins"]), p=int(tr["losses"]), rs=int(tr["runsScored"]), ra=int(tr["runsAllowed"]))
    teams = sorted(gen)

    # Carry-over entre temporadas, igual que el pronóstico
    for eq in teams:
        if eq not in ratings:
            ratings[eq] = 1500.0
        else:
            ratings[eq] = 1500.0 + (m.CARRY_OPT ** (cur_s_idx - last_idx[eq])) * (ratings[eq] - 1500.0)

    played, sched = {}, {}
    for dt in sch["dates"]:
        for g in dt["games"]:
            pk, st = g["gamePk"], g["status"]["codedGameState"]
            item = (dt["date"], g.get("gameDate", ""), g.get("gameNumber", 1), g)
            if st in ("F", "O", "R"):
                played[pk] = item
            elif st in ("S", "P", "I", "W"):
                sched[pk] = item
    sched = {k: v for k, v in sched.items() if k not in played}

    orden = lambda kv: (kv[1][0], kv[1][1], kv[1][2], kv[0])
    for pk, (_, _, _, g) in sorted(played.items(), key=orden):
        h, a = g["teams"]["home"], g["teams"]["away"]
        ht, at = m.norm_team(h["team"]["name"]), m.norm_team(a["team"]["name"])
        rh, ra = ratings[ht], ratings[at]
        eh = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))
        sh = 1.0 if h.get("isWinner") else (0.0 if a.get("isWinner") else 0.5)
        delta = m.K_OPT * (sh - eh)
        ratings[ht], ratings[at] = rh + delta, ra - delta

    pendientes = []
    for _, (fecha, _, _, g) in sorted(sched.items(), key=orden):
        pendientes.append([m.norm_team(g["teams"]["home"]["team"]["name"]),
                           m.norm_team(g["teams"]["away"]["team"]["name"]), fecha])

    equipos = [dict(nombre=eq, ganados=gen[eq]["g"], perdidos=gen[eq]["p"], rs=gen[eq]["rs"], ra=gen[eq]["ra"],
                    pts1=pts_1v[eq], w2=w2[eq], l2=l2[eq], elo=round(float(ratings[eq]), 4)) for eq in teams]
    actualizado = max(v[0] for v in played.values())

    # Matrices N x N para los modelos del benchmark (Elo, LogReg, Gradient Boosting, Ensemble)
    n_eq = len(teams)
    mat_elo = np.zeros((n_eq, n_eq), dtype=float)
    for i, eq_h in enumerate(teams):
        for j, eq_a in enumerate(teams):
            if i != j:
                mat_elo[i, j] = 1.0 / (1.0 + np.exp(-(intercept + coef * (ratings[eq_h] - ratings[eq_a]))))

    hist_df = bmj.build_walkforward_features(pd.read_csv(m.JUEGOS_CSV))
    fcols = [
        "diff_elo", "p_elo", "win10_local", "win10_visitante", "rd10_local", "rd10_visitante",
        "rs10_local", "ra10_local", "rs10_visitante", "ra10_visitante", "win20_local", "win20_visitante",
        "rd20_local", "rd20_visitante", "rest_local", "rest_visitante", "games_local", "games_visitante",
    ]
    X_hist, y_hist = hist_df[fcols], hist_df["y"]
    logreg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
    ]).fit(X_hist, y_hist)
    gb = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=30, l2_regularization=1.0, random_state=42
    ).fit(X_hist, y_hist)

    team_hist = {eq: deque(maxlen=20) for eq in teams}
    games_cnt = {eq: 0 for eq in teams}
    for _, (_, _, _, g) in sorted(played.items(), key=orden):
        h, a = g["teams"]["home"], g["teams"]["away"]
        ht, at = m.norm_team(h["team"]["name"]), m.norm_team(a["team"]["name"])
        sh = 1.0 if h.get("isWinner") else (0.0 if a.get("isWinner") else 0.5)
        hs, as_ = float(h.get("score", 0) or 0), float(a.get("score", 0) or 0)
        if ht in team_hist:
            team_hist[ht].append((sh, hs, as_))
            games_cnt[ht] += 1
        if at in team_hist:
            team_hist[at].append((1.0 - sh, as_, hs))
            games_cnt[at] += 1

    pair_rows = []
    pair_idx = []
    for i, eq_h in enumerate(teams):
        w10_h, rs10_h, ra10_h, rd10_h = bmj._rolling_stats(team_hist[eq_h], 10)
        w20_h, _, _, rd20_h = bmj._rolling_stats(team_hist[eq_h], 20)
        for j, eq_a in enumerate(teams):
            if i == j:
                continue
            w10_a, rs10_a, ra10_a, rd10_a = bmj._rolling_stats(team_hist[eq_a], 10)
            w20_a, _, _, rd20_a = bmj._rolling_stats(team_hist[eq_a], 20)
            pair_idx.append((i, j))
            pair_rows.append({
                "diff_elo": ratings[eq_h] - ratings[eq_a],
                "p_elo": mat_elo[i, j],
                "win10_local": w10_h, "win10_visitante": w10_a,
                "rd10_local": rd10_h, "rd10_visitante": rd10_a,
                "rs10_local": rs10_h, "ra10_local": ra10_h,
                "rs10_visitante": rs10_a, "ra10_visitante": ra10_a,
                "win20_local": w20_h, "win20_visitante": w20_a,
                "rd20_local": rd20_h, "rd20_visitante": rd20_a,
                "rest_local": 1.0, "rest_visitante": 1.0,
                "games_local": games_cnt[eq_h], "games_visitante": games_cnt[eq_a],
            })

    X_pair = pd.DataFrame(pair_rows)[fcols]
    p_lr = logreg.predict_proba(X_pair)[:, 1]
    p_gb = gb.predict_proba(X_pair)[:, 1]
    mat_lr = np.zeros((n_eq, n_eq), dtype=float)
    mat_gb = np.zeros((n_eq, n_eq), dtype=float)
    for k, (i, j) in enumerate(pair_idx):
        mat_lr[i, j] = float(p_lr[k])
        mat_gb[i, j] = float(p_gb[k])
    mat_ens = 0.5 * (mat_elo + mat_lr)

    modelos = {
        "elo": np.round(mat_elo, 4).ravel().tolist(),
        "logreg": np.round(mat_lr, 4).ravel().tolist(),
        "gb": np.round(mat_gb, 4).ravel().tolist(),
        "ensemble": np.round(mat_ens, 4).ravel().tolist(),
    }

    return {"actualizado": actualizado, "n_jugados": len(played), "n_pendientes": len(pendientes),
            "coef": float(coef), "intercept": float(intercept), "escala": m.ESCALA_PUNTOS_10,
            "equipos": equipos, "pendientes": pendientes, "modelos": modelos}


def campeones():
    vistos = set()
    with open(STANDINGS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["fue_campeon"] == "1":
                vistos.add((r["temporada"], r["equipo"]))
    return [list(c) for c in sorted(vistos)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actualizar", action="store_true", help="Volver a descargar los datos 2026 de la API.")
    args = ap.parse_args()

    data = exportar_estado(args.actualizar)
    data["campeones"] = campeones()
    assert len(data["campeones"]) == 20, "Se esperaban 20 campeones en standings_lmp.csv"

    tpl = PLANTILLA.read_text(encoding="utf-8")
    assert tpl.count("/*__DATA__*/null") == 1, "La plantilla debe contener un único marcador /*__DATA__*/null"
    SALIDA.write_text(tpl.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, default=float)), encoding="utf-8")
    print(f"Datos al {data['actualizado']}: {data['n_jugados']} jugados, {data['n_pendientes']} pendientes.")
    print(f"App generada en {SALIDA}")


if __name__ == "__main__":
    main()
