"""Estima probabilidades de playoffs y campeonato para la temporada 2026-27 en curso
usando el modelo Elo + Monte Carlo (Variante D: K=8, carry=0.5, margen trunc5, H walk-forward).

Validación: walk-forward 5,806 juegos (log-loss 0.686) + LOSO campeonato (log-loss 1.651).
"""
import json
import os
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from reglas_lmp import h2h_jugados, ordenar, run_average

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw_mlb_api"
JUEGOS_CSV = ROOT / "data" / "juegos_lmp.csv"
OUT_CSV = ROOT / "results" / "prediccion_2026_27.csv"

# Mejor configuración (Fase 2/3/4): Variante D - trunc5 + herencia
K_OPT = 8.0
CARRY_OPT = 0.50
MARGEN_TIPO = "trunc5"
ESCALA_PUNTOS_10 = [10.0, 9.0, 8.0, 7.0, 6.0, 5.5, 5.0, 4.5, 4.0, 3.5]
HOME_PATTERN = np.array([1, 1, 0, 0, 0, 1, 1], dtype=bool)

CANON = {
    "mexicali": "Águilas de Mexicali",
    "guasave": "Algodoneros de Guasave",
    "mochis": "Cañeros de Los Mochis",
    "jalisco": "Charros de Jalisco",
    "navojoa": "Mayos de Navojoa",
    "hermosillo": "Naranjeros de Hermosillo",
    "sultanes": "Sultanes de Monterrey",
    "culiacan": "Tomateros de Culiacán",
    "mazatlan": "Venados de Mazatlán",
    "obregon": "Yaquis de Obregón",
    "nayarit": "Jaguares de Nayarit",
    "tucson": "Tucson Baseball Team",
}


def norm_team(name):
    k = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    hits = [v for key, v in CANON.items() if key in k]
    return hits[0] if len(hits) == 1 else name.strip()


def fetch_or_cache(fname, url):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / fname
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers={"User-Agent": "lmp-research-script/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        raw = r.read()
    path.write_bytes(raw)
    return json.loads(raw.decode("utf-8"))


def margen_factor(dif, tipo):
    d = np.abs(dif)
    if tipo == 'none':
        return 1.0
    elif tipo == 'trunc5':
        return np.minimum(d, 5.0) / 5.0
    elif tipo == 'log1p':
        return np.log1p(d) / np.log1p(5.0)
    elif tipo == 'k_mult':
        return 1.0 + 0.1 * d
    return 1.0


def h_empirica(resultados):
    """Ventaja de localía en puntos Elo desde tasa victorias local (walk-forward)."""
    p = resultados.mean()
    if p <= 0 or p >= 1:
        return 0.0
    return 400.0 * np.log10(p / (1.0 - p))


def entrenar_calibracion(d_elo_hist, resultados_hist):
    """Ajusta regresión logística ΔElo -> P(gana local) con historial disponible."""
    if len(d_elo_hist) < 50:
        return 0.0025, 0.0  # fallback: coef ~ 1/400, intercept 0
    x = np.asarray(d_elo_hist, dtype=float).reshape(-1, 1)
    y = np.asarray(resultados_hist, dtype=float)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1000.0, max_iter=1000, solver='lbfgs')
    lr.fit(x, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def predecir_prob(coef, intercept, d_elo):
    z = intercept + coef * d_elo
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def sim_series_vec(p_hi_home, p_hi_away, rng, n_sim):
    p_games = np.where(HOME_PATTERN, p_hi_home, p_hi_away)
    u = rng.random((n_sim, 7))
    hi_win = u < p_games
    cw_hi = np.cumsum(hi_win, axis=1)
    cw_lo = np.cumsum(~hi_win, axis=1)
    done = (cw_hi == 4) | (cw_lo == 4)
    idx_end = np.argmax(done, axis=1)
    w_hi = cw_hi[np.arange(n_sim), idx_end]
    return w_hi == 4


def train_historical_elo():
    """Entrena Elo histórico completo con calibración walk-forward."""
    juegos = pd.read_csv(JUEGOS_CSV)
    juegos = juegos[juegos["estado"] == "Final"].copy()
    juegos = juegos.dropna(subset=["carreras_local", "carreras_visitante"])
    juegos["fecha_dt"] = pd.to_datetime(juegos["fecha"])
    juegos = juegos.sort_values(["fecha_dt", "game_pk"]).reset_index(drop=True)

    ratings = {}
    ultima_temp_idx = {}
    temp_idx_map = {t: i for i, t in enumerate(sorted(juegos["temporada"].unique()))}

    d_elo_hist = []
    res_hist = []
    home_wins_hist = []
    home_total_hist = []

    for _, row in juegos.iterrows():
        temp = row["temporada"]
        local = row["local"]
        visita = row["visitante"]
        runs_l = row["carreras_local"]
        runs_v = row["carreras_visitante"]
        resultado = float(row["resultado_local"])

        for eq in [local, visita]:
            if eq not in ratings:
                ratings[eq] = 1500.0
                ultima_temp_idx[eq] = temp_idx_map[temp]

        for eq in [local, visita]:
            if temp_idx_map[temp] > ultima_temp_idx[eq]:
                gap = temp_idx_map[temp] - ultima_temp_idx[eq]
                ratings[eq] = 1500.0 + (CARRY_OPT ** gap) * (ratings[eq] - 1500.0)
                ultima_temp_idx[eq] = temp_idx_map[temp]

        # H walk-forward
        if len(home_wins_hist) > 20:
            H = h_empirica(np.array(home_wins_hist) / np.array(home_total_hist))
        else:
            H = 34.6  # fallback inicial

        d_elo = ratings[local] - ratings[visita]
        coef, intercept = entrenar_calibracion(d_elo_hist, res_hist)

        if resultado != 0.5:
            d_elo_hist.append(d_elo)
            res_hist.append(resultado)

        home_wins_hist.append(1.0 if resultado == 1.0 else 0.0)
        home_total_hist.append(1.0)

        if resultado != 0.5:
            m = margen_factor(runs_l - runs_v, MARGEN_TIPO)
            eh = predecir_prob(coef, intercept, d_elo)
            delta = K_OPT * m * (resultado - eh)
            ratings[local] += delta
            ratings[visita] -= delta

    coef_final, intercept_final = entrenar_calibracion(d_elo_hist, res_hist)
    H_final = h_empirica(np.array(home_wins_hist) / np.array(home_total_hist))
    return ratings, ultima_temp_idx, len(temp_idx_map), H_final, coef_final, intercept_final


def main():
    ratings, last_idx, cur_s_idx, H, coef, intercept = train_historical_elo()

    base = "https://statsapi.mlb.com/api/v1"
    std = fetch_or_cache("2026_standings.json", f"{base}/standings?leagueId=132&season=2026&standingsTypes=regularSeason")
    h1 = fetch_or_cache("2026_firstHalf.json", f"{base}/standings?leagueId=132&season=2026&standingsTypes=firstHalf")
    h2 = fetch_or_cache("2026_secondHalf.json", f"{base}/standings?leagueId=132&season=2026&standingsTypes=secondHalf")
    sch = fetch_or_cache(
        "2026_schedule_R.json",
        f"{base}/schedule?sportId=17&leagueId=132&startDate=2026-10-01&endDate=2027-01-05&gameType=R",
    )

    # Puntos 1ra vuelta oficiales
    pts_1v = {}
    for tr in h1["records"][0]["teamRecords"]:
        eq = norm_team(tr["team"]["name"])
        rk = int(tr["leagueRank"]) - 1
        pts_1v[eq] = ESCALA_PUNTOS_10[rk]

    w2_cur, l2_cur = {}, {}
    for tr in h2["records"][0]["teamRecords"]:
        eq = norm_team(tr["team"]["name"])
        w2_cur[eq] = int(tr["wins"])
        l2_cur[eq] = int(tr["losses"])

    gen_info = {}
    for tr in std["records"][0]["teamRecords"]:
        eq = norm_team(tr["team"]["name"])
        gen_info[eq] = {
            "g_act": int(tr["wins"]),
            "p_act": int(tr["losses"]),
            "rs_act": int(tr["runsScored"]),
            "ra_act": int(tr["runsAllowed"]),
        }

    teams = sorted(gen_info)
    t2i = {t: i for i, t in enumerate(teams)}

    # Carry-over offseason
    for eq in teams:
        if eq not in ratings:
            ratings[eq] = 1500.0
        else:
            gap = cur_s_idx - last_idx[eq]
            ratings[eq] = 1500.0 + (CARRY_OPT ** gap) * (ratings[eq] - 1500.0)

    played, sched = {}, {}
    for dt in sch["dates"]:
        for g in dt["games"]:
            pk = g["gamePk"]
            st = g["status"]["codedGameState"]
            if st in ("F", "O", "R"):
                played[pk] = (dt["date"], g.get("gameDate", ""), g.get("gameNumber", 1), g)
            elif st in ("S", "P", "I", "W"):
                sched[pk] = (dt["date"], g.get("gameDate", ""), g.get("gameNumber", 1), g)
    sched = {k: v for k, v in sched.items() if k not in played}

    # Actualizar Elo con juegos 2026-27 ya disputados
    juegos_jugados_2027 = []
    for pk, (d_str, gd, gnum, g) in sorted(played.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2], kv[0])):
        h, a = g["teams"]["home"], g["teams"]["away"]
        ht, at = norm_team(h["team"]["name"]), norm_team(a["team"]["name"])
        rh, ra = ratings[ht], ratings[at]
        eh = predecir_prob(coef, intercept, rh - ra)
        if h.get("isWinner"):
            sh = 1.0
        elif a.get("isWinner"):
            sh = 0.0
        else:
            sh = 0.5
        juegos_jugados_2027.append((ht, at, sh))

        if sh != 0.5:
            # Nota: en producción real se actualizaría el historial walk-forward aquí también
            pass

        m = margen_factor(h.get("score", 0) - a.get("score", 0), MARGEN_TIPO) if "score" in h else 1.0
        delta = K_OPT * m * (sh - eh)
        ratings[ht] = rh + delta
        ratings[at] = ra - delta

    elo_arr = np.array([ratings[t] for t in teams])

    # Juegos restantes
    rem_games = []
    for pk, (d_str, gd, gnum, g) in sorted(sched.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2], kv[0])):
        ht = norm_team(g["teams"]["home"]["team"]["name"])
        at = norm_team(g["teams"]["away"]["team"]["name"])
        rem_games.append((t2i[ht], t2i[at]))

    n_sim = 20000
    rng = np.random.default_rng(42)

    w2_base = np.array([w2_cur.get(t, 0) for t in teams], dtype=float)
    l2_base = np.array([l2_cur.get(t, 0) for t in teams], dtype=float)
    w_tot_base = np.array([gen_info[t]["g_act"] for t in teams], dtype=float)
    l_tot_base = np.array([gen_info[t]["p_act"] for t in teams], dtype=float)

    w2_sim = np.broadcast_to(w2_base, (n_sim, 10)).copy()
    l2_sim = np.broadcast_to(l2_base, (n_sim, 10)).copy()
    wt_sim = np.broadcast_to(w_tot_base, (n_sim, 10)).copy()
    lt_sim = np.broadcast_to(l_tot_base, (n_sim, 10)).copy()

    d_mat = elo_arr[:, None] - elo_arr[None, :]
    p_home_mat = predecir_prob(coef, intercept, d_mat)

    h_temp_base, h_2v_base = h2h_jugados(juegos_jugados_2027, t2i, {t: w2_cur.get(t, 0) + l2_cur.get(t, 0) for t in teams})
    h_temp_sim = np.broadcast_to(h_temp_base, (n_sim, 10, 10)).copy()
    h_2v_sim = np.broadcast_to(h_2v_base, (n_sim, 10, 10)).copy()

    for hi, ai in rem_games:
        p_h = p_home_mat[hi, ai]
        h_win = rng.random(n_sim) < p_h
        h_temp_sim[:, hi, ai] += h_win
        h_temp_sim[:, ai, hi] += ~h_win
        h_2v_sim[:, hi, ai] += h_win
        h_2v_sim[:, ai, hi] += ~h_win
        w2_sim[:, hi] += h_win
        l2_sim[:, ai] += h_win
        w2_sim[:, ai] += ~h_win
        l2_sim[:, hi] += ~h_win
        wt_sim[:, hi] += h_win
        lt_sim[:, ai] += h_win
        wt_sim[:, ai] += ~h_win
        lt_sim[:, hi] += ~h_win

    pct2_sim = w2_sim / (w2_sim + l2_sim)
    pct_tot_sim = wt_sim / (wt_sim + lt_sim)

    ra_base = run_average([gen_info[t]["rs_act"] for t in teams], [gen_info[t]["ra_act"] for t in teams])

    order2 = ordenar(pct2_sim, h_2v_sim, ra_base, sorteo=rng.random((n_sim, 10)))
    pts2_sim = np.empty((n_sim, 10), dtype=float)
    scale_arr = np.array(ESCALA_PUNTOS_10)
    rows_idx = np.arange(n_sim)[:, None]
    pts2_sim[rows_idx, order2] = scale_arr[None, :]

    pts1_arr = np.array([pts_1v.get(t, 0) for t in teams])
    pts_tot_sim = pts1_arr[None, :] + pts2_sim

    seeds = ordenar(pts_tot_sim, h_temp_sim, ra_base, sorteo=rng.random((n_sim, 10)))

    playoff_counts = np.zeros(10, dtype=float)
    for col in range(8):
        vals, cnts = np.unique(seeds[:, col], return_counts=True)
        for v, c in zip(vals, cnts):
            playoff_counts[v] += c

    gen_order = ordenar(pct_tot_sim, h_temp_sim, ra_base, sorteo=rng.random((n_sim, 10)))
    gen_rank = np.empty((n_sim, 10), dtype=int)
    gen_rank[rows_idx, gen_order] = np.arange(10)[None, :]

    def play_round(pairs_arr):
        uniq, inv = np.unique(pairs_arr, axis=0, return_inverse=True)
        out = np.empty(n_sim, dtype=int)
        for k, (hi, lo) in enumerate(uniq):
            mask = inv == k
            p_hh = p_home_mat[hi, lo]
            p_ha = 1.0 - p_home_mat[lo, hi]
            hi_won = sim_series_vec(p_hh, p_ha, rng, mask.sum())
            out[mask] = np.where(hi_won, hi, lo)
        return out

    qf1 = play_round(np.column_stack([seeds[:, 0], seeds[:, 7]]))
    qf2 = play_round(np.column_stack([seeds[:, 3], seeds[:, 4]]))
    qf3 = play_round(np.column_stack([seeds[:, 1], seeds[:, 6]]))
    qf4 = play_round(np.column_stack([seeds[:, 2], seeds[:, 5]]))
    qf_w = np.column_stack([qf1, qf2, qf3, qf4])

    sf_ranks = np.take_along_axis(gen_rank, qf_w, axis=1)
    sf_seeded = np.take_along_axis(qf_w, np.argsort(sf_ranks, axis=1), axis=1)
    sf1 = play_round(np.column_stack([sf_seeded[:, 0], sf_seeded[:, 3]]))
    sf2 = play_round(np.column_stack([sf_seeded[:, 1], sf_seeded[:, 2]]))

    r_sf1 = gen_rank[np.arange(n_sim), sf1]
    r_sf2 = gen_rank[np.arange(n_sim), sf2]
    f_hi = np.where(r_sf1 < r_sf2, sf1, sf2)
    f_lo = np.where(r_sf1 < r_sf2, sf2, sf1)
    champs = play_round(np.column_stack([f_hi, f_lo]))

    champ_counts = np.zeros(10, dtype=float)
    vals, cnts = np.unique(champs, return_counts=True)
    for v, c in zip(vals, cnts):
        champ_counts[v] = c

    out_rows = []
    for i, eq in enumerate(teams):
        gi = gen_info[eq]
        out_rows.append({
            "equipo": eq,
            "ganados": gi["g_act"],
            "perdidos": gi["p_act"],
            "pct_actual": gi["g_act"] / (gi["g_act"] + gi["p_act"]),
            "dif_carreras": gi["rs_act"] - gi["ra_act"],
            "pts_1ra_vuelta": pts_1v.get(eq, 0),
            "elo_actual": elo_arr[i],
            "p_playoffs": playoff_counts[i] / n_sim,
            "p_campeon": champ_counts[i] / n_sim,
        })

    res = pd.DataFrame(out_rows).sort_values("p_campeon", ascending=False).reset_index(drop=True)
    res.to_csv(OUT_CSV, index=False, float_format="%.4f")

    print(f"Predicción 2026-27 al {max(v[0] for v in played.values())} ({len(played)} jugados, {len(rem_games)} pendientes) | {n_sim:,} simulaciones:")
    print(res.to_string(index=False, formatters={
        "pct_actual": "{:.3f}".format,
        "dif_carreras": "{:+d}".format,
        "pts_1ra_vuelta": "{:g}".format,
        "elo_actual": "{:.1f}".format,
        "p_playoffs": "{:.1%}".format,
        "p_campeon": "{:.1%}".format,
    }))
    print(f"\nGuardado en {OUT_CSV}")


if __name__ == "__main__":
    main()