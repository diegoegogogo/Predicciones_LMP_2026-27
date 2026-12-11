"""Enriquece data/standings_lmp.csv con carreras a favor, en contra y diferencia
de carreras desde la API oficial de MLB Stats (statsapi.mlb.com, leagueId=132,
sportId=17) para las 20 temporadas (2006-07 a 2025-26).

También completa el récord (ganados/perdidos/pct) faltante de 2009-10 y corrige
el intercambio entre Mochis y Mazatlán en 2011-12 detectado en Wikipedia.

Uso (desde la raíz del proyecto):
    python scripts/enriquecer_carreras_mlb_api.py

Guarda la respuesta cruda en data/raw_mlb_api/ (solo si falta cada archivo),
valida que la liga balancee en ganados/perdidos y carreras por temporada, y
actualiza data/standings_lmp.csv conservando puntos y campeones.
"""
import csv
import json
import os
import time
import unicodedata
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw_mlb_api")
CSV_PATH = os.path.join(ROOT, "data", "standings_lmp.csv")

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

BASE = "https://statsapi.mlb.com/api/v1"


def norm_team(name):
    k = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    hits = [v for key, v in CANON.items() if key in k]
    return hits[0] if len(hits) == 1 else name.strip()


def fetch_cached(filename, url):
    path = os.path.join(RAW_DIR, filename)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    req = urllib.request.Request(url, headers={"User-Agent": "lmp-research-script/1.0 (educational)"})
    with urllib.request.urlopen(req, timeout=25) as r:
        raw = r.read()
    data = json.loads(raw.decode("utf-8"))
    with open(path, "wb") as f:
        f.write(raw)
    time.sleep(0.3)
    return data


def load_api_seasons():
    os.makedirs(RAW_DIR, exist_ok=True)
    api = {}
    for y in range(2006, 2026):
        season = f"{y}-{(y + 1) % 100:02d}"
        std = fetch_cached(
            f"{y}_standings.json",
            f"{BASE}/standings?leagueId=132&season={y}&standingsTypes=regularSeason",
        )
        hit = fetch_cached(
            f"{y}_hitting.json",
            f"{BASE}/teams/stats?season={y}&sportIds=17&leagueIds=132&stats=season&group=hitting&gameType=R",
        )
        pit = fetch_cached(
            f"{y}_pitching.json",
            f"{BASE}/teams/stats?season={y}&sportIds=17&leagueIds=132&stats=season&group=pitching&gameType=R",
        )

        h_map = {
            norm_team(s["team"]["name"]): s["stat"]
            for s in (hit.get("stats", [{}])[0].get("splits", []) if hit.get("stats") else [])
        }
        p_map = {
            norm_team(s["team"]["name"]): s["stat"]
            for s in (pit.get("stats", [{}])[0].get("splits", []) if pit.get("stats") else [])
        }
        s_map = {}
        for rec in std.get("records", []):
            for tr in rec.get("teamRecords", []):
                s_map[norm_team(tr["team"]["name"])] = tr

        teams = sorted(s_map or h_map)
        for team in teams:
            if team in s_map:
                sr = s_map[team]
                rs = int(sr["runsScored"])
                ra = int(sr["runsAllowed"])
                w = int(sr["wins"])
                l = int(sr["losses"])
                fuente = "standings"
            else:
                # 2007-08 no tiene registros en standings; teams/stats sí trae la temporada completa.
                rs = int(h_map[team]["runs"])
                ra = int(p_map[team]["runs"])
                w = int(p_map[team]["wins"])
                l = int(p_map[team]["losses"])
                fuente = "teams/stats"
            api[(season, team)] = {
                "w": w,
                "l": l,
                "rs": rs,
                "ra": ra,
                "rd": rs - ra,
                "fuente": fuente,
            }
    return api


def main():
    api = load_api_seasons()
    with open(CSV_PATH, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    cambios_wl = []
    for row in rows:
        key = (row["temporada"], row["equipo"])
        if key not in api:
            raise KeyError(f"Falta en MLB Stats API: {key}")
        rec = api[key]

        row["carreras_a_favor"] = str(rec["rs"])
        row["carreras_en_contra"] = str(rec["ra"])
        row["diferencia_carreras"] = str(rec["rd"])

        w_prev, l_prev = row["ganados"], row["perdidos"]
        if w_prev == "" or l_prev == "":
            row["ganados"] = str(rec["w"])
            row["perdidos"] = str(rec["l"])
            row["pct"] = f"{rec['w'] / (rec['w'] + rec['l']):.3f}"
            cambios_wl.append(f"{key[0]} {key[1]}: vacío -> {rec['w']}-{rec['l']} ({rec['fuente']})")
        elif (int(w_prev), int(l_prev)) != (rec["w"], rec["l"]):
            row["ganados"] = str(rec["w"])
            row["perdidos"] = str(rec["l"])
            row["pct"] = f"{rec['w'] / (rec['w'] + rec['l']):.3f}"
            cambios_wl.append(
                f"{key[0]} {key[1]}: {w_prev}-{l_prev} -> {rec['w']}-{rec['l']} ({rec['fuente']})"
            )

    # Validar balance por temporada
    por_temp = {}
    for r in rows:
        por_temp.setdefault(r["temporada"], []).append(r)

    desbalances = []
    for temp, grp in sorted(por_temp.items()):
        tw = sum(int(r["ganados"]) for r in grp)
        tl = sum(int(r["perdidos"]) for r in grp)
        trs = sum(int(r["carreras_a_favor"]) for r in grp)
        tra = sum(int(r["carreras_en_contra"]) for r in grp)
        trd = sum(int(r["diferencia_carreras"]) for r in grp)
        if tw != tl or trs != tra or trd != 0:
            desbalances.append(f"{temp}: W={tw} L={tl} | RS={trs} RA={tra} | RD={trd}")

    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Filas actualizadas: {len(rows)}")
    print(f"Temporadas: {len(por_temp)}")
    print("\nCambios en ganados/perdidos:")
    for c in cambios_wl:
        print(" ", c)
    print("\nDesbalances detectados:")
    print("\n".join("  " + d for d in desbalances) or "  ninguno (todas las temporadas balancean en G-P y RS-RA)")


if __name__ == "__main__":
    main()
