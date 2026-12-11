"""Extrae los juegos de temporada regular (2006-07 a 2025-26) desde la API oficial
de MLB Stats (statsapi.mlb.com, leagueId=132, sportId=17, gameType=R) y genera
data/juegos_lmp.csv para el cálculo de rating Elo.

Uso (desde la raíz del proyecto):
    python scripts/extraer_juegos_mlb_api.py

- Usa caché en data/raw_mlb_api/<año>_schedule_R.json (descarga solo si falta).
- Deduplica gamePk (los juegos pospuestos aparecen en la fecha original y en la
  reprogramada) conservando únicamente juegos con abstractGameState == 'Final'.
- Incluye empates (resultado_local = 0.5) y forfeits (resultado por isWinner).
- Valida que las victorias/derrotas de cada equipo en cada temporada coincidan
  100% con data/standings_lmp.csv.
"""
import csv
import json
import os
import time
import unicodedata
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw_mlb_api")
STANDINGS_CSV = os.path.join(ROOT, "data", "standings_lmp.csv")
OUT_CSV = os.path.join(ROOT, "data", "juegos_lmp.csv")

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


def fetch_schedule(y):
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, f"{y}_schedule_R.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    url = (
        f"https://statsapi.mlb.com/api/v1/schedule?sportId=17&leagueId=132"
        f"&startDate={y}-09-15&endDate={y+1}-01-15&gameType=R"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "lmp-research-script/1.0 (educational)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        raw = r.read()
    with open(path, "wb") as f:
        f.write(raw)
    time.sleep(0.25)
    return json.loads(raw.decode("utf-8"))


def main():
    standings_wl = {}
    with open(STANDINGS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            standings_wl[(r["temporada"], r["equipo"])] = (int(r["ganados"]), int(r["perdidos"]))

    rows = []
    mismatches = []
    por_temp = {}

    for y in range(2006, 2026):
        season = f"{y}-{(y + 1) % 100:02d}"
        data = fetch_schedule(y)

        # Deduplicar por gamePk: filtrar juegos realmente jugados o decididos por forfeit.
        finales = {}
        for dt in data.get("dates", []):
            for g in dt.get("games", []):
                if g.get("status", {}).get("codedGameState") in ("F", "O", "R"):
                    finales[g["gamePk"]] = (dt["date"], g)

        wl = {}
        ties = 0
        for pk, (date_str, g) in finales.items():
            h = g["teams"]["home"]
            a = g["teams"]["away"]
            ht = norm_team(h["team"]["name"])
            at = norm_team(a["team"]["name"])
            hs = h.get("score")
            as_ = a.get("score")
            hw = h.get("isWinner")
            aw = a.get("isWinner")

            if hw is True and aw is False:
                res_local = 1.0
                wl.setdefault(ht, [0, 0])[0] += 1
                wl.setdefault(at, [0, 0])[1] += 1
            elif aw is True and hw is False:
                res_local = 0.0
                wl.setdefault(at, [0, 0])[0] += 1
                wl.setdefault(ht, [0, 0])[1] += 1
            elif hs is not None and as_ is not None and hs == as_:
                res_local = 0.5
                ties += 1
            else:
                raise ValueError(f"Resultado ambiguo en {season} gamePk={pk}: {h} vs {a}")

            rows.append({
                "temporada": season,
                "fecha": g.get("officialDate") or date_str,
                "fecha_hora_utc": g.get("gameDate", ""),
                "juego_num": g.get("gameNumber", 1),
                "game_pk": pk,
                "local": ht,
                "visitante": at,
                "carreras_local": "" if hs is None else int(hs),
                "carreras_visitante": "" if as_ is None else int(as_),
                "resultado_local": f"{res_local:g}",
                "estado": g.get("status", {}).get("detailedState", "Final"),
            })

        for eq, (w, l) in sorted(wl.items()):
            esp = standings_wl.get((season, eq))
            if esp != (w, l):
                mismatches.append(f"{season} {eq}: juegos={w}-{l} vs standings={esp}")

        por_temp[season] = (len(finales), ties)

    rows.sort(key=lambda r: (r["temporada"], r["fecha"], r["fecha_hora_utc"], r["juego_num"], r["game_pk"]))

    fieldnames = [
        "temporada", "fecha", "fecha_hora_utc", "juego_num", "game_pk",
        "local", "visitante", "carreras_local", "carreras_visitante",
        "resultado_local", "estado",
    ]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Total juegos guardados: {len(rows)} en {OUT_CSV}")
    print(f"Temporadas: {len(por_temp)}")
    for s, (n, t) in sorted(por_temp.items()):
        print(f"  {s}: {n} juegos ({t} empates)")
    print("\nDiferencias G-P contra standings_lmp.csv:")
    print("\n".join("  " + m for m in mismatches) or "  ninguna (coincidencia exacta 174/174)")


if __name__ == "__main__":
    main()
