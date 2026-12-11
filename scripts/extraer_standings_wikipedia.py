"""Arma data/standings_lmp.csv con los standings de temporada regular de la LMP
(2006-07 a 2025-26) tomados de Wikipedia en español, con validaciones cruzadas.

Uso (desde la raíz del proyecto):
    python scripts/extraer_standings_wikipedia.py

- Descarga el wikitext de cada temporada a data/raw_wikipedia/<año>.json (solo si falta).
- ganados/perdidos = suma de primera y segunda vuelta (la tabla "General" de
  Wikipedia tiene errores en 2009-10 y 2011-12).
- Imprime todas las incidencias encontradas.
"""
import csv, json, os, re, sys, time, urllib.parse, urllib.request
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "raw_wikipedia")
OUT = os.path.join(ROOT, "data", "standings_lmp.csv")

# Temporadas cuyos ganados/perdidos de Wikipedia no son confiables: se dejan vacíos.
SIN_RECORD = {
    "2009-10": "segunda vuelta inconsistente (JJ y balance de liga no cuadran) y tabla general con errores",
}

def descargar():
    os.makedirs(D, exist_ok=True)
    for y in range(2006, 2026):
        path = os.path.join(D, f"{y}.json")
        if os.path.exists(path):
            continue
        page = f"Liga Mexicana del Pacífico {y}-{(y + 1) % 100:02d}"
        q = urllib.parse.urlencode({"action": "parse", "page": page, "prop": "wikitext",
                                    "formatversion": 2, "format": "json", "redirects": 1})
        req = urllib.request.Request(f"https://es.wikipedia.org/w/api.php?{q}",
                                     headers={"User-Agent": "lmp-research-script/1.0 (educational)"})
        data = urllib.request.urlopen(req, timeout=30).read()
        json.loads(data)["parse"]  # falla si la página no existe
        open(path, "wb").write(data)
        time.sleep(5)

descargar()

import unicodedata

CANON = {
    "mexicali": "Águilas de Mexicali", "guasave": "Algodoneros de Guasave",
    "mochis": "Cañeros de Los Mochis", "jalisco": "Charros de Jalisco",
    "navojoa": "Mayos de Navojoa", "hermosillo": "Naranjeros de Hermosillo",
    "monterrey": "Sultanes de Monterrey", "culiacan": "Tomateros de Culiacán",
    "mazatlan": "Venados de Mazatlán", "obregon": "Yaquis de Obregón",
}

def norm_team(name):
    k = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    hits = [v for key, v in CANON.items() if key in k]
    return hits[0] if len(hits) == 1 else name.strip()

def tables(wt):
    out, heading, lines, i = [], None, wt.split("\n"), 0
    while i < len(lines):
        l = lines[i]
        m = re.match(r"^(=+)\s*(.*?)\s*\1\s*$", l)
        if m:
            heading = m.group(2)
        if l.startswith("{|") and "wikitable" in l:
            j, depth = i + 1, 1
            while j < len(lines) and depth:
                if lines[j].startswith("{|"): depth += 1
                if lines[j].startswith("|}"): depth -= 1
                j += 1
            out.append((heading, lines[i:j]))
            i = j
            continue
        i += 1
    return out

def cell_text(c):
    c = c.strip()
    # quitar atributos tipo bgcolor="x"| o style=...|
    if "|" in c and not c.startswith("[["):
        head, _, rest = c.partition("|")
        if "=" in head and "[[" not in head:
            c = rest.strip()
    return c

def parse_table(lines):
    hdr = []
    for l in lines:
        if l.startswith("!"):
            for h in re.split(r"!!|\n!", l[1:]):
                hdr.append(h.split("|")[-1].strip())
    rows, cur = [], []
    for l in lines[1:]:
        if l.startswith("|-") or l.startswith("|}"):
            if cur: rows.append(cur)
            cur = []
        elif l.startswith("|"):
            cur.extend(l[1:].split("||"))
    recs = []
    for r in rows:
        cells = [cell_text(c) for c in r]
        m = re.search(r"\[\[([^\]|]+)", cells[0])
        if m:
            team = m.group(1)
        else:
            team = re.sub(r"<[^>]+>|'''?", "", cells[0]).strip()
            if not re.search(r"[A-Za-zÁ-ú]{3}", team):
                continue
        team = norm_team(team)
        vals = cells[1:]
        rec = {"equipo": team}
        for h, v in zip(hdr[1:], vals):
            rec[h.upper()] = v.replace("'", "").strip()
        recs.append(rec)
    return hdr, recs

def num(v):
    v = (v or "").strip()
    if v in ("", "-", "—"): return 0.0
    return float(v.replace(",", "."))

def champion(wt):
    m = re.search(r"'''Campeón'''\s*\n\|\s*(?:''')?\[\[([^\]|]+)", wt)
    return norm_team(m.group(1)) if m else None

rows, issues, champs = [], [], {}
for y in range(2006, 2026):
    season = f"{y}-{(y + 1) % 100:02d}"
    wt = json.load(open(f"{D}/{y}.json", encoding="utf-8"))["parse"]["wikitext"]
    wt = re.sub(r"<!--.*?-->", "", wt, flags=re.S)
    got = {}
    for h, t in tables(wt):
        key = {"Primera vuelta": "v1", "Segunda vuelta": "v2", "General": "gen",
               "Standings General": "gen", "Puntos": "pts"}.get(h)
        if key and key not in got:
            _, recs = parse_table(t)
            if recs:
                got[key] = {r["equipo"]: r for r in recs}
    champ = champion(wt)
    champs[season] = champ
    teams = sorted(got["v1"])
    if sorted(got["v2"]) != teams:
        issues.append(f"{season}: equipos distintos entre vueltas")
    for k in ("v1", "v2"):
        tg = sum(num(r["JG"]) for r in got[k].values()); tp = sum(num(r["JP"]) for r in got[k].values())
        if tg != tp:
            issues.append(f"{season} {k}: liga desbalanceada, ganados {tg:g} vs perdidos {tp:g}")
    for team in teams:
        v1, v2 = got["v1"][team], got["v2"][team]
        G = int(num(v1["JG"]) + num(v2["JG"])); P = int(num(v1["JP"]) + num(v2["JP"]))
        p1, p2 = num(v1.get("PTS") or v1.get("PUNTOS")), num(v2.get("PTS") or v2.get("PUNTOS"))
        pct = round(G / (G + P), 3)
        if season in SIN_RECORD:
            G = P = pct = None
        g = got.get("gen", {}).get(team)
        if g is None:
            issues.append(f"{season} {team}: sin tabla general; se usa suma de vueltas")
        elif G is not None and (int(num(g["JG"])), int(num(g["JP"]))) != (G, P):
            issues.append(f"{season} {team}: tabla general {int(num(g['JG']))}-{int(num(g['JP']))}, "
                          f"suma de vueltas {G}-{P} (se usa la suma)")
        if "pts" in got and team in got["pts"]:
            pt = got["pts"][team]
            if (num(pt["1V"]), num(pt["2V"])) != (p1, p2):
                issues.append(f"{season} {team}: tabla Puntos {pt['1V']}/{pt['2V']} vs vueltas {p1:g}/{p2:g} (se usan vueltas)")
        rows.append({
            "temporada": season, "equipo": team, "ganados": "" if G is None else G, "perdidos": "" if P is None else P,
            "pct": "" if pct is None else f"{pct:.3f}",
            "carreras_a_favor": "", "carreras_en_contra": "", "diferencia_carreras": "",
            "puntos_1ra_vuelta": f"{p1:g}", "puntos_2da_vuelta": f"{p2:g}",
            "fue_campeon": int(team == champ),
        })
    if champ not in teams:
        issues.append(f"{season}: campeón '{champ}' no está entre los equipos")

rows.sort(key=lambda r: (r["temporada"], r["equipo"]))
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)

per = defaultdict(int)
for r in rows: per[r["temporada"]] += 1
print("filas:", len(rows))
for s in sorted(per): print(s, per[s], "campeón:", champs[s])
for s_, why in SIN_RECORD.items():
    issues.append(f"{s_}: ganados/perdidos/pct vacíos ({why})")
print("\nINCIDENCIAS:"); print("\n".join(issues) or "ninguna")
