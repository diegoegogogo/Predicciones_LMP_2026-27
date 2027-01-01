"""LMP 2026-27 · Tabla de posiciones y predicción de campeón (Elo + Monte Carlo).

Ejecutar en local (desde la raíz del repositorio):
    streamlit run app.py

Los datos de la temporada se consultan en la API oficial de MLB Stats (liga 132).
Si la API no responde, se usa la copia local en data/raw_mlb_api/.
"""
import html
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import predecir_2026_27 as m  # noqa: E402  (lógica Elo y reglas de la temporada)
import modelos_alternativos as alt  # noqa: E402  (regresión logística y gradient boosting)
import reglas_lmp  # noqa: E402  (desempates oficiales de la LMP)
import playoffs_lmp as po  # noqa: E402  (series de postemporada)

RAW = ROOT / "data" / "raw_mlb_api"
STANDINGS_CSV = ROOT / "data" / "standings_lmp.csv"
JUEGOS_CSV = ROOT / "data" / "juegos_lmp.csv"
BASE_URL = "https://statsapi.mlb.com/api/v1"
FUENTES = {
    "2026_standings.json": f"{BASE_URL}/standings?leagueId=132&season=2026&standingsTypes=regularSeason",
    "2026_firstHalf.json": f"{BASE_URL}/standings?leagueId=132&season=2026&standingsTypes=firstHalf",
    "2026_secondHalf.json": f"{BASE_URL}/standings?leagueId=132&season=2026&standingsTypes=secondHalf",
    "2026_schedule_R.json": f"{BASE_URL}/schedule?sportId=17&leagueId=132&startDate=2026-10-01&endDate=2027-01-05&gameType=R",
    "2026_schedule_post.json": f"{BASE_URL}/schedule?sportId=17&leagueId=132&season=2026&gameType=D,L,W",
}
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
OPCIONES = {"Modelo": 0, "Gana local": 1, "Gana visitante": 2}
MODELOS = {"Elo + Monte Carlo": "elo", "Regresión logística + Monte Carlo": "logit",
           "Gradient boosting + Monte Carlo": "gb"}
SEED_BASE = 42
N_SIM_BASE = 20000

# Configuración del modelo principal (Variante D validada en Fase 2/3/4)
K_OPT = 8.0
CARRY_OPT = 0.50
MARGEN_TIPO = "trunc5"

st.set_page_config(page_title="LMP 2026-27 · Predicción", page_icon="⚾", layout="wide")


# ---------------------------------------------------------------- datos
@st.cache_data(ttl=1800, show_spinner="Consultando la API oficial de MLB Stats...")
def cargar_temporada():
    datos, origen = {}, "API oficial MLB Stats (en vivo)"
    for nombre, url in FUENTES.items():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lmp-streamlit/1.0"})
            with urllib.request.urlopen(req, timeout=25) as r:
                datos[nombre] = json.loads(r.read().decode("utf-8"))
        except Exception:
            copia = RAW / nombre
            datos[nombre] = json.loads(copia.read_text(encoding="utf-8")) if copia.exists() else {"dates": []}
            origen = "copia local (la API no respondió)"
    datos["_origen"] = origen
    return datos


@st.cache_resource(show_spinner="Entrenando el Elo con 20 temporadas (solo la primera vez)...")
def elo_historico():
    """Elo de las 20 temporadas. No depende de los datos en vivo: se lee de data/elo_historico.json si ese
    archivo corresponde a los mismos juegos y parámetros; si no, se calcula (tarda ~1.5 min) y se guarda."""
    import hashlib
    contenido = m.JUEGOS_CSV.read_bytes().replace(b"\r\n", b"\n")  # igual en Windows y en la nube
    firma = hashlib.sha256(contenido).hexdigest()[:16] + f"|K={m.K_OPT}|carry={m.CARRY_OPT}|{m.MARGEN_TIPO}"
    archivo = ROOT / "data" / "elo_historico.json"
    try:
        g = json.loads(archivo.read_text(encoding="utf-8"))
        if g.get("firma") == firma:
            return g["ratings"], g["ultima_temp"], g["n_temp"], g["H"], g["coef"], g["intercept"]
    except (OSError, ValueError, KeyError):
        pass  # sin archivo o dañado: se recalcula
    ratings, ultima, n_temp, H, coef, intercept = m.train_historical_elo()
    try:
        archivo.write_text(json.dumps({"firma": firma, "ratings": ratings, "ultima_temp": ultima, "n_temp": int(n_temp),
                                       "H": float(H), "coef": float(coef), "intercept": float(intercept)},
                                      ensure_ascii=False, default=float), encoding="utf-8")
    except OSError:
        pass  # en Streamlit Cloud el disco puede ser de solo lectura: queda en el caché del servidor
    return ratings, ultima, n_temp, H, coef, intercept


@st.cache_data(show_spinner=False)
def construir_estado(datos):
    """Estado de la temporada: Elo actualizado con los juegos jugados y juegos pendientes."""
    ratings, last_idx, cur_s_idx, H, coef, intercept = elo_historico()
    ratings, last_idx = dict(ratings), dict(last_idx)  # copias: el caché no se debe modificar
    std = datos["2026_standings.json"]
    h1 = datos["2026_firstHalf.json"]
    h2 = datos["2026_secondHalf.json"]
    sch = datos["2026_schedule_R.json"]

    pts1, w2, l2 = {}, {}, {}
    for tr in h1["records"][0]["teamRecords"]:
        pts1[m.norm_team(tr["team"]["name"])] = m.ESCALA_PUNTOS_10[int(tr["leagueRank"]) - 1]
    for tr in h2["records"][0]["teamRecords"]:
        eq = m.norm_team(tr["team"]["name"])
        w2[eq], l2[eq] = int(tr["wins"]), int(tr["losses"])
    gen = {}
    for tr in std["records"][0]["teamRecords"]:
        eq = m.norm_team(tr["team"]["name"])
        gen[eq] = dict(g=int(tr["wins"]), p=int(tr["losses"]), rs=int(tr["runsScored"]), ra=int(tr["runsAllowed"]))
    teams = sorted(gen)

    for eq in teams:  # arrastre entre temporadas, igual que el pronóstico
        if eq not in ratings:
            ratings[eq] = 1500.0
        else:
            ratings[eq] = 1500.0 + (m.CARRY_OPT ** (cur_s_idx - last_idx[eq])) * (ratings[eq] - 1500.0)

    played, sched = {}, {}
    for dt in sch["dates"]:
        for g in dt["games"]:
            pk, st_code = g["gamePk"], g["status"]["codedGameState"]
            item = (dt["date"], g.get("gameDate", ""), g.get("gameNumber", 1), g)
            if st_code in ("F", "O", "R"):
                played[pk] = item
            elif st_code in ("S", "P", "I", "W"):
                sched[pk] = item
    sched = {k: v for k, v in sched.items() if k not in played}

    orden = lambda kv: (kv[1][0], kv[1][1], kv[1][2], kv[0])  # noqa: E731
    jugados = []
    for _, (fecha, _, _, g) in sorted(played.items(), key=orden):
        h, a = g["teams"]["home"], g["teams"]["away"]
        ht, at = m.norm_team(h["team"]["name"]), m.norm_team(a["team"]["name"])
        rh, ra = ratings[ht], ratings[at]
        eh = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))
        sh = 1.0 if h.get("isWinner") else (0.0 if a.get("isWinner") else 0.5)
        jugados.append(dict(fecha=fecha, local=ht, visitante=at, y=sh,
                            cl=h.get("score", np.nan), cv=a.get("score", np.nan)))
        mf = m.margen_factor(h["score"] - a["score"], m.MARGEN_TIPO) if "score" in h and "score" in a else 1.0
        delta = m.K_OPT * mf * (sh - eh)  # Variante D: margen truncado a 5, igual que el entrenamiento
        ratings[ht], ratings[at] = rh + delta, ra - delta

    pendientes = [
        (m.norm_team(g["teams"]["home"]["team"]["name"]), m.norm_team(g["teams"]["away"]["team"]["name"]), fecha)
        for fecha, _, _, g in (v for _, v in sorted(sched.items(), key=orden))
    ]
    equipos = [dict(nombre=eq, ganados=gen[eq]["g"], perdidos=gen[eq]["p"], rs=gen[eq]["rs"], ra=gen[eq]["ra"],
                    pts1=pts1[eq], w2=w2[eq], l2=l2[eq], elo=float(ratings[eq])) for eq in teams]
    # enfrentamientos directos para el desempate oficial: toda la temporada y solo la 2.ª vuelta
    # postemporada: marcador de cada serie y cruces reales del Primer Play-off cuando la API los publica
    post = datos.get("2026_schedule_post.json", {"dates": []})
    series = po.series_postemporada(post, m.norm_team)
    cruces = {"D": {}, "L": {}, "W": {}}  # Primer Play-off, Semifinal y Final publicados por la API
    for dia in post.get("dates", []):
        for g in dia.get("games", []):
            ht, at = (m.norm_team(g["teams"][k]["team"]["name"]) for k in ("home", "away"))
            if g.get("gameType") in cruces and g.get("seriesGameNumber") == 1 and ht in teams and at in teams:
                cruces[g["gameType"]][ht] = at  # el local del juego 1 es el mejor sembrado
    completos = {"D": 4, "L": 2, "W": 1}
    cruces = {r: [[h, a] for h, a in c.items()] if len(c) == completos[r] else [] for r, c in cruces.items()}
    h2h_temp, h2h_2v = reglas_lmp.h2h_jugados([(j["local"], j["visitante"], j["y"]) for j in jugados],
                                              {t: i for i, t in enumerate(teams)},
                                              {t: w2[t] + l2[t] for t in teams})
    return {
        "actualizado": max(v[0] for v in played.values()),
        "n_jugados": len(played), "n_pendientes": len(pendientes),
        "coef": float(coef), "intercept": float(intercept), "escala": list(m.ESCALA_PUNTOS_10),
        "H": float(H), "equipos": equipos, "pendientes": pendientes, "jugados": jugados,
        "h2h_temp": h2h_temp, "h2h_2v": h2h_2v,
        "temporada_terminada": not pendientes,
        "series": [[a, b, wa, wb] for (a, b), (wa, wb) in series.items()],
        "cruces_reales": cruces["D"],
        "cruces_ronda": cruces,
    }


@st.cache_data(show_spinner=False)
def campeones_historicos():
    df = pd.read_csv(STANDINGS_CSV)
    return df[df["fue_campeon"] == 1][["temporada", "equipo"]].sort_values("temporada").reset_index(drop=True)


# ---------------------------------------------------------------- probabilidades por modelo
@st.cache_resource(show_spinner="Entrenando los modelos alternativos con la historia...")
def modelos_entrenados():
    return alt.entrenar(pd.read_csv(JUEGOS_CSV))


@st.cache_data(show_spinner=False)
def probabilidades(est, modelo):
    """Devuelve (pm, p_juegos).

    pm[i, j]: P(gana el local i contra el visitante j); se usa en playoffs.
    p_juegos: P(gana local) en cada juego pendiente de temporada regular.
    Elo: logística sobre la diferencia de Elo. Modelos alternativos: forma reciente congelada al día de corte;
    en temporada regular el descanso sale del calendario y en playoffs se asume igual para ambos equipos.
    """
    eq = est["equipos"]
    nombres = [e["nombre"] for e in eq]
    idx = {x: i for i, x in enumerate(nombres)}
    elo = np.array([e["elo"] for e in eq])
    gh = np.array([idx[h] for h, _, _ in est["pendientes"]], dtype=int)
    ga = np.array([idx[a] for _, a, _ in est["pendientes"]], dtype=int)
    if modelo == "elo":
        pm = 1.0 / (1.0 + np.exp(-(est["intercept"] + est["coef"] * (elo[:, None] - elo[None, :]))))
        return pm, pm[gh, ga]

    clf = modelos_entrenados()[modelo]
    p_elo_par = 1.0 / (1.0 + 10.0 ** ((elo[None, :] - (elo[:, None] + est["H"])) / 400.0))
    forma = alt.forma_al_corte(pd.read_csv(JUEGOS_CSV), est["jugados"])
    pares = [(nombres[i], nombres[j], None) for i in range(len(nombres)) for j in range(len(nombres))]
    cero = np.zeros(len(pares))
    pm = alt.probabilidades(clf, p_elo_par.reshape(-1), forma, pares, cero, cero).reshape(len(nombres), -1)
    if not est["pendientes"]:  # temporada regular terminada
        return pm, np.zeros(0)
    dh, da = alt.descanso_pendientes(est["jugados"], est["pendientes"])
    p_juegos = alt.probabilidades(clf, p_elo_par[gh, ga], forma, est["pendientes"], dh, da)
    return pm, p_juegos


# ---------------------------------------------------------------- simulación
@st.cache_data(show_spinner=False)
def simular(est, ov, n_sim, seed, modelo="elo"):
    """Monte Carlo de la temporada regular y playoffs (misma lógica que predecir_2026_27.py).

    ov: resultado fijado por juego pendiente (0 = modelo, 1 = gana local, 2 = gana visitante).
    En postemporada usa los cruces reales del Primer Play-off cuando la API los publica, y cada serie
    arranca del marcador que lleva.
    """
    eq = est["equipos"]
    n = len(eq)
    nombres = [e["nombre"] for e in eq]
    idx = {x: i for i, x in enumerate(nombres)}
    pm, p_juegos = probabilidades(est, modelo)
    gh = np.array([idx[h] for h, _, _ in est["pendientes"]])
    ga = np.array([idx[a] for _, a, _ in est["pendientes"]])
    ov = np.asarray(ov)
    rng = np.random.default_rng(seed)

    def base(col):
        return np.broadcast_to(np.array([e[col] for e in eq], float), (n_sim, n)).copy()

    wt, lt, w2, l2 = base("ganados"), base("perdidos"), base("w2"), base("l2")
    h_temp = np.broadcast_to(est["h2h_temp"], (n_sim, n, n)).copy()  # victorias de i sobre j
    h_2v = np.broadcast_to(est["h2h_2v"], (n_sim, n, n)).copy()
    for k in range(len(gh)):
        h, a = gh[k], ga[k]
        u = rng.random(n_sim)  # se consume siempre, para que fijar un juego no mueva al resto
        hw = (u < p_juegos[k]) if ov[k] == 0 else np.full(n_sim, ov[k] == 1)
        x = hw.astype(float)
        wt[:, h] += x; lt[:, a] += x; w2[:, h] += x; l2[:, a] += x
        wt[:, a] += 1 - x; lt[:, h] += 1 - x; w2[:, a] += 1 - x; l2[:, h] += 1 - x
        h_temp[:, h, a] += hw; h_temp[:, a, h] += ~hw
        h_2v[:, h, a] += hw; h_2v[:, a, h] += ~hw

    pct2 = w2 / (w2 + l2)
    pct_tot = wt / (wt + lt)
    pts1 = np.array([e["pts1"] for e in eq], float)
    esc = np.array(est["escala"], float)
    rows = np.arange(n_sim)[:, None]

    # desempate oficial: % G/P entre empatados -> dominio -> Run-Average (carreras reales) -> sorteo
    ra = reglas_lmp.run_average([e["rs"] for e in eq], [e["ra"] for e in eq])
    order2 = reglas_lmp.ordenar(pct2, h_2v, ra, sorteo=rng.random((n_sim, n)))  # posiciones de la 2.ª vuelta
    pts2 = np.empty((n_sim, n))
    pts2[rows, order2] = esc[None, :]

    # Standing General de puntos: siembra del Primer Play-off (1-8, 4-5, 2-7, 3-6)
    seeds = reglas_lmp.ordenar(pts1[None, :] + pts2, h_temp, ra, sorteo=rng.random((n_sim, n)))
    cruces = [(idx[h], idx[a]) for h, a in est.get("cruces_reales", [])]
    if cruces:  # cruces oficiales publicados: mandan sobre la siembra calculada
        cols = [np.full(n_sim, t) for hi, lo in cruces for t in (hi, lo)]
        seeds = np.column_stack(cols + [np.zeros(n_sim, dtype=int)] * (n - 8))
        orden_cf = [(0, 1), (2, 3), (4, 5), (6, 7)]
    else:
        orden_cf = [(0, 7), (3, 4), (1, 6), (2, 5)]  # 1-8, 4-5, 2-7, 3-6
    playoffs = np.zeros(n)
    for col in range(8):
        vals, cnts = np.unique(seeds[:, col], return_counts=True)
        playoffs[vals] += cnts

    # Standing General de G/P: re-siembra de semifinales y localía de la final
    gen_order = reglas_lmp.ordenar(pct_tot, h_temp, ra, sorteo=rng.random((n_sim, n)))
    gen_rank = np.empty((n_sim, n), dtype=int)
    gen_rank[rows, gen_order] = np.arange(n)[None, :]

    series = {(a, b): (wa, wb) for a, b, wa, wb in est.get("series", [])}

    def jugar(pairs):
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        out = np.empty(len(pairs), dtype=int)
        for k, (hi, lo) in enumerate(uniq):
            mask = inv == k
            w_hi, w_lo = po.marcador(series, nombres[hi], nombres[lo])  # serie en curso o 0-0
            gano_hi = po.sim_serie(pm[hi, lo], 1 - pm[lo, hi], rng, int(mask.sum()), w_hi, w_lo)
            out[mask] = np.where(gano_hi, hi, lo)
        return out

    qf = np.column_stack([jugar(np.column_stack([seeds[:, a], seeds[:, b]])) for a, b in orden_cf])
    ronda = est.get("cruces_ronda", {})
    fijo = lambda h, a: np.column_stack([np.full(n_sim, idx[h]), np.full(n_sim, idx[a])])  # noqa: E731
    if ronda.get("L"):  # semifinales oficiales publicadas
        sf1, sf2 = (jugar(fijo(h, a)) for h, a in ronda["L"])
    else:  # re-siembra por Standing General de G/P: 1-4 y 2-3
        sf_ranks = np.take_along_axis(gen_rank, qf, axis=1)
        sf_seed = np.take_along_axis(qf, np.argsort(sf_ranks, axis=1), axis=1)
        sf1 = jugar(np.column_stack([sf_seed[:, 0], sf_seed[:, 3]]))
        sf2 = jugar(np.column_stack([sf_seed[:, 1], sf_seed[:, 2]]))
    if ronda.get("W"):  # final oficial publicada
        champ = jugar(fijo(*ronda["W"][0]))
    else:  # abre en casa el mejor en el Standing General de G/P
        r1 = gen_rank[np.arange(n_sim), sf1]
        r2 = gen_rank[np.arange(n_sim), sf2]
        champ = jugar(np.column_stack([np.where(r1 < r2, sf1, sf2), np.where(r1 < r2, sf2, sf1)]))

    semis = np.zeros(n)
    np.add.at(semis, qf.ravel(), 1)
    final = np.zeros(n)
    np.add.at(final, sf1, 1)
    np.add.at(final, sf2, 1)
    campeon = np.zeros(n)
    np.add.at(campeon, champ, 1)
    return {"playoffs": playoffs / n_sim, "semis": semis / n_sim, "final": final / n_sim, "campeon": campeon / n_sim}


def prob_local(est, modelo="elo"):
    """Probabilidad de victoria local de cada juego pendiente, según el modelo elegido."""
    return probabilidades(est, modelo)[1]


# ---------------------------------------------------------------- tablas
def tabla_posiciones(est):
    df = pd.DataFrame(est["equipos"])
    df["pj"] = df.ganados + df.perdidos
    df["pct"] = df.ganados / df.pj
    df["pct2"] = df.w2 / (df.w2 + df.l2)
    ra = reglas_lmp.run_average(df.rs, df.ra)
    orden = reglas_lmp.ordenar(df.pct2.to_numpy(), est["h2h_2v"], ra)[0]  # desempate oficial, sin sorteo
    df["pts2"] = pd.Series(est["escala"], index=df.index[orden], dtype=float).reindex(df.index)
    df["pts_tot"] = df.pts1 + df.pts2
    pend = pd.Series([h for h, _, _ in est["pendientes"]] + [a for _, a, _ in est["pendientes"]]).value_counts()
    df["pend"] = df.nombre.map(pend).fillna(0).astype(int)
    df = df.iloc[reglas_lmp.ordenar(df.pts_tot.to_numpy(), est["h2h_temp"], ra)[0]].reset_index(drop=True)
    df.insert(0, "Pos", range(1, len(df) + 1))
    fin = est["temporada_terminada"]
    out = pd.DataFrame({
        "Pos": df.Pos, "Equipo": df.nombre, "PJ": df.pj, "G": df.ganados, "P": df.perdidos,
        "PCT": df.pct, "Dif. carreras": df.rs - df.ra,
        "Carreras/j": df.rs / df.pj, "Recibidas/j": df.ra / df.pj,
        "Pts 1.ª": df.pts1, "2.ª vuelta": df.w2.astype(str) + "-" + df.l2.astype(str),
        ("Pts 2.ª" if fin else "Pts 2.ª (prov.)"): df.pts2,
        ("Pts total" if fin else "Pts total (prov.)"): df.pts_tot,
        "Pend.": df.pend, "Elo": df.elo.round(0),
    })
    return out.drop(columns="Pend.") if fin else out


def fecha_corta(f):
    y, mes, d = f.split("-")
    return f"{int(d)} {MESES[int(mes) - 1]}"


# ---------------------------------------------------------------- estilo
# Colores oficiales por club (lista proporcionada por el autor, diciembre de 2026).
COLORES = {
    "Águilas de Mexicali": "#EE2424",
    "Algodoneros de Guasave": "#081C49",
    "Cañeros de Los Mochis": "#124635",
    "Charros de Jalisco": "#223F97",
    "Jaguares de Nayarit": "#16234D",
    "Mayos de Navojoa": "#DB1F32",
    "Naranjeros de Hermosillo": "#F15A23",
    "Tomateros de Culiacán": "#721E48",
    "Venados de Mazatlán": "#E90729",
    "Yaquis de Obregón": "#233E7E",
}
SIGLAS = {
    "Águilas de Mexicali": "MEX", "Algodoneros de Guasave": "GUA", "Cañeros de Los Mochis": "MOC",
    "Charros de Jalisco": "JAL", "Jaguares de Nayarit": "NAY", "Mayos de Navojoa": "NAV",
    "Naranjeros de Hermosillo": "HER", "Tomateros de Culiacán": "CUL", "Venados de Mazatlán": "MAZ",
    "Yaquis de Obregón": "OBR",
}
CSS = """
<style>
:root {
  --navy-900: #071426; --navy-800: #0B1C35; --navy-700: #0E2140; --line: #1E3A64;
  --text: #E8EEF7; --muted: #9FB3CF; --dim: #7D8DA6; --cyan: #4FC3F7; --red: #E5383B;
  --cond: "Barlow Condensed", "Roboto Condensed", "Arial Narrow", "Helvetica Neue", Arial, sans-serif;
}
.num {font-variant-numeric: tabular-nums;}
.nw {white-space: nowrap;}
h1.titulo-app {font-family: var(--cond); font-stretch: condensed; text-transform: uppercase; letter-spacing: .02em;
  font-size: clamp(1.45rem, 2.9vw, 2.15rem) !important; line-height: 1.1 !important; font-weight: 800;
  margin: 0 !important; padding: 0 !important;}

/* Encabezado */
.hero {background: radial-gradient(120% 140% at 100% 0%, rgba(229,56,59,.32) 0%, rgba(229,56,59,0) 45%), linear-gradient(115deg, #15305A 0%, #0A1A33 55%, #050E1D 100%);
  border: 1px solid var(--line); border-left: 4px solid var(--red); border-radius: 14px;
  padding: 16px 20px; margin: 0 0 12px 0;}
.hero-meta {display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 8px; font-size: .82rem; color: var(--muted);}
.hero-meta b {color: var(--text); font-weight: 600;}
.vivo {display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #3DDC84; margin-right: 6px;
  box-shadow: 0 0 0 3px rgba(61,220,132,.18); vertical-align: middle;}
.vivo.off {background: #F4B740; box-shadow: 0 0 0 3px rgba(244,183,64,.18);}

/* Títulos de sección */
.sec {font-family: var(--cond); font-stretch: condensed; text-transform: uppercase; letter-spacing: .08em;
  font-size: .95rem; font-weight: 700; color: var(--muted); margin: 14px 0 6px 0;}
.sec small {text-transform: none; letter-spacing: 0; font-weight: 400; color: var(--dim); font-size: .8rem; margin-left: 6px;}

/* Siglas de equipo */
.sigla {display: inline-flex; align-items: center; justify-content: center; min-width: 38px; height: 22px;
  padding: 0 5px; border-radius: 5px; font-family: var(--cond); font-stretch: condensed; font-weight: 800;
  font-size: .82rem; letter-spacing: .06em; box-shadow: inset 0 0 0 1px rgba(255,255,255,.28); margin-right: 8px;
  vertical-align: middle; flex: none;}

/* Partidos próximos */
.strip {display: flex; gap: 10px; overflow-x: auto; padding: 2px 2px 8px 2px; margin-bottom: 6px;
  scroll-snap-type: x mandatory;}
.partido {flex: 1 0 168px; scroll-snap-align: start; background: linear-gradient(160deg, #15305A 0%, #0A1830 55%, #050E1D 100%); border: 1px solid var(--line);
  border-radius: 12px; padding: 10px 12px;}
.partido-meta {display: flex; justify-content: space-between; font-size: .7rem; text-transform: uppercase;
  letter-spacing: .06em; color: var(--dim); margin-bottom: 6px;}
.lado {display: flex; align-items: center; justify-content: space-between; gap: 8px; font-size: .9rem; margin: 4px 0; color: var(--muted);}
.lado .eq {display: flex; align-items: center; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.lado strong {font-variant-numeric: tabular-nums; font-weight: 600;}
.lado.fav, .lado.fav strong {color: var(--text); font-weight: 700;}
.split {display: flex; height: 4px; border-radius: 2px; overflow: hidden; margin-top: 8px; background: var(--line);}

/* KPIs */
.kpis {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin: 4px 0 14px 0;}
@media (max-width: 1250px) {.kpis {grid-template-columns: repeat(2, minmax(0, 1fr));}}
@media (max-width: 640px) {.kpis {grid-template-columns: 1fr;}}
.kpi {background: linear-gradient(160deg, #15305A 0%, #0A1830 55%, #050E1D 100%); border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px;}
.kpi-label {font-size: .72rem; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); margin-bottom: 6px;}
.kpi-val {display: flex; align-items: center; font-family: var(--cond); font-stretch: condensed; font-weight: 700;
  font-size: 1.6rem; line-height: 1.1; color: var(--text); font-variant-numeric: tabular-nums;}
.kpi-sub {font-size: .8rem; color: var(--muted); margin-top: 5px; font-variant-numeric: tabular-nums;}

/* Leyenda de la tabla */
.leyenda {display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: .8rem; color: var(--muted); margin: 2px 0 8px 0;}
.leyenda i {display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px;}

/* Resumen del favorito */
.resumen {display: grid; grid-template-columns: minmax(220px, 1.2fr) 2fr; gap: 10px; margin: 6px 0 4px 0;}
@media (max-width: 1250px) {.resumen {grid-template-columns: 1fr;}}
.fav-card {background: linear-gradient(135deg, var(--navy-700), var(--navy-800)); border: 1px solid var(--line);
  border-radius: 12px; padding: 12px 14px;}
.fav-pct {font-family: var(--cond); font-stretch: condensed; font-size: 2.3rem; font-weight: 800; line-height: 1;
  color: #FFFFFF; text-shadow: 0 2px 12px rgba(0,0,0,.45); font-variant-numeric: tabular-nums; margin-top: 6px;}
.top3 {display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 8px;}
.top3 .item {background: linear-gradient(160deg, #15305A 0%, #0A1830 55%, #050E1D 100%); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px;}
.top3 .pos {font-size: .7rem; color: var(--dim); text-transform: uppercase; letter-spacing: .06em;}
.top3 .eqn {display: flex; align-items: center; margin: 4px 0; font-weight: 600; color: var(--text); white-space: nowrap;}
.top3 .pct {font-variant-numeric: tabular-nums; color: var(--muted); font-size: .9rem;}
.aviso-esc {background: rgba(244,183,64,.10); border: 1px solid rgba(244,183,64,.45); color: #F6D48A;
  border-radius: 10px; padding: 8px 12px; font-size: .85rem; margin: 8px 0 2px 0;}

/* Pie */
.pie {font-size: .78rem; color: var(--dim); margin-top: 6px;}
</style>
"""


def color_visible(hex_color, minimo=0.12):
    """Aclara un color muy oscuro (mezclándolo con blanco) para que se vea sobre el fondo azul marino.

    El color de referencia del club no cambia en COLORES; solo se ajusta el punto que se dibuja.
    """
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))

    def lum(c):
        lin = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    t = 0.0
    while lum([x + (1 - x) * t for x in (r, g, b)]) < minimo and t < 1:
        t += 0.05
    r, g, b = (x + (1 - x) * t for x in (r, g, b))
    return "#{:02X}{:02X}{:02X}".format(round(r * 255), round(g * 255), round(b * 255))


def css_tabla(df):
    """Estilo por celda: zona de playoffs (1-8) sombreada, 9-10 atenuados, punto de color y signo de diferencia."""
    out = pd.DataFrame("", index=df.index, columns=df.columns)
    for i, fila in df.iterrows():
        dentro = fila["Pos"] <= 8
        base = "background-color: rgba(79,195,247,0.16);" if dentro else "color: #7D8DA6;"
        out.loc[i, :] = base
        out.loc[i, "●"] = base + f" color: {color_visible(COLORES.get(fila['Equipo'], '#8FA3BF'))}; font-size: 1.3em;"
        dif = fila["Dif. carreras"]
        if dentro and dif > 0:
            out.loc[i, "Dif. carreras"] = base + " color: #7FD99B;"
        elif dentro and dif < 0:
            out.loc[i, "Dif. carreras"] = base + " color: #FF8A80;"
    return out


# ---------------------------------------------------------------- componentes visuales
def _luminancia(hex_color):
    c = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _rgb(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))


def fondo_equipos(eq1, eq2=None, fuerza=0.55):
    """Fondo degradado con el color de uno o dos clubes, fusionados sobre el azul marino.

    Con dos equipos: el primero entra por la esquina superior izquierda y el segundo por la inferior derecha,
    con una mezcla de ambos al centro. El borde también va degradado de un color al otro.
    """
    eq2 = eq2 or eq1
    c1 = color_visible(COLORES.get(eq1, "#4F6A92"), 0.07)
    c2 = color_visible(COLORES.get(eq2, "#4F6A92"), 0.07)
    (r1, g1, b1), (r2, g2, b2) = _rgb(c1), _rgb(c2)
    mezcla = f"rgba({(r1 + r2) // 2},{(g1 + g2) // 2},{(b1 + b2) // 2},{fuerza * 0.45:.2f})"
    tinte = (f"linear-gradient(140deg, rgba({r1},{g1},{b1},{fuerza}) 0%, {mezcla} 50%, "
             f"rgba({r2},{g2},{b2},{fuerza}) 100%) padding-box")
    sombra = "radial-gradient(90% 80% at 50% 50%, rgba(5,14,29,.45) 0%, rgba(5,14,29,0) 100%) padding-box"
    base = "linear-gradient(#0A1830, #0A1830) padding-box"
    borde = f"linear-gradient(140deg, {color_visible(COLORES.get(eq1, '#4F6A92'))}, {color_visible(COLORES.get(eq2, '#4F6A92'))}) border-box"
    return f"background:{sombra},{tinte},{base},{borde};border:1px solid transparent;"


def sigla(nombre):
    """Monograma tipográfico del equipo (sin logotipos), con el color del club."""
    bg = COLORES.get(nombre, "#334155")
    fg = "#FFFFFF" if 1.05 / (_luminancia(bg) + 0.05) >= 3 else "#0B1C35"
    texto = SIGLAS.get(nombre, nombre[:3].upper())
    return f'<span class="sigla" style="background:{bg};color:{fg}" title="{html.escape(nombre)}">{texto}</span>'


def corto(nombre):
    """Nombre corto del club (el apodo): 'Águilas de Mexicali' -> 'Águilas'."""
    return html.escape(nombre.split(" de ")[0])


def seccion(titulo, nota=""):
    nota = f"<small>{nota}</small>" if nota else ""
    st.markdown(f'<div class="sec">{titulo}{nota}</div>', unsafe_allow_html=True)


def tarjeta_kpi(etiqueta, valor, sub, equipo=None):
    val = (sigla(equipo) + corto(equipo)) if equipo else html.escape(str(valor))
    estilo = f' style="{fondo_equipos(equipo, fuerza=0.55)}"' if equipo else ""
    return (f'<div class="kpi"{estilo}><div class="kpi-label">{etiqueta}</div>'
            f'<div class="kpi-val">{val}</div><div class="kpi-sub">{sub}</div></div>')


def tarjeta_partido(local, visitante, fecha, p_local):
    pl, pv = p_local * 100, 100 - p_local * 100

    def lado(eq, p, fav):
        return (f'<div class="lado{" fav" if fav else ""}"><span class="eq">{sigla(eq)}{corto(eq)}</span>'
                f'<strong>{p:.1f}%</strong></div>')

    barra = (f'<div class="split"><span style="width:{pv:.1f}%;background:{color_visible(COLORES.get(visitante, "#8FA3BF"))}"></span>'
             f'<span style="width:{pl:.1f}%;background:{color_visible(COLORES.get(local, "#8FA3BF"))}"></span></div>')
    return (f'<div class="partido" style="{fondo_equipos(visitante, local, fuerza=0.72)}"><div class="partido-meta"><span>{fecha_corta(fecha)}</span><span>visita / local</span></div>'
            + lado(visitante, pv, pv > pl) + lado(local, pl, pl >= pv) + barra + '</div>')


def tarjeta_serie(hi, lo, pos_hi, pos_lo, w_hi, w_lo, p_hi, p_lo, confirmada=True):
    """Tarjeta de una serie de playoffs: arriba el mejor sembrado, con la probabilidad de ganar la serie."""

    def lado(eq, p, fav):
        return (f'<div class="lado{" fav" if fav else ""}"><span class="eq">{sigla(eq)}{corto(eq)}</span>'
                f'<strong>{p * 100:.1f}%</strong></div>')

    if max(w_hi, w_lo) >= 4:
        estado = f"terminada {w_hi}–{w_lo}"
    elif w_hi + w_lo:
        estado = f"serie {w_hi}–{w_lo}"
    else:
        estado = "por iniciar" if confirmada else "cruce por confirmar"
    barra = (f'<div class="split"><span style="width:{p_hi * 100:.1f}%;background:{color_visible(COLORES.get(hi, "#8FA3BF"))}"></span>'
             f'<span style="width:{p_lo * 100:.1f}%;background:{color_visible(COLORES.get(lo, "#8FA3BF"))}"></span></div>')
    return (f'<div class="partido" style="{fondo_equipos(hi, lo, fuerza=0.72)}"><div class="partido-meta">'
            f'<span>{pos_hi}.º vs {pos_lo}.º</span><span>{estado}</span></div>'
            + lado(hi, p_hi, p_hi >= p_lo) + lado(lo, p_lo, p_lo > p_hi) + barra + '</div>')


FASES = {"R": "Temporada regular", "D": "Primer Play-off", "L": "Semifinal", "W": "Final"}
ESTADOS = {"D": "Pospuesto", "C": "Cancelado", "I": "En juego"}


def calendario(datos, equipo):
    """Todos los juegos de un equipo (temporada regular y playoffs), con condición de local o visitante."""
    juegos = {}
    for archivo in ("2026_schedule_R.json", "2026_schedule_post.json"):
        for dia in datos.get(archivo, {}).get("dates", []):
            for g in dia["games"]:
                h, a = g["teams"]["home"], g["teams"]["away"]
                ht, at = m.norm_team(h["team"]["name"]), m.norm_team(a["team"]["name"])
                if equipo not in (ht, at):
                    continue
                cod = g["status"]["codedGameState"]
                if g["gamePk"] in juegos and juegos[g["gamePk"]]["_fin"]:
                    continue  # un juego pospuesto y reprogramado aparece dos veces: manda el que se jugó
                local = ht == equipo
                yo, el = (h, a) if local else (a, h)
                fin = cod in po.TERMINADO
                juegos[g["gamePk"]] = {
                    "_fin": fin, "Fecha": dia["date"], "Fase": FASES.get(g.get("gameType"), "Otro"),
                    "Condición": "Local" if local else "Visitante", "Rival": at if local else ht,
                    "Marcador": f'{yo.get("score", 0)}-{el.get("score", 0)}' if fin else "",
                    "Resultado": ("G" if yo.get("isWinner") else "P" if el.get("isWinner") else "E") if fin else "",
                    "Estado": "Final" if fin else ESTADOS.get(cod, "Programado"),
                }
    cols = ["Fecha", "Fase", "Condición", "Rival", "Marcador", "Resultado", "Estado"]
    return pd.DataFrame(list(juegos.values()), columns=cols).sort_values("Fecha", kind="stable").reset_index(drop=True)


def serie_proyectada(datos, tipo, hi, lo, equipo):
    """Fechas de la serie de un equipo cuando la liga aún no publica el cruce: formato 2-3-2, abre en casa el mejor sembrado."""
    fechas = {}
    for dia in datos.get("2026_schedule_post.json", {}).get("dates", []):
        for g in dia["games"]:
            if g.get("gameType") == tipo:
                fechas.setdefault(g.get("seriesGameNumber"), dia["date"])
    rival = lo if equipo == hi else hi
    filas = [{"Fecha": fechas[n], "Fase": f'{FASES[tipo]} · juego {n}',
              "Condición": "Local" if po.HOME_PATTERN[n - 1] == (equipo == hi) else "Visitante",
              "Rival": f"{rival} (por confirmar)", "Marcador": "", "Resultado": "",
              "Estado": "Programado" if n <= 4 else "Si hace falta"}
             for n in range(1, 8) if n in fechas]
    return pd.DataFrame(filas, columns=["Fecha", "Fase", "Condición", "Rival", "Marcador", "Resultado", "Estado"])


COMP = ROOT / "data" / "comparacion"


def tabla_comparacion():
    """Resultados fuera de muestra (temporadas 2017-18 a 2025-26) de Elo y de las alternativas probadas."""
    prueba = pd.read_csv(COMP / "benchmark_optimizado_prueba.csv")
    platt = pd.read_csv(COMP / "recalibracion_elo_prueba.csv")
    platt = platt[platt.modelo == "Elo + Platt walk-forward"].iloc[0]
    filas = [{"Modelo": "Elo (el que usa la app)", "Log-loss": float(prueba.loc[0, "log_loss"]),
              "Dif. vs Elo": 0.0, "IC 95 %": "—", "Temporadas mejores que Elo": "—"}]
    for _, r in prueba[prueba.modelo != "Elo"].iterrows():
        filas.append({"Modelo": "Regresión logística" if "Logistic" in r.modelo else "Gradient boosting",
                      "Log-loss": float(r.log_loss), "Dif. vs Elo": float(r.dif_vs_elo),
                      "IC 95 %": f"[{r.ic95_bajo:+.4f}, {r.ic95_alto:+.4f}]",
                      "Temporadas mejores que Elo": r.temporadas_mejor_que_elo})
    filas.append({"Modelo": "Elo + recalibración logística", "Log-loss": float(platt.log_loss),
                  "Dif. vs Elo": float(platt.dif_vs_crudo),
                  "IC 95 %": f"[{platt.ic95_bajo:+.4f}, {platt.ic95_alto:+.4f}]",
                  "Temporadas mejores que Elo": platt.temporadas_mejor_que_crudo})
    df = pd.DataFrame(filas)
    df["Veredicto"] = [
        "Referencia" if m.startswith("Elo (") else
        ("Sin diferencia significativa" if lo <= 0 <= hi else ("Peor que el Elo" if d > 0 else "Mejor que el Elo"))
        for m, d, lo, hi in zip(df.Modelo, df["Dif. vs Elo"],
                                [float(x.strip("[]").split(",")[0]) if x != "—" else 0 for x in df["IC 95 %"]],
                                [float(x.strip("[]").split(",")[1]) if x != "—" else 0 for x in df["IC 95 %"]])
    ]
    return df


def tabla_muestra_completa():
    return pd.read_csv(COMP / "benchmark_juegos_metricas.csv").rename(columns={
        "modelo": "Modelo", "juegos_evaluados": "Juegos", "log_loss": "Log-loss",
        "brier_score": "Brier", "accuracy": "Accuracy"})


# ---------------------------------------------------------------- páginas
def tablero():
    st.markdown(CSS, unsafe_allow_html=True)
    datos = cargar_temporada()
    est = construir_estado(datos)
    tabla = tabla_posiciones(est)
    base = simular(est, tuple([0] * len(est["pendientes"])), N_SIM_BASE, SEED_BASE)
    nombres = [e["nombre"] for e in est["equipos"]]
    favorito_base = nombres[int(np.argmax(base["campeon"]))]
    fin = est["temporada_terminada"]
    col_total = "Pts total" if fin else "Pts total (prov.)"
    col_pts2 = "Pts 2.ª" if fin else "Pts 2.ª (prov.)"
    datos_al = est["actualizado"]
    if fin:  # los juegos de playoffs terminados también mueven la fecha de los datos
        datos_al = max([datos_al] + [d["date"] for d in datos.get("2026_schedule_post.json", {}).get("dates", [])
                                     if any(g["status"]["codedGameState"] in po.TERMINADO for g in d["games"])])

    # Encabezado
    en_vivo = "en vivo" in datos["_origen"]
    st.markdown(
        '<div class="hero"><h1 class="titulo-app">Liga Mexicana del Pacífico · Temporada <span class="nw">2026-27</span></h1>'
        '<div class="hero-meta">'
        f'<span><span class="vivo{"" if en_vivo else " off"}"></span>{html.escape(datos["_origen"])}</span>'
        f'<span>Datos al <b class="num">{datos_al}</b></span>'
        '<span>Motor: <b>Elo + Monte Carlo</b></span></div></div>', unsafe_allow_html=True)

    # Primer Play-off (temporada terminada) o próximos partidos
    if fin:
        pos = dict(zip(tabla.Equipo, tabla.Pos))
        rondas = est.get("cruces_ronda", {})
        if rondas.get("W"):
            titulo, cruces, gana, confirmada = "Serie Final", rondas["W"], base["campeon"], True
        elif rondas.get("L"):
            titulo, cruces, gana, confirmada = "Semifinales", rondas["L"], base["final"], True
        else:
            confirmada = bool(est["cruces_reales"])
            cruces = est["cruces_reales"] or [[tabla.Equipo.iloc[a], tabla.Equipo.iloc[b]]
                                              for a, b in ((0, 7), (3, 4), (1, 6), (2, 5))]
            titulo, gana = "Primer Play-off", base["semis"]
        series = {(a, b): (wa, wb) for a, b, wa, wb in est["series"]}
        p_gana = dict(zip(nombres, gana))
        tarjetas = "".join(
            tarjeta_serie(hi, lo, pos[hi], pos[lo], *po.marcador(series, hi, lo), p_gana[hi], p_gana[lo], confirmada)
            for hi, lo in sorted(cruces, key=lambda c: pos[c[0]]))
        nota = "probabilidad de ganar la serie · a ganar 4 de 7"
        if not confirmada:
            nota += " · cruces calculados con las reglas oficiales hasta que la liga los publique"
        seccion(titulo, nota)
        st.markdown(f'<div class="strip">{tarjetas}</div>', unsafe_allow_html=True)
    elif est["pendientes"]:
        p_elo = prob_local(est)
        tarjetas = "".join(tarjeta_partido(h, a, f, p_elo[i]) for i, (h, a, f) in enumerate(est["pendientes"][:5]))
        seccion("Próximos juegos", "probabilidad de victoria según el Elo · arriba la visita, abajo el local")
        st.markdown(f'<div class="strip">{tarjetas}</div>', unsafe_allow_html=True)

    # KPIs
    lider = tabla.Equipo.iloc[0]
    ataque = tabla.sort_values("Carreras/j", ascending=False).iloc[0]
    st.markdown('<div class="kpis">' + "".join([
        (tarjeta_kpi("Temporada regular", "Terminada",
                     f'<span class="num">{est["n_jugados"]}</span> juegos · playoffs desde el 2 ene 2027') if fin else
         tarjeta_kpi("Juegos disputados", est["n_jugados"], f'<span class="num">{est["n_pendientes"]}</span> pendientes en calendario')),
        tarjeta_kpi("Líder del Standing General" if fin else "Líder provisional", None,
                    f'{html.escape(lider)} · <span class="num">{format(tabla[col_total].iloc[0], "g") if fin else int(tabla[col_total].iloc[0])}</span> pts totales', lider),
        tarjeta_kpi("Mejor ofensiva", None, f'{html.escape(ataque.Equipo)} · <span class="num">{ataque["Carreras/j"]:.2f}</span> carreras por juego', ataque.Equipo),
        (tarjeta_kpi("Campeón 2026-27", None, f'{html.escape(favorito_base)} · ganó la Serie Final', favorito_base)
         if base["campeon"].max() >= 0.9999 else
         tarjeta_kpi("Favorito al título", None, f'{html.escape(favorito_base)} · <span class="num">{base["campeon"].max():.1%}</span> de probabilidad', favorito_base)),
    ]) + '</div>', unsafe_allow_html=True)

    tab_tabla, tab_cal, tab_pred, tab_hist, tab_cmp = st.tabs(
        ["Tabla", "Calendario", "Predicción de campeón", "Histórico", "Comparación de modelos"])

    with tab_tabla:
        zona = "Clasificados a playoffs (1.º a 8.º)" if fin else "Zona de playoffs (1.º a 8.º)"
        fuera = "Eliminados (9.º y 10.º)" if fin else "Fuera de playoffs hoy"
        orden_txt = "Standing General final" if fin else "puntos totales provisionales"
        st.markdown(f'<div class="leyenda"><span><i style="background:rgba(79,195,247,.35)"></i>{zona}</span>'
                    f'<span><i style="background:#2A3A55"></i>{fuera}</span>'
                    f'<span>Orden: {orden_txt} · clic en un encabezado para reordenar</span></div>',
                    unsafe_allow_html=True)
        vista = tabla.copy()
        vista.insert(1, "●", "●")
        estilo = vista.style.apply(css_tabla, axis=None).format({
            "PCT": "{:.3f}", "Carreras/j": "{:.2f}", "Recibidas/j": "{:.2f}",
            col_pts2: "{:g}", "Pts 1.ª": "{:g}", col_total: "{:g}",
            "Dif. carreras": "{:+d}", "Elo": "{:.0f}"})
        st.dataframe(estilo, hide_index=True, height=(len(vista) + 1) * 35 + 3)
        st.caption("Standing General final: puntos oficiales de la 1.ª vuelta + puntos de la 2.ª vuelta." if fin else
                   "Puntos totales = puntos oficiales de la 1.ª vuelta + puntos de la 2.ª vuelta según la posición actual.")

    with tab_cal:
        c1, c2 = st.columns([2, 1])
        equipo = c1.selectbox("Equipo", list(tabla.Equipo), key="cal_equipo")
        cond = c2.radio("Juegos", ["Todos", "Local", "Visitante"], horizontal=True, key="cal_cond")
        cal = calendario(datos, equipo)
        proyectada = None
        if fin and not confirmada:  # cruce aún sin publicar: fechas oficiales + local/visitante con el cruce calculado
            par = next((c for c in cruces if equipo in c), None)
            if par:
                proyectada = serie_proyectada(datos, "D", par[0], par[1], equipo)
                cal = pd.concat([cal, proyectada], ignore_index=True)
        jug = cal[cal.Estado == "Final"]

        def record(df):
            return f'{(df.Resultado == "G").sum()}-{(df.Resultado == "P").sum()}'

        st.markdown('<div class="kpis">' + "".join([
            tarjeta_kpi("Récord", record(jug), f'<span class="num">{len(jug)}</span> juegos jugados'),
            tarjeta_kpi("De local", record(jug[jug["Condición"] == "Local"]), "ganados-perdidos en casa"),
            tarjeta_kpi("De visitante", record(jug[jug["Condición"] == "Visitante"]), "ganados-perdidos fuera"),
            tarjeta_kpi("Por jugar", int((cal.Estado == "Programado").sum()),
                        "juegos programados" + (" · hasta 3 más si la serie los necesita" if proyectada is not None else "")),
        ]) + '</div>', unsafe_allow_html=True)
        vista_cal = cal if cond == "Todos" else cal[cal["Condición"] == cond]
        st.dataframe(vista_cal, hide_index=True, width="stretch", height=min(len(vista_cal) + 1, 20) * 35 + 3)
        if fin and equipo not in {e for c in cruces for e in c} and not (cal.Fase != "Temporada regular").any():
            st.info(f"{equipo} quedó fuera de los playoffs.")
        st.caption("Fuente: calendario oficial de la API de MLB Stats. Los juegos pospuestos o cancelados aparecen con su estado. "
                   "Playoffs: fechas oficiales; mientras la liga no publique los cruces, el rival y la localía salen del cruce "
                   "calculado con las reglas oficiales (formato 2-3-2: el mejor sembrado es local en los juegos 1, 2, 6 y 7).")

    with tab_pred:
        if "seed" not in st.session_state:
            st.session_state.seed = SEED_BASE
        if "reset_id" not in st.session_state:
            st.session_state.reset_id = 0

        with st.container(border=True):
            nombre_modelo = st.selectbox(
                "Modelo", list(MODELOS),
                help="El Elo es el modelo principal. Los otros dos se incluyen para comparar: en pruebas fuera de "
                     "muestra no lo superan (ver la pestaña Comparación de modelos).")
            modelo = MODELOS[nombre_modelo]
            c1, c2, *c3 = st.columns([1.2, 1] if fin else [1.2, 1, 1], vertical_alignment="bottom")
            n_sim = c1.selectbox("Simulaciones", [10000, 20000, 100000], index=1)
            if c2.button("Nueva simulación", width="stretch", type="primary"):
                st.session_state.seed = int(np.random.randint(0, 10**9))
            if not fin and c3[0].button("Quitar escenarios", width="stretch"):
                st.session_state.reset_id += 1  # reinicia la tabla de juegos
        if modelo != "elo":
            st.info("Modelo de comparación: no supera al Elo en pruebas fuera de muestra. Usa el Elo más la forma "
                    "reciente (carreras y victorias de los últimos 10 y 20 juegos) y los días de descanso. " +
                    ("La forma se congela al cierre de la temporada regular; en playoffs el descanso se asume igual "
                     "para ambos equipos." if fin else
                     "La forma se congela al día de hoy para todos los juegos simulados; el descanso sale del calendario."))

        resumen = st.container()  # se llena después de leer los escenarios

        if fin:
            st.info("La temporada regular terminó: la simulación juega solo los playoffs, partiendo del marcador "
                    "de cada serie.")
            ov = tuple()
            fijados = 0
        else:
            seccion("Juegos pendientes y escenarios", "cambia el resultado de un juego para fijarlo")
            juegos = pd.DataFrame({
                "Fecha": [fecha_corta(f) for _, _, f in est["pendientes"]],
                "Local": [h for h, _, _ in est["pendientes"]],
                "Visitante": [a for _, a, _ in est["pendientes"]],
                "P(local)": prob_local(est, modelo) * 100,
                "Resultado": "Modelo",
            })
            editada = st.data_editor(
                juegos,
                key=f"juegos_{st.session_state.reset_id}",
                hide_index=True,
                disabled=["Fecha", "Local", "Visitante", "P(local)"],
                column_config={
                    "P(local)": st.column_config.NumberColumn("P(local)", format="%.1f%%"),
                    "Resultado": st.column_config.SelectboxColumn("Resultado", options=list(OPCIONES), required=True),
                },
                height=340,
            )
            ov = tuple(int(OPCIONES[r]) for r in editada["Resultado"])
            fijados = sum(1 for v in ov if v)

        cur = simular(est, ov, n_sim, st.session_state.seed, modelo)
        base_mismo_n = cur if fin else simular(est, tuple([0] * len(ov)), n_sim, SEED_BASE, modelo)
        fav = int(np.argmax(cur["campeon"]))
        top3 = np.argsort(-cur["campeon"])[:3]

        with resumen:
            items = "".join(
                f'<div class="item" style="{fondo_equipos(nombres[i], fuerza=0.55)}"><div class="pos">{k}.º</div><div class="eqn">{sigla(nombres[i])}{corto(nombres[i])}</div>'
                f'<div class="pct">{cur["campeon"][i]:.1%} campeón · '
                + (f'{cur["semis"][i]:.0%} semifinal' if fin else f'{cur["playoffs"][i]:.0%} playoffs') + '</div></div>'
                for k, i in enumerate(top3, start=1))
            st.markdown(
                f'<div class="resumen"><div class="fav-card" style="{fondo_equipos(nombres[fav], fuerza=0.7)}"><div class="kpi-label">Favorito al título · '
                f'{html.escape(nombre_modelo)}</div><div class="eqn" style="display:flex;align-items:center;font-weight:700;'
                f'font-size:1.05rem">{sigla(nombres[fav])}{html.escape(nombres[fav])}</div>'
                f'<div class="fav-pct">{cur["campeon"][fav]:.1%}</div></div>'
                f'<div class="top3">{items}</div></div>', unsafe_allow_html=True)
            if fijados:
                st.markdown(f'<div class="aviso-esc"><b>Escenario activo:</b> {fijados} resultado(s) fijado(s). '
                            'La columna <i>Cambio</i> muestra su efecto frente al modelo sin escenarios.</div>',
                            unsafe_allow_html=True)

        seccion("Probabilidades por equipo", f"{n_sim:,} simulaciones")
        tabla_pred = pd.DataFrame({
            "Equipo": nombres,
            "Playoffs": cur["playoffs"] * 100,
            "Final": cur["final"] * 100,
            "Campeón": cur["campeon"] * 100,
            "Cambio": (cur["campeon"] - base_mismo_n["campeon"]) * 100,
        })
        if fin:  # sin escenarios no hay "Cambio"; los eliminados quedan al final
            tabla_pred = tabla_pred.drop(columns="Cambio")
            tabla_pred.insert(2, "Semifinal", cur["semis"] * 100)
        orden_pred = ["Campeón", "Final", "Semifinal", "Playoffs"] if fin else "Campeón"
        tabla_pred = tabla_pred.sort_values(orden_pred, ascending=False).reset_index(drop=True)
        st.dataframe(
            tabla_pred, hide_index=True,
            column_config={
                "Playoffs": st.column_config.ProgressColumn("Playoffs (%)", format="%.1f%%", min_value=0, max_value=100),
                "Semifinal": st.column_config.NumberColumn("Llega a semifinal (%)", format="%.1f%%"),
                "Final": st.column_config.NumberColumn("Llega a la final (%)", format="%.1f%%"),
                "Campeón": st.column_config.ProgressColumn("Campeón (%)", format="%.1f%%", min_value=0, max_value=100),
                "Cambio": st.column_config.NumberColumn("Cambio vs. modelo (pp)", format="%+.2f pp"),
            },
        )
        if not fin:
            st.caption("Cambio = diferencia en puntos porcentuales frente al mismo modelo sin escenarios, con el mismo "
                       "número de simulaciones y la misma semilla. Con \"Nueva simulación\" la semilla cambia y el cambio "
                       "tiene ruido.")

        with st.expander("Probabilidad de campeón según cada modelo"):
            sin_esc = tuple([0] * len(ov))
            comp = pd.DataFrame({"Equipo": nombres})
            for etiqueta, clave in MODELOS.items():
                comp[etiqueta.replace(" + Monte Carlo", "")] = simular(est, sin_esc, N_SIM_BASE, SEED_BASE, clave)["campeon"] * 100
            comp = comp.sort_values("Elo", ascending=False).reset_index(drop=True)
            st.dataframe(comp, hide_index=True, column_config={
                c: st.column_config.NumberColumn(f"{c} (%)", format="%.1f%%") for c in comp.columns[1:]})
            st.caption(f"Sin escenarios, {N_SIM_BASE:,} simulaciones y la misma semilla para los tres modelos. "
                       "Las diferencias muestran qué tanto depende la predicción de la elección del modelo.")

        with st.expander("Cómo funciona el modelo y sus límites"):
            st.markdown("""
- **Elo por equipo:** se ajusta con las 20 temporadas (5,835 juegos) y se actualiza con los juegos ya jugados de 2026-27.
- **Probabilidad de cada juego:** una regresión logística convierte la diferencia de Elo (con ventaja de local) en probabilidad de victoria.
- **Validación de probabilidades:** probamos logística, gradient boosting y recalibración del Elo en pruebas fuera de muestra; ninguna mejora al Elo actual. Detalle en la página **Metodología**.
- **Temporada regular:** se simulan los juegos pendientes. Los puntos de 2.ª vuelta se reparten por posición (10, 9, 8, 7, 6, 5.5, 5, 4.5, 4 y 3.5) y se suman a los de la 1.ª vuelta.
- **Postemporada:** se usan los cruces oficiales cuando la API los publica y cada serie arranca del marcador que lleva.
- **Desempates (reglas oficiales, en orden y sin regresar a criterios previos):** 1.º % G/P en los juegos entre los empatados; 2.º dominio entre los clubes empatados (con 3 o más, solo si uno domina a todos, nunca si el dominio es alterno); 3.º Run-Average general, (carreras anotadas × 100) / carreras recibidas; 4.º sorteo. En una vuelta cuentan los juegos de esa vuelta; en el Standing General, los de toda la temporada. El Run-Average usa las carreras reales a la fecha, porque los juegos simulados no tienen marcador.
- **Playoffs:** clasifican los 8 primeros del Standing General de puntos (9.º y 10.º eliminados). Primer Play-off 1-8, 2-7, 3-6 y 4-5. En semifinales se cancelan los puntos y se re-siembra por el Standing General de ganados y perdidos (1-4 y 2-3); la final abre en casa del mejor en ese standing. Todas las series son a ganar 4 de 7, formato 2-3-2, iniciando en casa del mejor ubicado.
- **Validación:** dejando fuera una temporada a la vez, el modelo tiene log-loss 1.703 frente a 1.886 de la tabla por posición.
- **Límites:** solo usa resultados. No considera lesiones, rotaciones ni refuerzos. Con 20 campeones, las probabilidades son orientativas.
""")
            st.page_link(pagina_metodologia, label="Explicación completa de los modelos", icon="📘")

    with tab_hist:
        camp = campeones_historicos()
        izq, der = st.columns(2, gap="large")
        with izq:
            seccion("Campeones por temporada")
            st.dataframe(camp.rename(columns={"temporada": "Temporada", "equipo": "Campeón"}),
                         hide_index=True, height=520, width="stretch")
        titulos = camp.equipo.value_counts().rename_axis("Equipo").reset_index(name="Títulos")
        with der:
            seccion("Títulos por equipo", "2006-07 a 2025-26")
            st.dataframe(titulos, hide_index=True, width="stretch",
                         column_config={"Títulos": st.column_config.ProgressColumn(
                             "Títulos", format="%d", min_value=0, max_value=int(titulos["Títulos"].max()))})

    with tab_cmp:
        seccion("¿Mejora el Elo algún otro modelo?")
        st.markdown("No. La app sigue usando el Elo para todas las probabilidades. "
                    "Cada modelo se evalúa con la temporada siguiente, entrenado solo con temporadas anteriores.")
        st.dataframe(tabla_comparacion(), hide_index=True, column_config={
            "Log-loss": st.column_config.NumberColumn(format="%.5f"),
            "Dif. vs Elo": st.column_config.NumberColumn(format="%+.5f"),
        })
        st.caption("Prueba: temporadas 2017-18 a 2025-26 (2,855 juegos decididos), evaluada una sola vez. "
                   "Log-loss menor es mejor. El IC 95 % se calcula por bootstrap de temporadas.")
        with st.expander("Muestra completa (2009-10 a 2025-26, walk-forward)"):
            st.dataframe(tabla_muestra_completa(), hide_index=True, column_config={
                "Log-loss": st.column_config.NumberColumn(format="%.5f"),
                "Brier": st.column_config.NumberColumn(format="%.5f"),
                "Accuracy": st.column_config.NumberColumn(format="%.3f"),
            })
            st.caption("La fila de ensamble (Elo + logística) se incluye en el cálculo de muestra completa, pero no se "
                       "validó en un bloque de prueba separado. La app no la usa.")
        st.page_link(pagina_metodologia, label="Cómo funciona cada modelo", icon="📘")

    st.divider()
    st.markdown('<div class="pie">Proyecto personal de portafolio · sin fines de lucro · sin afiliación oficial con la '
                'Liga Mexicana del Pacífico ni sus clubes. Equipos representados con siglas propias, sin logotipos.</div>',
                unsafe_allow_html=True)
    st.page_link(pagina_aviso, label="Aviso de privacidad y nota del proyecto", icon="🔒")


def aviso():
    st.title("Aviso de privacidad y nota del proyecto")
    st.markdown("""
**Última actualización:** 10 de diciembre de 2026.

**Naturaleza del proyecto.** *Predicciones LMP 2026-27* es un proyecto personal de portafolio y de análisis estadístico
y deportivo. Es público y gratuito, y no tiene fines de lucro ni comerciales.

**Responsable.** Diego Garibay, desarrollador del proyecto.

**Qué datos se muestran.** Las estadísticas que aparecen provienen de la API pública de MLB Stats (liga 132) y, si no
responde, de una copia local. Las probabilidades y escenarios son salidas de modelos propios (Elo, regresión logística y
simulación Monte Carlo). Son orientativas y no constituyen apuestas ni consejo de ningún tipo.

**Datos personales.** El sitio no pide registro, no tiene formularios ni cuentas de usuario, y no recaba datos personales
identificables. Tampoco usa herramientas de analítica, rastreo ni publicidad de terceros (por ejemplo, Google Analytics).
No se venden ni se ceden datos a terceros.

**Cookies y servicio de alojamiento.** La aplicación se aloja en Streamlit Community Cloud. Streamlit usa cookies técnicas
necesarias para que la aplicación funcione. Como proveedor de alojamiento, Streamlit puede registrar datos técnicos de
acceso (como dirección IP y tipo de navegador) conforme a su propia política de privacidad, que conviene consultar.

**Independencia.** Es un desarrollo independiente. No tiene afiliación oficial con la Liga Mexicana del Pacífico, con sus
clubes ni con sus patrocinadores. Los nombres de los equipos y sus colores se usan solo para identificarlos.

**Cambios.** Si en el futuro se agrega analítica u otro servicio que recabe datos, este aviso se actualizará antes de hacerlo.

*Este texto es informativo y no constituye asesoría legal.*
""")


# ---------------------------------------------------------------- navegación
# ---------------------------------------------------------------- metodología
FLUJO = ["Datos<br><small>MLB Stats + 20 temporadas</small>", "Elo<br><small>fuerza de cada equipo</small>",
         "Probabilidad<br><small>de cada juego</small>", "Monte Carlo<br><small>miles de temporadas</small>",
         "Resultado<br><small>% playoffs, final y título</small>"]

METODOS = [
    ("1 · Sistema Elo (Variante D): la fuerza de cada equipo", True, """
Cada equipo tiene un número, su **rating**, que resume qué tan fuerte es. Antes de cada juego, la diferencia de
ratings da una **expectativa de victoria**: con ratings iguales es 50 %, y con 100 puntos de ventaja es cerca de 64 %.

Después del juego, el ganador le quita puntos al perdedor. La cantidad depende de la **sorpresa** y del **margen**:

> cambio = K × factor_margen × (resultado real − expectativa)

- Si el favorito gana, sube poco; si pierde, baja mucho. El rating se corrige solo, juego a juego.
- **factor_margen = min(|dif_carreras|, 5) / 5** (truncado a 5 carreras): victorias amplias pesan un poco más.
""", """
- **Historia:** 5,835 juegos de temporada regular (2006-07 a 2025-26) + actualización con cada juego de 2026-27.
- **K = 8**, **carry = 0.5**, **margen trunc5** (Variante D, elegida en grilla completa Fase 2).
- **Ventaja de local (H) walk-forward:** se recalcula en cada juego con el % histórico de victorias locales hasta ese momento.
- **Calibración walk-forward:** regresión logística ΔElo → P(gana local) ajustada solo con juegos previos a cada predicción.
- **Validación:** walk-forward 5,806 juegos (log-loss 0.686, supera baselines con IC 95%) + LOSO campeonato 20 pliegues (log-loss 1.651).
- **Solo usa ganar/perder + margen truncado.** No abridores, lesiones, refuerzos.
"""),
    ("2 · Simulación de Monte Carlo: jugar la temporada miles de veces", False, """
Calcular a mano la probabilidad de ser campeón es casi imposible: hay decenas de juegos pendientes, puntos por
vuelta, siembra y series de playoffs. La alternativa es **simularlo**.

En cada juego simulado se saca un número al azar entre 0 y 1. Si es menor que la probabilidad del local, gana el
local. Se juega así **toda la temporada restante y los playoffs**, se anota quién fue campeón, y se repite miles
de veces.

La probabilidad de un evento es simplemente **la proporción de simulaciones en que ocurrió**. Si un equipo fue
campeón en 3,000 de 20,000 temporadas simuladas, su probabilidad es 15 %. Con más simulaciones hay menos ruido:
con 20,000, una probabilidad de 10 % tiene un margen de unos ±0.4 puntos porcentuales.
""", """
Cada simulación sigue los pasos de la temporada real:

1. **Juegos pendientes:** se juegan con la probabilidad del modelo elegido, salvo los que fijes como escenario.
2. **2.ª vuelta:** se reparten puntos por posición (10, 9, 8, 7, 6, 5.5, 5, 4.5, 4 y 3.5) y se suman a los puntos
   oficiales de la 1.ª vuelta.
3. **Desempates oficiales**, en orden y sin regresar a criterios previos: 1.º % de ganados y perdidos en los
   juegos entre los empatados; 2.º dominio entre los clubes empatados (con 2, quien ganó más juegos al rival; con
   3 o más, solo si un club domina a todos los demás); 3.º Run-Average general, (carreras anotadas × 100) /
   carreras recibidas; 4.º sorteo. En una vuelta cuentan los juegos de esa vuelta; en el Standing General, los de
   toda la temporada. Los juegos simulados no tienen marcador, así que el Run-Average usa las carreras reales.
4. **Clasificación:** los 8 primeros del Standing General de puntos van a playoffs; 9.º y 10.º quedan eliminados.
5. **Playoffs:** Primer Play-off 1-8, 2-7, 3-6 y 4-5. En semifinales se cancelan los puntos y se re-siembra por el
   Standing General de ganados y perdidos (1-4 y 2-3); la final abre en casa del mejor en ese standing. Series a
   ganar 4 de 7 con formato 2-3-2, iniciando en casa del mejor ubicado.

En postemporada se usan los cruces oficiales cuando la API los publica y cada serie arranca del marcador que lleva.

- **Salida:** % de clasificar, de llegar a la final y de ser campeón.
- **Simulaciones:** 20,000 por defecto (10,000 a 100,000 a elegir), con semilla fija. *Nueva simulación* cambia la semilla.
- **Escenarios:** al fijar un juego se reutilizan los mismos números al azar en el resto, así que la columna *Cambio*
  mide solo el efecto de tu escenario.
- **Validación (Variante D):** LOSO campeonato log-loss **1.651** (vs 1.886 tabla por posición); walk-forward juego a juego log-loss **0.686** (supera moneda 0.693 y local 0.691 con IC 95%).
- **Proyección 2026-27 (corte 12-dic):** Águilas 23.9%, Naranjeros 18.1%, Tomateros 18.0%.
"""),
    ("3 · Regresión logística: sumar evidencias y convertirlas en probabilidad", False, """
La regresión logística combina varias variables en una **suma ponderada** y la pasa por una curva en forma de S
(la *sigmoide*), que convierte cualquier número en una probabilidad entre 0 y 1.

Los pesos se aprenden de juegos pasados: el modelo busca los que hacen más probables los resultados que de verdad
ocurrieron. Es un modelo sencillo y fácil de interpretar, y suele dar probabilidades **bien calibradas**: cuando dice
60 %, el evento ocurre cerca del 60 % de las veces.

Para evitar el **sobreajuste** (*overfitting*: aprender el ruido de los datos pasados, que no se repite en el futuro)
se usa **regularización**, que encoge los pesos hacia cero.
""", """
**Variables** (calculadas solo con juegos anteriores a cada partido, para no usar información del futuro):

| Variable | Qué mide |
|---|---|
| Probabilidad Elo | Fuerza acumulada de ambos equipos, con ventaja de local |
| Dif. de carreras en 10 y en 20 juegos | Forma reciente: carreras anotadas menos recibidas por juego |
| Dif. de % de victorias en 20 juegos | Forma reciente en resultados |
| Dif. de días de descanso | Cansancio relativo (tope de 14 días) |

- **Configuración:** variables estandarizadas y regularización fuerte (C = 0.01), elegida en el bloque de validación
  2009-10 a 2016-17. Para la app se entrena con toda la historia.
- **En la app:** es un **modelo de comparación** del selector. La forma reciente se congela al día de hoy y el
  descanso sale del calendario real.
- **Resultado en prueba** (2017-18 a 2025-26): log-loss **0.6859** frente a **0.6851** del Elo. **No lo supera.**
  Casi toda su información ya estaba en el Elo.
"""),
    ("4 · Gradient boosting: muchos árboles pequeños que se corrigen entre sí", False, """
Un **árbol de decisión** hace preguntas en cadena, por ejemplo: ¿la diferencia de Elo es mayor a 30? ¿descansó más el
local? El *gradient boosting* entrena **muchos árboles pequeños en secuencia**, y cada nuevo árbol se concentra en
los errores que dejaron los anteriores. La suma de todos da la probabilidad.

Su ventaja es que capta **relaciones no lineales** e **interacciones**: por ejemplo, que el descanso importe solo
cuando los equipos son parejos. Su riesgo es el sobreajuste con muestras pequeñas. Se controla con árboles poco
profundos, pocas iteraciones, una tasa de aprendizaje baja y un mínimo de juegos por hoja.
""", """
- **Variables:** las mismas cinco de la regresión logística.
- **Configuración:** árboles de profundidad 2, 50 iteraciones, tasa de aprendizaje de 0.03 y al menos 50 juegos por
  hoja. Es una configuración deliberadamente conservadora, elegida en el bloque de validación.
- **En la app:** también es un **modelo de comparación** del selector, con la misma forma congelada al día de hoy.
- **Resultado en prueba:** log-loss **0.6869**, el más alto de los cuatro. Con resultados de béisbol hay poca señal no
  lineal que aprovechar: un juego individual se acierta cerca del 55 % de las veces.
"""),
    ("5 · Elo + recalibración logística: de rating a probabilidad confiable", False, """
La fórmula clásica del Elo convierte la diferencia de ratings en probabilidad con una escala fija. Esa escala no
siempre coincide con la realidad: puede decir 64 % donde en la práctica ocurre 58 %.

La **recalibración** (también llamada *Platt scaling*) ajusta una regresión logística con una sola variable, la
diferencia de Elo, sobre los resultados reales:

> P(gana local) = sigmoide(a + b × diferencia de Elo)

- **a** captura la ventaja de local.
- **b** ajusta cuánto vale cada punto de Elo.

El objetivo es la **calibración**: que un 60 % predicho se cumpla cerca del 60 % de las veces.
""", """
**Así es como el modelo principal de la app convierte el Elo en probabilidad.** No es un modelo aparte: es la última
pieza del *Elo + Monte Carlo*.

- **Ajuste:** con todos los juegos decididos de 2006-07 a 2025-26. Resultado: **a ≈ 0.201** y **b ≈ 0.0063** por
  punto de Elo.
- **Ejemplos:** con ratings iguales, el local gana **55.0 %**. Con 50 puntos a favor del local, **62.6 %**. Con 50 en
  contra, **47.2 %**.
- **Prueba fuera de muestra:** ajustando *a* y *b* solo con temporadas anteriores, el log-loss cambia en **+0.0002**
  frente al Elo clásico (IC 95 %: −0.0001 a +0.0006). Es decir, **el Elo ya estaba bien calibrado**. La logística se
  mantiene porque da el mismo resultado y conecta el Elo con la simulación de forma directa.
- Por eso no aparece como opción separada en el selector: ya está dentro del modelo principal.
"""),
]

GLOSARIO = """
- **Log-loss:** mide qué tan buenas son las probabilidades. Castiga mucho estar muy seguro y equivocarse. Menor es mejor.
- **Calibración:** que las probabilidades signifiquen lo que dicen. De todos los juegos con 60 %, debería ganar el favorito cerca del 60 %.
- **Sobreajuste (*overfitting*):** cuando un modelo memoriza el ruido de los datos pasados y falla con datos nuevos.
- **Validación walk-forward:** cada temporada se predice con un modelo entrenado solo con temporadas anteriores, como pasaría en la vida real.
- **Bloque de validación y de prueba:** los parámetros se eligen con 2009-10 a 2016-17; la prueba (2017-18 a 2025-26, 2,855 juegos) se evalúa una sola vez.
- **IC 95 %:** rango donde probablemente está la diferencia real entre modelos. Si incluye el cero, no hay diferencia significativa.
- **pp (puntos porcentuales):** diferencia directa entre porcentajes. De 15 % a 17 % son +2 pp.
"""


def metodologia():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("""<style>
.flujo {display:flex; flex-wrap:wrap; gap:8px; align-items:stretch; margin:0.4rem 0 1.2rem 0;}
.flujo .paso {flex:1 1 96px; background:#0E2140; border:1px solid #1E3A66; border-radius:10px; padding:10px 12px;
  font-weight:600; color:#E8EEF7;}
.flujo .paso small {font-weight:400; color:#9FB3CF;}
.flujo .flecha {align-self:center; color:#4FC3F7; font-size:1.2rem;}
@media (max-width: 1100px) {.flujo .flecha {display:none;}}
</style>""", unsafe_allow_html=True)
    st.markdown('<h1 class="titulo-app" style="margin-bottom:.7rem !important">Metodología</h1>', unsafe_allow_html=True)
    st.markdown(
        "Esta app responde una pregunta: **¿qué probabilidad tiene cada equipo de clasificar, llegar a la final y ser "
        "campeón?** Para eso combina dos piezas: un **modelo** que estima la probabilidad de cada juego y una "
        "**simulación** que juega el resto de la temporada miles de veces.")
    pasos = '<span class="flecha">→</span>'.join(f'<div class="paso">{p}</div>' for p in FLUJO)
    st.markdown(f'<div class="flujo">{pasos}</div>', unsafe_allow_html=True)

    for titulo, abierto, general, proyecto in METODOS:
        with st.expander(titulo, expanded=abierto):
            izq, der = st.columns(2, gap="large")
            izq.markdown("##### Cómo funciona en general")
            izq.markdown(general)
            der.markdown("##### Cómo funciona en este proyecto")
            der.markdown(proyecto)

    st.subheader("En resumen")
    st.dataframe(pd.DataFrame({
        "Modelo": ["Elo Variante D (K=8, trunc5, walk-forward)", "Regresión logística + forma", "Gradient boosting + forma"],
        "Papel en la app": ["Modelo principal (con Monte Carlo)", "Comparación en el selector",
                            "Comparación en el selector"],
        "Log-loss campeonato (LOSO)": [1.651, 1.874, 1.735],
        "Log-loss juego a juego (WF)": [0.686, 0.688, 0.691],
        "¿Supera baselines?": ["Sí (IC 95% negativos)", "No", "No"],
    }), hide_index=True, column_config={
        "Log-loss campeonato (LOSO)": st.column_config.NumberColumn(format="%.3f"),
        "Log-loss juego a juego (WF)": st.column_config.NumberColumn(format="%.3f"),
    })
    st.caption("Validación: LOSO 20 pliegues (campeonato) + walk-forward 5,806 juegos (juego a juego). "
               "Elo Variante D supera a moneda (0.693) y local walk-forward (0.691) con IC 95% negativos.")

    st.subheader("Glosario")
    st.markdown(GLOSARIO)

    st.subheader("Límites")
    st.markdown(
        "- Los modelos solo usan resultados y carreras. No consideran abridores, lesiones, alineaciones ni refuerzos.\n"
        "- El formato de playoffs simulado sigue el reglamento LMP 2023-24 en adelante (10 equipos, 8 califican).\n"
        "- Con 20 temporadas hay solo 20 campeones: las probabilidades son una estimación, no una certeza.\n"
        "- Margen truncado a 5 carreras: no captura diferencia entre ganar por 6 vs 10 carreras.\n"
        "- H y calibración walk-forward: pueden variar con pocos datos iniciales (primeras ~50 juegos).")
    st.divider()
    st.page_link(pagina_tablero, label="Volver a la predicción", icon="⚾")


pagina_tablero = st.Page(tablero, title="Predicción LMP", icon="⚾", default=True)
pagina_metodologia = st.Page(metodologia, title="Metodología", icon="📘", url_path="metodologia")
pagina_aviso = st.Page(aviso, title="Aviso de privacidad", icon="🔒")
st.navigation([pagina_tablero, pagina_metodologia, pagina_aviso]).run()
