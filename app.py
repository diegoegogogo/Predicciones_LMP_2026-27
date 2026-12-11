"""LMP 2026-27 · Tabla de posiciones y predicción de campeón (Elo + Monte Carlo).

Ejecutar en local (desde la raíz del repositorio):
    streamlit run app.py

Los datos de la temporada se consultan en la API oficial de MLB Stats (liga 132).
Si la API no responde, se usa la copia local en data/raw_mlb_api/.
"""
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

RAW = ROOT / "data" / "raw_mlb_api"
STANDINGS_CSV = ROOT / "data" / "standings_lmp.csv"
BASE_URL = "https://statsapi.mlb.com/api/v1"
FUENTES = {
    "2026_standings.json": f"{BASE_URL}/standings?leagueId=132&season=2026&standingsTypes=regularSeason",
    "2026_firstHalf.json": f"{BASE_URL}/standings?leagueId=132&season=2026&standingsTypes=firstHalf",
    "2026_secondHalf.json": f"{BASE_URL}/standings?leagueId=132&season=2026&standingsTypes=secondHalf",
    "2026_schedule_R.json": f"{BASE_URL}/schedule?sportId=17&leagueId=132&startDate=2026-10-01&endDate=2027-01-05&gameType=R",
}
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
OPCIONES = {"Modelo": 0, "Gana local": 1, "Gana visitante": 2}
SEED_BASE = 42
N_SIM_BASE = 20000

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
            datos[nombre] = json.loads((RAW / nombre).read_text(encoding="utf-8"))
            origen = "copia local (la API no respondió)"
    datos["_origen"] = origen
    return datos


@st.cache_data(show_spinner=False)
def construir_estado(datos):
    """Estado de la temporada: Elo actualizado con los juegos jugados y juegos pendientes."""
    ratings, last_idx, cur_s_idx, H, coef, intercept = m.train_historical_elo()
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
    for _, (_, _, _, g) in sorted(played.items(), key=orden):
        h, a = g["teams"]["home"], g["teams"]["away"]
        ht, at = m.norm_team(h["team"]["name"]), m.norm_team(a["team"]["name"])
        rh, ra = ratings[ht], ratings[at]
        eh = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))
        sh = 1.0 if h.get("isWinner") else (0.0 if a.get("isWinner") else 0.5)
        delta = m.K_OPT * (sh - eh)
        ratings[ht], ratings[at] = rh + delta, ra - delta

    pendientes = [
        (m.norm_team(g["teams"]["home"]["team"]["name"]), m.norm_team(g["teams"]["away"]["team"]["name"]), fecha)
        for fecha, _, _, g in (v for _, v in sorted(sched.items(), key=orden))
    ]
    equipos = [dict(nombre=eq, ganados=gen[eq]["g"], perdidos=gen[eq]["p"], rs=gen[eq]["rs"], ra=gen[eq]["ra"],
                    pts1=pts1[eq], w2=w2[eq], l2=l2[eq], elo=float(ratings[eq])) for eq in teams]
    return {
        "actualizado": max(v[0] for v in played.values()),
        "n_jugados": len(played), "n_pendientes": len(pendientes),
        "coef": float(coef), "intercept": float(intercept), "escala": list(m.ESCALA_PUNTOS_10),
        "equipos": equipos, "pendientes": pendientes,
    }


@st.cache_data(show_spinner=False)
def campeones_historicos():
    df = pd.read_csv(STANDINGS_CSV)
    return df[df["fue_campeon"] == 1][["temporada", "equipo"]].sort_values("temporada").reset_index(drop=True)


# ---------------------------------------------------------------- simulación
@st.cache_data(show_spinner=False)
def simular(est, ov, n_sim, seed):
    """Monte Carlo de la temporada regular y playoffs (misma lógica que predecir_2026_27.py).

    ov: resultado fijado por juego pendiente (0 = modelo, 1 = gana local, 2 = gana visitante).
    """
    eq = est["equipos"]
    n = len(eq)
    nombres = [e["nombre"] for e in eq]
    idx = {x: i for i, x in enumerate(nombres)}
    elo = np.array([e["elo"] for e in eq])
    pm = 1.0 / (1.0 + np.exp(-(est["intercept"] + est["coef"] * (elo[:, None] - elo[None, :]))))
    gh = np.array([idx[h] for h, _, _ in est["pendientes"]])
    ga = np.array([idx[a] for _, a, _ in est["pendientes"]])
    ov = np.asarray(ov)
    rng = np.random.default_rng(seed)

    def base(col):
        return np.broadcast_to(np.array([e[col] for e in eq], float), (n_sim, n)).copy()

    wt, lt, w2, l2 = base("ganados"), base("perdidos"), base("w2"), base("l2")
    for k in range(len(gh)):
        h, a = gh[k], ga[k]
        u = rng.random(n_sim)  # se consume siempre, para que fijar un juego no mueva al resto
        hw = (u < pm[h, a]) if ov[k] == 0 else np.full(n_sim, ov[k] == 1)
        x = hw.astype(float)
        wt[:, h] += x; lt[:, a] += x; w2[:, h] += x; l2[:, a] += x
        wt[:, a] += 1 - x; lt[:, h] += 1 - x; w2[:, a] += 1 - x; l2[:, h] += 1 - x

    pct2 = w2 / (w2 + l2)
    pct_tot = wt / (wt + lt)
    pts1 = np.array([e["pts1"] for e in eq], float)
    esc = np.array(est["escala"], float)
    rows = np.arange(n_sim)[:, None]

    key2 = pct2 * 1000 + pct_tot + rng.uniform(0, 1e-6, (n_sim, n))
    order2 = np.argsort(-key2, axis=1)
    pts2 = np.empty((n_sim, n))
    pts2[rows, order2] = esc[None, :]

    seed_score = (pts1[None, :] + pts2) * 1000 + pct_tot + rng.uniform(0, 1e-6, (n_sim, n))
    seeds = np.argsort(-seed_score, axis=1)
    playoffs = np.zeros(n)
    for col in range(8):
        vals, cnts = np.unique(seeds[:, col], return_counts=True)
        playoffs[vals] += cnts

    gen_order = np.argsort(-(pct_tot + rng.uniform(0, 1e-6, (n_sim, n))), axis=1)
    gen_rank = np.empty((n_sim, n), dtype=int)
    gen_rank[rows, gen_order] = np.arange(n)[None, :]

    def jugar(pairs):
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        out = np.empty(len(pairs), dtype=int)
        for k, (hi, lo) in enumerate(uniq):
            mask = inv == k
            gano_hi = m.sim_series_vec(pm[hi, lo], 1 - pm[lo, hi], rng, int(mask.sum()))
            out[mask] = np.where(gano_hi, hi, lo)
        return out

    qf = np.column_stack([
        jugar(np.column_stack([seeds[:, 0], seeds[:, 7]])),
        jugar(np.column_stack([seeds[:, 3], seeds[:, 4]])),
        jugar(np.column_stack([seeds[:, 1], seeds[:, 6]])),
        jugar(np.column_stack([seeds[:, 2], seeds[:, 5]])),
    ])
    sf_ranks = np.take_along_axis(gen_rank, qf, axis=1)
    sf_seed = np.take_along_axis(qf, np.argsort(sf_ranks, axis=1), axis=1)
    sf1 = jugar(np.column_stack([sf_seed[:, 0], sf_seed[:, 3]]))
    sf2 = jugar(np.column_stack([sf_seed[:, 1], sf_seed[:, 2]]))
    r1 = gen_rank[np.arange(n_sim), sf1]
    r2 = gen_rank[np.arange(n_sim), sf2]
    f_hi = np.where(r1 < r2, sf1, sf2)
    f_lo = np.where(r1 < r2, sf2, sf1)
    champ = jugar(np.column_stack([f_hi, f_lo]))

    final = np.zeros(n)
    np.add.at(final, sf1, 1)
    np.add.at(final, sf2, 1)
    campeon = np.zeros(n)
    np.add.at(campeon, champ, 1)
    return {"playoffs": playoffs / n_sim, "final": final / n_sim, "campeon": campeon / n_sim}


def prob_local(est):
    """Probabilidad de victoria local de cada juego pendiente, según el modelo."""
    eq = est["equipos"]
    nombres = [e["nombre"] for e in eq]
    idx = {x: i for i, x in enumerate(nombres)}
    elo = np.array([e["elo"] for e in eq])
    pm = 1.0 / (1.0 + np.exp(-(est["intercept"] + est["coef"] * (elo[:, None] - elo[None, :]))))
    return np.array([pm[idx[h], idx[a]] for h, a, _ in est["pendientes"]])


# ---------------------------------------------------------------- tablas
def tabla_posiciones(est):
    df = pd.DataFrame(est["equipos"])
    df["pj"] = df.ganados + df.perdidos
    df["pct"] = df.ganados / df.pj
    df["pct2"] = df.w2 / (df.w2 + df.l2)
    orden = df.sort_values(["pct2", "pct"], ascending=False).index
    df["pts2"] = pd.Series(est["escala"], index=orden, dtype=float).reindex(df.index)
    df["pts_tot"] = df.pts1 + df.pts2
    pend = pd.Series([h for h, _, _ in est["pendientes"]] + [a for _, a, _ in est["pendientes"]]).value_counts()
    df["pend"] = df.nombre.map(pend).fillna(0).astype(int)
    df = df.sort_values(["pts_tot", "pct"], ascending=False).reset_index(drop=True)
    df.insert(0, "Pos", range(1, len(df) + 1))
    return pd.DataFrame({
        "Pos": df.Pos, "Equipo": df.nombre, "PJ": df.pj, "G": df.ganados, "P": df.perdidos,
        "PCT": df.pct, "Dif. carreras": df.rs - df.ra,
        "Carreras/j": df.rs / df.pj, "Recibidas/j": df.ra / df.pj,
        "Pts 1.ª": df.pts1, "2.ª vuelta": df.w2.astype(str) + "-" + df.l2.astype(str),
        "Pts 2.ª (prov.)": df.pts2, "Pts total (prov.)": df.pts_tot,
        "Pend.": df.pend, "Elo": df.elo.round(0),
    })


def fecha_corta(f):
    y, mes, d = f.split("-")
    return f"{int(d)} {MESES[int(mes) - 1]}"


# ---------------------------------------------------------------- interfaz
datos = cargar_temporada()
est = construir_estado(datos)
tabla = tabla_posiciones(est)
base = simular(est, tuple([0] * len(est["pendientes"])), N_SIM_BASE, SEED_BASE)
nombres = [e["nombre"] for e in est["equipos"]]
favorito_base = nombres[int(np.argmax(base["campeon"]))]

st.title("Liga Mexicana del Pacífico · Temporada 2026-27")
st.caption(f"Datos al {est['actualizado']} · Fuente: {datos['_origen']} · Modelo Elo + Monte Carlo")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Juegos jugados", f"{est['n_jugados']}", f"{est['n_pendientes']} pendientes", delta_color="off")
k2.metric("Líder (pts. totales prov.)", tabla.Equipo.iloc[0], int(tabla["Pts total (prov.)"].iloc[0]))
k3.metric("Mejor ataque", tabla.sort_values("Carreras/j", ascending=False).Equipo.iloc[0])
k4.metric("Favorito al título (modelo)", favorito_base, f"{base['campeon'].max():.1%}", delta_color="off")

tab_tabla, tab_pred, tab_hist = st.tabs(["Tabla", "Predicción de campeón", "Histórico"])

with tab_tabla:
    st.caption("Orden por puntos totales provisionales (1.ª vuelta oficial + 2.ª vuelta según la posición actual). "
               "Las 8 primeras posiciones (sombreadas) clasifican a playoffs. Haz clic en un encabezado para ordenar.")
    estilo = tabla.style.apply(
        lambda fila: ["background-color: rgba(11,110,117,0.14)"] * len(fila) if fila["Pos"] <= 8 else [""] * len(fila),
        axis=1,
    ).format({"PCT": "{:.3f}", "Carreras/j": "{:.2f}", "Recibidas/j": "{:.2f}",
              "Pts 2.ª (prov.)": "{:g}", "Pts 1.ª": "{:g}", "Pts total (prov.)": "{:g}",
              "Dif. carreras": "{:+d}", "Elo": "{:.0f}"})
    st.dataframe(estilo, hide_index=True, height=460)

with tab_pred:
    if "seed" not in st.session_state:
        st.session_state.seed = SEED_BASE
    if "reset_id" not in st.session_state:
        st.session_state.reset_id = 0

    c1, c2, c3 = st.columns([1.2, 1, 1])
    n_sim = c1.selectbox("Simulaciones", [10000, 20000, 100000], index=1)
    if c2.button("Nueva simulación", use_container_width=True):
        st.session_state.seed = int(np.random.randint(0, 10**9))
    if c3.button("Quitar escenarios", use_container_width=True):
        st.session_state.reset_id += 1  # reinicia la tabla de juegos

    st.markdown("**Juegos pendientes y escenarios.** Por defecto el modelo decide cada juego según el Elo. "
                "Cambia el resultado de un juego para fijarlo y ver cómo cambia la predicción.")
    juegos = pd.DataFrame({
        "Fecha": [fecha_corta(f) for _, _, f in est["pendientes"]],
        "Local": [h for h, _, _ in est["pendientes"]],
        "Visitante": [a for _, a, _ in est["pendientes"]],
        "P(local)": prob_local(est) * 100,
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

    cur = simular(est, ov, n_sim, st.session_state.seed)
    base_mismo_n = simular(est, tuple([0] * len(ov)), n_sim, SEED_BASE)
    fav = int(np.argmax(cur["campeon"]))
    top3 = np.argsort(-cur["campeon"])[:3]
    texto = (f"**Favorito: {nombres[fav]}** con {cur['campeon'][fav]:.1%} de ser campeón. "
             "Top 3: " + ", ".join(f"{nombres[i]} ({cur['campeon'][i]:.1%})" for i in top3) + ".")
    if fijados:
        texto += f"  \n*Escenario con {fijados} resultado(s) fijado(s).*"
    st.markdown(texto)

    tabla_pred = pd.DataFrame({
        "Equipo": nombres,
        "Playoffs": cur["playoffs"] * 100,
        "Final": cur["final"] * 100,
        "Campeón": cur["campeon"] * 100,
        "Cambio": (cur["campeon"] - base_mismo_n["campeon"]) * 100,
    }).sort_values("Campeón", ascending=False).reset_index(drop=True)
    st.dataframe(
        tabla_pred, hide_index=True,
        column_config={
            "Playoffs": st.column_config.ProgressColumn("Playoffs", format="%.1f%%", min_value=0, max_value=100),
            "Final": st.column_config.NumberColumn("Final", format="%.1f%%"),
            "Campeón": st.column_config.ProgressColumn("Campeón", format="%.1f%%", min_value=0, max_value=100),
            "Cambio": st.column_config.NumberColumn("Cambio vs. modelo", format="%+.2f pp"),
        },
    )
    st.caption("Cambio = diferencia en puntos porcentuales frente al modelo sin escenarios, con el mismo número de "
               "simulaciones y la misma semilla. Con \"Nueva simulación\" la semilla cambia y el cambio tiene ruido.")

    with st.expander("Cómo funciona el modelo y sus límites"):
        st.markdown("""
- **Elo por equipo:** se ajusta con las 20 temporadas (5,835 juegos) y se actualiza con los juegos ya jugados de 2026-27.
- **Probabilidad de cada juego:** una regresión logística convierte la diferencia de Elo (con ventaja de local) en probabilidad de victoria.
- **Validación de probabilidades:** probamos logística, gradient boosting y recalibración del Elo en pruebas fuera de muestra; ninguna mejora al Elo actual. Detalle en `docs/modelo_probabilidades.md`.
- **Temporada regular:** se simulan los juegos pendientes. Los puntos de 2.ª vuelta se reparten por posición (10, 9, 8 … 3.5).
- **Playoffs (supuesto a confirmar con el reglamento):** 8 equipos. Cuartos 1-8, 4-5, 2-7 y 3-6; semifinales re-sembradas por porcentaje; final con mejor porcentaje en casa. Series al mejor de 7 con formato 2-3-2.
- **Validación:** dejando fuera una temporada a la vez, el modelo tiene log-loss 1.703 frente a 1.886 de la tabla por posición.
- **Límites:** solo usa resultados. No considera lesiones, rotaciones ni refuerzos. Con 20 campeones, las probabilidades son orientativas.
""")

with tab_hist:
    camp = campeones_historicos()
    izq, der = st.columns(2)
    izq.subheader("Campeones por temporada")
    izq.dataframe(camp.rename(columns={"temporada": "Temporada", "equipo": "Campeón"}),
                  hide_index=True, height=520)
    titulos = camp.equipo.value_counts().rename_axis("Equipo").reset_index(name="Títulos")
    der.subheader("Títulos por equipo (2006-07 a 2025-26)")
    der.dataframe(titulos, hide_index=True,
                  column_config={"Títulos": st.column_config.ProgressColumn(
                      "Títulos", format="%d", min_value=0, max_value=int(titulos["Títulos"].max()))})
