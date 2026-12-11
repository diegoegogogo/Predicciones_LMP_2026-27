"""Diagnóstico Fase 1.3 (caso Charros) y caso Mayos (Fase 4.4) del plan de recomendaciones.

Uso (desde la raíz del proyecto):
    python src/diagnostico_charros_mayos.py

- Descompone el Elo actual de cada equipo: rating de cierre 2025-26, herencia, efecto de 2026-27.
- Repite la simulación de playoffs variando solo el peso de la herencia al inicio de 2026-27
  (0, 0.25, 0.5, 0.75). Es análisis de sensibilidad, no validación: la elección del peso se hace
  con backtesting en la Fase 2.
- Explica qué mide el "17.8" de Mayos.
Escribe results/diagnostico_charros_mayos.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import predecir_2026_27 as m  # noqa: E402

RAW = ROOT / "data" / "raw_mlb_api"
REPORTE = ROOT / "results" / "diagnostico_charros_mayos.md"
PESOS = [0.0, 0.25, 0.5, 0.75]
N_SIM = 100000
SEED = 42


def leer(nombre):
    return json.loads((RAW / nombre).read_text(encoding="utf-8"))


def base_elo():
    """Elo histórico con el peso de herencia del modelo (0.5). Devuelve el cierre de 2025-26 sin herencia."""
    ratings, last_idx, cur_s_idx, H, coef, intercept = m.train_historical_elo()
    return ratings, last_idx, cur_s_idx, coef, intercept


def estado_2026(peso, ratings_cierre, last_idx, cur_s_idx, coef, intercept):  # noqa: C901
    """Arranque 2026-27 con el peso dado, luego actualiza con los juegos ya jugados."""
    std = leer("2026_standings.json")
    h1 = leer("2026_firstHalf.json")
    h2 = leer("2026_secondHalf.json")
    sch = leer("2026_schedule_R.json")
    ratings = dict(ratings_cierre)

    pts1, w2, l2, gen = {}, {}, {}, {}
    for tr in h1["records"][0]["teamRecords"]:
        pts1[m.norm_team(tr["team"]["name"])] = m.ESCALA_PUNTOS_10[int(tr["leagueRank"]) - 1]
    for tr in h2["records"][0]["teamRecords"]:
        eq = m.norm_team(tr["team"]["name"])
        w2[eq], l2[eq] = int(tr["wins"]), int(tr["losses"])
    for tr in std["records"][0]["teamRecords"]:
        eq = m.norm_team(tr["team"]["name"])
        gen[eq] = dict(g=int(tr["wins"]), p=int(tr["losses"]))
    teams = sorted(gen)

    herencia = {}
    for eq in teams:
        if eq not in ratings:
            ratings[eq] = 1500.0
            herencia[eq] = 0.0
        else:
            # Igual que predecir_2026_27.py: el peso se aplica una vez por temporada sin jugar.
            # Mayos no jugó 2025-26, así que su herencia es peso ** 2.
            factor = peso ** (cur_s_idx - last_idx[eq])
            prev = ratings[eq]
            ratings[eq] = 1500.0 + factor * (prev - 1500.0)
            herencia[eq] = factor * (prev - 1500.0)
    cierre = {eq: ratings_cierre.get(eq, 1500.0) for eq in teams}
    return dict(teams=teams, gen=gen, pts1=pts1, w2=w2, l2=l2, ratings=ratings,
                herencia=herencia, cierre=cierre, sch=sch, H_coef=coef, H_int=intercept)


def jugar_resto(st):
    """Aplica los juegos ya jugados de 2026-27 al Elo y devuelve los pendientes."""
    played, sched = {}, {}
    for dt in st["sch"]["dates"]:
        for g in dt["games"]:
            pk, cod = g["gamePk"], g["status"]["codedGameState"]
            item = (dt["date"], g.get("gameDate", ""), g.get("gameNumber", 1), g)
            if cod in ("F", "O", "R"):
                played[pk] = item
            elif cod in ("S", "P", "I", "W"):
                sched[pk] = item
    sched = {k: v for k, v in sched.items() if k not in played}
    orden = lambda kv: (kv[1][0], kv[1][1], kv[1][2], kv[0])  # noqa: E731
    H = st["H"]
    for _, (_, _, _, g) in sorted(played.items(), key=orden):
        h, a = g["teams"]["home"], g["teams"]["away"]
        ht, at = m.norm_team(h["team"]["name"]), m.norm_team(a["team"]["name"])
        rh, ra = st["ratings"][ht], st["ratings"][at]
        eh = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))
        sh = 1.0 if h.get("isWinner") else (0.0 if a.get("isWinner") else 0.5)
        delta = m.K_OPT * (sh - eh)
        st["ratings"][ht], st["ratings"][at] = rh + delta, ra - delta
    rem = []
    for _, (_, _, _, g) in sorted(sched.items(), key=orden):
        rem.append((m.norm_team(g["teams"]["home"]["team"]["name"]),
                    m.norm_team(g["teams"]["away"]["team"]["name"])))
    return rem


def simular(st, rem, n_sim=N_SIM, seed=SEED):
    """Misma lógica de playoffs y puntos que predecir_2026_27.py."""
    teams = st["teams"]
    n = len(teams)
    t2i = {t: i for i, t in enumerate(teams)}
    elo = np.array([st["ratings"][t] for t in teams])
    pm = 1.0 / (1.0 + np.exp(-(st["H_int"] + st["H_coef"] * (elo[:, None] - elo[None, :]))))
    rng = np.random.default_rng(seed)
    wt = np.broadcast_to(np.array([st["gen"][t]["g"] for t in teams], float), (n_sim, n)).copy()
    lt = np.broadcast_to(np.array([st["gen"][t]["p"] for t in teams], float), (n_sim, n)).copy()
    w2 = np.broadcast_to(np.array([st["w2"][t] for t in teams], float), (n_sim, n)).copy()
    l2 = np.broadcast_to(np.array([st["l2"][t] for t in teams], float), (n_sim, n)).copy()
    for h, a in rem:
        hi, ai = t2i[h], t2i[a]
        hw = (rng.random(n_sim) < pm[hi, ai]).astype(float)
        wt[:, hi] += hw; lt[:, ai] += hw; w2[:, hi] += hw; l2[:, ai] += hw
        wt[:, ai] += 1 - hw; lt[:, hi] += 1 - hw; w2[:, ai] += 1 - hw; l2[:, hi] += 1 - hw
    pct2 = w2 / (w2 + l2)
    pct_tot = wt / (wt + lt)
    pts1 = np.array([st["pts1"][t] for t in teams], float)
    esc = np.array(m.ESCALA_PUNTOS_10, float)
    rows = np.arange(n_sim)[:, None]
    order2 = np.argsort(-(pct2 * 1000 + pct_tot + rng.uniform(0, 1e-6, (n_sim, n))), axis=1)
    pts2 = np.empty((n_sim, n))
    pts2[rows, order2] = esc[None, :]
    seeds = np.argsort(-((pts1[None, :] + pts2) * 1000 + pct_tot + rng.uniform(0, 1e-6, (n_sim, n))), axis=1)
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
            gano = m.sim_series_vec(pm[hi, lo], 1 - pm[lo, hi], rng, int(mask.sum()))
            out[mask] = np.where(gano, hi, lo)
        return out

    qf = np.column_stack([jugar(np.column_stack([seeds[:, 0], seeds[:, 7]])),
                          jugar(np.column_stack([seeds[:, 3], seeds[:, 4]])),
                          jugar(np.column_stack([seeds[:, 1], seeds[:, 6]])),
                          jugar(np.column_stack([seeds[:, 2], seeds[:, 5]]))])
    sf_seed = np.take_along_axis(qf, np.argsort(np.take_along_axis(gen_rank, qf, axis=1), axis=1), axis=1)
    sf1 = jugar(np.column_stack([sf_seed[:, 0], sf_seed[:, 3]]))
    sf2 = jugar(np.column_stack([sf_seed[:, 1], sf_seed[:, 2]]))
    r1 = gen_rank[np.arange(n_sim), sf1]
    r2 = gen_rank[np.arange(n_sim), sf2]
    champ = jugar(np.column_stack([np.where(r1 < r2, sf1, sf2), np.where(r1 < r2, sf2, sf1)]))
    camp = np.zeros(n)
    np.add.at(camp, champ, 1)
    return pd.DataFrame({"equipo": teams, "p_playoffs": playoffs / n_sim, "p_campeon": camp / n_sim,
                         "pts_tot_medio": (pts1 + pts2).mean(axis=0)}).set_index("equipo")


def main():
    ratings, last_idx, cur_s_idx, coef, intercept = base_elo()
    H = None
    # Ventaja de local: la misma que usa el pronóstico (train_historical_elo la calcula internamente).
    juegos = pd.read_csv(ROOT / "data" / "juegos_lmp.csv")
    dec = juegos[juegos.resultado_local != 0.5]
    p_loc = dec.resultado_local.mean()
    H = 400.0 * np.log10(p_loc / (1.0 - p_loc))

    cierre = dict(ratings)  # rating de cierre 2025-26 (antes de aplicar herencia de 2026)
    resultados, herencia_tabla = {}, None
    for peso in PESOS:
        st = estado_2026(peso, cierre, last_idx, cur_s_idx, coef, intercept)
        st["H"] = H
        rem = jugar_resto(st)
        resultados[peso] = simular(st, rem)
        if peso == 0.5:
            herencia_tabla = pd.DataFrame({
                "Elo cierre 2025-26": {t: cierre.get(t, np.nan) for t in st["teams"]},
                "Herencia (peso 0.5)": st["herencia"],
                "Elo 2026-27 actual": {t: st["ratings"][t] for t in st["teams"]},
            })
            pendientes = len(rem)

    pl = pd.DataFrame({f"Campeón (peso {p})": resultados[p].p_campeon for p in PESOS})
    pp = pd.DataFrame({f"Playoffs (peso {p})": resultados[p].p_playoffs for p in PESOS})
    tabla = herencia_tabla.join(pp.round(4)).join(pl.round(4))

    def md(df, nd=2, pct=False):
        """Tabla en Markdown sin dependencias extra. pct=True multiplica por 100."""
        cab = "| Equipo | " + " | ".join(str(c) for c in df.columns) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in df.columns) + " |"
        filas = [
            f"| {idx} | " + " | ".join(f"{v * 100 if pct else v:.{nd}f}%" if pct and isinstance(v, float) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v)) for v in fila) + " |"
            for idx, fila in zip(df.index, df.itertuples(index=False, name=None))
        ]
        return "\n".join([cab, sep] + filas)

    charros = tabla.loc["Charros de Jalisco"]
    mayos = tabla.loc["Mayos de Navojoa"]
    lineas = [
        "# Diagnóstico: caso Charros (Fase 1.3) y caso Mayos (Fase 4.4)",
        "",
        f"Datos: `data/raw_mlb_api` (corte 2026-12-09), {pendientes} juegos pendientes, {N_SIM:,} simulaciones, semilla {SEED}.",
        "",
        "## 1. Descomposición del Elo actual",
        "",
        "- *Elo cierre 2025-26*: rating al terminar la temporada anterior, con el modelo actual (peso 0.5 entre temporadas).",
        "- *Herencia (peso 0.5)*: `0.5 × (Elo cierre − 1500)`. Positiva si el equipo terminó la temporada anterior arriba de 1500.",
        "- *Elo 2026-27 actual*: después de los juegos ya jugados.",
        "",
        md(herencia_tabla.round(1).sort_values("Elo 2026-27 actual", ascending=False)),
        "",
        "## 2. Sensibilidad al peso de la herencia (solo 2026-27)",
        "",
        "Se cambia únicamente el arranque de 2026-27. El historial 2006-2025 no se reentrena. "
        "Esto es sensibilidad, no validación: el peso se elige en la Fase 2 con backtesting.",
        "",
        md(tabla[[c for c in tabla.columns if c.startswith("Playoffs") or c.startswith("Campeón")]], nd=1, pct=True),
        "",
        "## 3. Caso Charros",
        "",
        f"- Elo cierre 2025-26: **{charros['Elo cierre 2025-26']:.1f}**. Con peso 0.5 la herencia suma "
        f"**{charros['Herencia (peso 0.5)']:+.1f}** puntos Elo.",
        f"- Elo actual 2026-27: **{charros['Elo 2026-27 actual']:.1f}**. Es decir, la temporada en curso restó "
        f"**{charros['Elo 2026-27 actual'] - (1500 + charros['Herencia (peso 0.5)']):+.1f}** puntos desde el arranque.",
        f"- Con peso 0 (sin herencia) P(campeón) pasaría de {charros['Campeón (peso 0.5)']:.1%} a "
        f"{charros['Campeón (peso 0.0)']:.1%}. Con peso 0.75 sería {charros['Campeón (peso 0.75)']:.1%}.",
        "",
        "Lectura: la herencia de la temporada pasada suma unos "
        f"{charros['Herencia (peso 0.5)']:.0f} puntos Elo a Charros; no le resta. Sin ella, su probabilidad de campeón baja "
        f"de {charros['Campeón (peso 0.5)']:.1%} a {charros['Campeón (peso 0.0)']:.1%}. Su Elo actual está por debajo de su "
        "arranque porque 2026-27 va 24-25. El Elo solo usa victorias y derrotas: la diferencia de carreras (-43) no entra en el rating. "
        "La hipótesis de que la temporada pasada lo castiga no se sostiene con estos números.",
        "",
        "## 4. Caso Mayos y el \"17.8\"",
        "",
        f"- Probabilidad de clasificar a playoffs: **{mayos['Playoffs (peso 0.5)']:.1%}** "
        f"(100,000 simulaciones, peso 0.5). Probabilidad de campeón: **{mayos['Campeón (peso 0.5)']:.1%}**.",
        "- El 17.8 que se leyó como Mayos coincide con su **probabilidad de clasificar** en la referencia de Python "
        "del 9 de diciembre (20,000 simulaciones). No son sus puntos ni su probabilidad de campeonato.",
        "- En la tabla provisional, Mayos aparece en la posición 8 con 8.5 puntos totales. Jaguares y Venados tienen 8.0, "
        "así que la zona se decide por décimas. Esos puntos de 2.ª vuelta usan el orden actual, no el final.",
        "- Por qué la probabilidad es baja: Mayos tiene el Elo más bajo de la liga y le quedan 19 juegos. "
        "La tabla es una foto del corte; la probabilidad considera cómo puede terminar la temporada.",
        "",
    ]
    REPORTE.parent.mkdir(parents=True, exist_ok=True)
    REPORTE.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(md(herencia_tabla.round(1).sort_values("Elo 2026-27 actual", ascending=False)))
    print()
    print(md(tabla[[c for c in tabla.columns if c.startswith("Playoffs") or c.startswith("Campeón")]], nd=1, pct=True))
    print(f"\nReporte en {REPORTE}")


if __name__ == "__main__":
    main()
