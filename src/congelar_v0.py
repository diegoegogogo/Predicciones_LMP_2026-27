"""Fase 0 del plan: congela la proyección actual como v0.

Uso (desde la raíz del proyecto):
    python src/congelar_v0.py

Escribe:
- results/proyeccion_v0.csv: tabla con probabilidades de playoffs y campeón (100,000 simulaciones, semilla 42).
- docs/modelo_v0.md: parámetros, datos de corte y supuestos.
La v0 es exactamente la configuración que usa la app (peso de herencia 0.5, K = 4, sin márgenes de carreras).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import diagnostico_charros_mayos as d  # noqa: E402
import predecir_2026_27 as m  # noqa: E402

SALIDA_CSV = ROOT / "results" / "proyeccion_v0.csv"
SALIDA_MD = ROOT / "docs" / "modelo_v0.md"


def main():
    ratings, last_idx, cur_s_idx, coef, intercept = d.base_elo()
    juegos = pd.read_csv(ROOT / "data" / "juegos_lmp.csv")
    dec = juegos[juegos.resultado_local != 0.5]
    p_loc = dec.resultado_local.mean()
    H = 400.0 * np.log10(p_loc / (1.0 - p_loc))

    st = d.estado_2026(m.CARRY_OPT, dict(ratings), last_idx, cur_s_idx, coef, intercept)
    st["H"] = H
    rem = d.jugar_resto(st)
    sim = d.simular(st, rem, n_sim=100000, seed=42)

    tabla = pd.DataFrame({
        "equipo": st["teams"],
        "ganados": [st["gen"][t]["g"] for t in st["teams"]],
        "perdidos": [st["gen"][t]["p"] for t in st["teams"]],
        "elo_actual": [round(st["ratings"][t], 2) for t in st["teams"]],
        "pts_1ra_vuelta": [st["pts1"][t] for t in st["teams"]],
        "p_playoffs": sim.loc[st["teams"], "p_playoffs"].round(4).values,
        "p_campeon": sim.loc[st["teams"], "p_campeon"].round(4).values,
    }).sort_values("p_campeon", ascending=False).reset_index(drop=True)
    SALIDA_CSV.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(SALIDA_CSV, index=False, float_format="%.4f")

    fecha_corte = max(
        g["gameDate"][:10] for dt in st["sch"]["dates"] for g in dt["games"]
        if g["status"]["codedGameState"] in ("F", "O", "R") and g.get("gameDate")
    )
    jugados = sum(1 for dt in st["sch"]["dates"] for g in dt["games"]
                  if g["status"]["codedGameState"] in ("F", "O", "R"))
    md = f"""# Modelo v0 (línea base del plan de recomendaciones)

Versión congelada de la proyección que usa la app. No se modifica; cualquier mejora se compara contra estos números.

## Datos y corte

- Juegos de temporada regular 2006-07 a 2025-26: {len(juegos):,} (`data/juegos_lmp.csv`).
- Standings: `data/standings_lmp.csv` (20 temporadas, 174 filas).
- Temporada 2026-27: {jugados} juegos jugados y {len(rem)} pendientes. Último juego jugado: {fecha_corte}.
- Fuente de la temporada 2026-27: API oficial MLB Stats (liga 132), copia en `data/raw_mlb_api/`.

## Parámetros del Elo

| Parámetro | Valor | Qué es |
| --- | --- | --- |
| Rating inicial | 1500 | Rating de un equipo nuevo |
| Factor K | {m.K_OPT:g} | Cuánto cambia el Elo por juego |
| Ventaja de local H | {H:.2f} puntos Elo | Calculada desde el porcentaje histórico de victorias locales |
| Herencia entre temporadas | {m.CARRY_OPT:g} por temporada sin jugar | Rating inicial = 1500 + {m.CARRY_OPT:g}^brecha × (Elo final − 1500) |
| Probabilidad de juego | logística sobre ΔElo | intercepto {intercept:.4f}, pendiente {coef:.6f} por punto Elo |
| Resultado que usa | solo victoria o derrota | **No usa carreras ni márgenes** (verificado en `scripts/predecir_2026_27.py`) |

## Supuestos de la simulación

- Puntos de 1.ª vuelta: posición oficial con la escala 10, 9, 8, 7, 6, 5.5, 5, 4.5, 4, 3.5.
- Puntos de 2.ª vuelta: se asignan por posición actual de 2.ª vuelta y se simulan con los juegos restantes.
- Siembra: 8 playoffs por puntos totales y después porcentaje general.
- Formato de playoffs: cuartos 1-8, 4-5, 2-7 y 3-6; semifinales re-sembradas por porcentaje; final con mejor porcentaje en casa; series al mejor de 7 con formato 2-3-2. **Supuesto por confirmar con el reglamento.**
- Refuerzos de playoffs: **no incluidos**.
- Simulaciones: 100,000, semilla 42.

## Resultados

Ver `results/proyeccion_v0.csv`. La generación de este archivo es reproducible con `python src/congelar_v0.py`.

## Limitaciones conocidas

- Elo solo con victorias y derrotas; no captura la fuerza de las carreras anotadas o permitidas.
- Sin validación juego por juego todavía (Fase 3 del plan).
- Probabilidades de campeón sobre 20 campeones históricos: muestra pequeña.
"""
    SALIDA_MD.parent.mkdir(parents=True, exist_ok=True)
    SALIDA_MD.write_text(md, encoding="utf-8")
    print(tabla.to_string(index=False))
    print(f"\nEscritos: {SALIDA_CSV} y {SALIDA_MD}")


if __name__ == "__main__":
    main()
