# Modelo v0 (línea base del plan de recomendaciones)

Versión congelada de la proyección que usa la app. No se modifica; cualquier mejora se compara contra estos números.

## Datos y corte

- Juegos de temporada regular 2006-07 a 2025-26: 5,835 (`data/juegos_lmp.csv`).
- Standings: `data/standings_lmp.csv` (20 temporadas, 174 filas).
- Temporada 2026-27: 240 juegos jugados y 97 pendientes. Último juego jugado: 2026-12-10.
- Fuente de la temporada 2026-27: API oficial MLB Stats (liga 132), copia en `data/raw_mlb_api/`.

## Parámetros del Elo

| Parámetro | Valor | Qué es |
| --- | --- | --- |
| Rating inicial | 1500 | Rating de un equipo nuevo |
| Factor K | 4 | Cuánto cambia el Elo por juego |
| Ventaja de local H | 34.85 puntos Elo | Calculada desde el porcentaje histórico de victorias locales |
| Herencia entre temporadas | 0.5 por temporada sin jugar | Rating inicial = 1500 + 0.5^brecha × (Elo final − 1500) |
| Probabilidad de juego | logística sobre ΔElo | intercepto 0.2014, pendiente 0.006308 por punto Elo |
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
