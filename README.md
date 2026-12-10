# LMP 2026-27 · Tabla y predicción de campeón

App en Streamlit con la tabla de posiciones de la Liga Mexicana del Pacífico y una predicción de probabilidades de campeonato (modelo Elo + Monte Carlo).

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Los datos de la temporada se consultan en la API oficial de MLB Stats (liga 132). Si la API no responde, la app usa la copia local en `data/raw_mlb_api/`.

## Estructura

- `app.py`: interfaz y simulación.
- `scripts/predecir_2026_27.py`: cálculo del Elo histórico y reglas de la temporada.
- `data/`: resultados históricos (`juegos_lmp.csv`, `standings_lmp.csv`) y copia de respaldo de la temporada 2026-27.

## Limitaciones

Solo usa resultados de juegos. No considera lesiones, rotaciones ni refuerzos. Con 20 temporadas y 20 campeones, las probabilidades son orientativas. El formato de playoffs usado es un supuesto que conviene confirmar con el reglamento de la LMP.
