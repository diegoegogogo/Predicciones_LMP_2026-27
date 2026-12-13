# Predicciones LMP 2026-27

**Tabla de posiciones en vivo y probabilidades de campeonato para la Liga Mexicana del Pacífico**, con un modelo Elo validado sobre 20 temporadas y simulación Monte Carlo de la temporada regular y los playoffs.

[![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://prediccioneslmp2026-27.streamlit.app/)

**App en vivo:** https://prediccioneslmp2026-27.streamlit.app/

---

## Qué hace

- **Tabla de posiciones** de la temporada 2026-27 con datos de la API pública de MLB Stats, puntos provisionales de la 2.ª vuelta y la zona de clasificación a playoffs.
- **Probabilidades por equipo** de clasificar a playoffs, llegar a la final y ser campeón, calculadas con miles de simulaciones del resto de la temporada.
- **Selector de modelo:** el Elo es el modelo principal; la regresión logística y el gradient boosting se pueden elegir para comparar cómo cambian las probabilidades.
- **Escenarios interactivos:** fija el resultado de cualquier juego pendiente y ve cómo cambian las probabilidades frente al modelo base.
- **Comparación de modelos:** resultados fuera de muestra del Elo contra regresión logística, gradient boosting y una recalibración del propio Elo.
- **Histórico** de campeones y títulos por equipo desde 2006-07.
- **Página de Metodología:** explica Elo, Monte Carlo, regresión logística, gradient boosting y recalibración logística, en general y como se aplican en este proyecto.

## Resultados principales

| Pregunta | Resultado |
|---|---|
| ¿El modelo supera a una regla simple para predecir al campeón? | Sí. Validación dejando fuera una temporada a la vez: log-loss **1.703** del Elo + Monte Carlo frente a **1.886** de usar la posición en la tabla. |
| ¿Algún modelo de machine learning predice mejor cada juego? | No. En 9 temporadas de prueba (2,855 juegos), ni la regresión logística, ni el gradient boosting, ni la recalibración del Elo lo superan de forma significativa. |
| ¿Qué tan predecible es un juego individual? | Poco: la precisión ronda **55 %**, apenas sobre el 50 % del azar. Por eso las probabilidades de campeón deben leerse como orientativas. |

Comparación fuera de muestra (temporadas 2017-18 a 2025-26, log-loss menor es mejor):

| Modelo | Log-loss | Diferencia vs. Elo | IC 95 % |
|---|---:|---:|---|
| **Elo (usado en la app)** | **0.6851** | — | — |
| Elo + recalibración logística | 0.6854 | +0.0002 | [−0.0001, +0.0006] |
| Regresión logística | 0.6859 | +0.0006 | [−0.0009, +0.0020] |
| Gradient boosting | 0.6869 | +0.0017 | [−0.0008, +0.0040] |

## Metodología

1. **Rating Elo por equipo.** Se calcula juego a juego con los 5,835 partidos de temporada regular de 2006-07 a 2025-26 (K = 4, ventaja de local y conservación del 50 % del rating entre temporadas). Solo usa victorias y derrotas.
2. **Probabilidad de cada juego.** Una regresión logística convierte la diferencia de Elo en probabilidad de victoria del equipo local.
3. **Simulación Monte Carlo.** Se simulan los juegos pendientes, se asignan los puntos de la 2.ª vuelta por posición (10, 9, 8 … 3.5), se aplican los desempates oficiales (% G/P entre empatados, dominio, Run-Average y sorteo), se arma la siembra y se juegan los playoffs a 7 juegos con formato 2-3-2.
4. **Validación sin fuga de información.** Cada modelo se evalúa en una temporada usando solo datos de temporadas anteriores (*walk-forward*). Los hiperparámetros se eligen con un bloque de validación (2009-10 a 2016-17) y el bloque de prueba se evalúa una sola vez.

En la app, la regresión logística y el gradient boosting usan el Elo más la forma reciente (carreras y victorias de los últimos 10 y 20 juegos) y los días de descanso. La forma se congela al día de corte para los juegos simulados.

La explicación para aficionados está en la página **Metodología** de la app; el detalle técnico de las pruebas, en [`docs/modelo_probabilidades.md`](docs/modelo_probabilidades.md).

## Tecnologías

Python · pandas · NumPy · scikit-learn · Streamlit · API de MLB Stats

## Ejecutar en local

```bash
git clone https://github.com/diegoegogogo/Predicciones_LMP_2026-27.git
cd Predicciones_LMP_2026-27
pip install -r requirements.txt
streamlit run app.py
```

La app consulta la API de MLB Stats al iniciar. Si no hay conexión, usa la copia guardada en `data/raw_mlb_api/`.

## Estructura del repositorio

```
├── app.py                       # App de Streamlit: tablero, simulación, metodología y aviso de privacidad
├── scripts/
│   ├── predecir_2026_27.py      # Elo histórico, conversión logística y reglas de la temporada
│   └── modelos_alternativos.py  # Regresión logística y gradient boosting (modelos de comparación)
├── data/
│   ├── juegos_lmp.csv           # 5,835 juegos históricos (2006-07 a 2025-26)
│   ├── standings_lmp.csv        # Tablas finales y campeones por temporada
│   ├── raw_mlb_api/             # Copia de respaldo de la temporada 2026-27
│   └── comparacion/             # Resultados del benchmark de modelos
├── docs/
│   └── modelo_probabilidades.md # Método y validación de las probabilidades
├── .streamlit/config.toml       # Tema visual
└── requirements.txt
```

## Limitaciones

- El modelo solo usa resultados de juegos. No considera abridores, lesiones, alineaciones ni refuerzos de playoffs.
- Los juegos simulados no tienen marcador: el Run-Average del 3.er criterio de desempate usa las carreras reales a la fecha.
- Con 20 temporadas, la muestra de campeones es pequeña: las probabilidades son una estimación, no una certeza.

## Aviso

Proyecto personal de portafolio, público, gratuito y sin fines de lucro. No tiene afiliación oficial con la Liga Mexicana del Pacífico, sus clubes ni sus patrocinadores. La app no recaba datos personales; los detalles están en su página de *Aviso de privacidad*.

## Autor

**Diego Garibay** — Estudiante de Inteligencia Artificial y Ciencia de Datos en el Centro Universitario de Guadalajara (CUGDL), Universidad de Guadalajara.

GitHub: [@diegoegogogo](https://github.com/diegoegogogo)
