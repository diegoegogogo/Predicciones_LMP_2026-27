# Contexto para Cowork: predicción del campeón de la LMP

Lee este archivo antes de tocar nada. El README.md de esta carpeta es la especificación original del proyecto; este archivo registra el estado real y las decisiones pendientes.

## Qué estamos construyendo

Un proyecto de Machine Learning que estima, con las últimas 20 temporadas de la Liga Mexicana del Pacífico (LMP), la probabilidad de que cada equipo sea campeón. La salida es una tabla de probabilidades por equipo, no un solo nombre.

Autor: Diego (estudiante de IA y Ciencia de Datos, CUCEA, Guadalajara). Prefiere explicaciones visuales y resúmenes de una página en lugar de texto corrido.

## Estado actual (2026-12-04)

- **Base enriquecida con MLB Stats API (2026-12-04):** `scripts/enriquecer_carreras_mlb_api.py` completó las 174 filas de `data/standings_lmp.csv` usando `statsapi.mlb.com` (`leagueId=132`, `sportId=17`, caché en `data/raw_mlb_api/`).
  - 174 filas completas sin vacíos (incluye `carreras_a_favor`, `carreras_en_contra`, `diferencia_carreras` en las 20 temporadas y el récord de `2009-10`).
  - Se corrigió `2011-12` (Mochis `31-37`, Mazatlán `27-41`) tras verificarlo contra `standings`, pitcheo y marcadores juego por juego.
  - Todas las temporadas balancean exactamente en ganados/perdidos y carreras.
  - Además, se descargaron los resultados juego por juego de las 20 temporadas (`scripts/extraer_juegos_mlb_api.py` -> `data/juegos_lmp.csv`: **5,835 juegos** de temporada regular, coincidencia exacta **174/174** en ganados/perdidos contra `standings_lmp.csv`), dejando listo el insumo para construir `notebooks/04_elo_y_simulacion.ipynb`.
- `CSV/standings_lmp_20_temporadas.csv` es la plantilla anterior de 200 filas y queda reemplazada por `data/standings_lmp.csv`.
- Notebook 01 de exploración hecho (2026-12-04). El líder en puntos fue campeón 7 de 20 veces, 15 de 20 campeones terminaron en el top 3 de puntos y la persistencia del pct entre años es débil (r = 0.22).
- Decisiones (2026-12-04): la predicción se hace **al terminar la temporada regular** y la variable es `puntos_norm` (puntos totales escalados de 0 a 1 dentro de cada temporada), así que 2009-10 se conserva.
- Notebook 02 hecho. En LOSO, la logística (C = 1) tiene un log-loss de 1.950, contra 1.886 de la tabla de frecuencias por lugar y 2.158 del uniforme. La logística mejora al uniforme en 16 de 20 temporadas y la tabla en 13 de 20. Las predicciones están en `results/loso_02_logistica.csv`.
- Notebook 03 hecho (log-loss LOSO): XGBoost 1.758, RF 1.810, logística puntos+pct 1.874, logística 1.ª+2.ª vuelta 1.882 y tabla 1.886. La ventaja de los árboles no es significativa (el IC 95 % contra la tabla cruza el cero) y sobreajustan (brecha de 0.50 contra 0.02 de la logística). La 2.ª vuelta pesa el doble que la 1.ª. La validación anidada elige C = 10 o C = 100. Recomendación: modelo final = logística (puntos+pct o 1.ª+2.ª vuelta) con C anidado. Resultados en `results/loso_03_comparacion.csv` y `results/metricas_03_comparacion.csv`.
- Notebook 04 (Elo + Monte Carlo), **versión corregida** (2026-12-05): K, carry y H ya se eligen **dentro de cada pliegue LOSO** con solo las otras 19 temporadas (`scripts/modelos_lmp.py`). La versión anterior (log-loss 1.691) estaba optimista porque los parámetros veían las temporadas de prueba; se guarda en `notebooks/versiones_anteriores/`.
  - Log-loss LOSO **1.703**, prob. media al campeón 19.3 %, mejora al uniforme 18 de 20. IC 95 % de la mejora contra la tabla por lugar: +0.035 a +0.339.
  - K = 4 en 16 de 20 pliegues; carry entre 0.35 y 0.65; H entre 33.5 y 36.5 puntos Elo.
  - Parámetros con las 20 temporadas (para el pronóstico): K = 4, carry = 0.5, H = 34.85, en `results/elo_hiperparametros.json`. Son los mismos que usa `scripts/predecir_2026_27.py`, así que el pronóstico no cambió.
- Notebook 05 (comparación de modelos, 2026-12-05): 11 modelos con la misma validación LOSO. Resultados: Random Forest + carreras 1.689, Elo + MC 1.703, XGBoost 1.735, logística puntos + carreras 1.807, tabla por lugar 1.886, uniforme 2.158. Los tres primeros empatan estadísticamente (IC cruzan). El Elo gana en 40 % de los remuestreos, el más alto. Se puso piso de 0.5 % a los clasificadores para evitar log(0) en el árbol.
  - Resultados en `results/loso_05_comparacion.csv`, `results/comparacion_modelos_05.csv` y `results/metricas_05_comparacion.csv`.
- Experimento Random Forest con afinación anidada (2026-12-05, `scripts/rf_anidado_lmp.py`): log-loss 1.759 para RF + carreras y 1.908 sin carreras, contra 1.703 del Elo. El Elo gana en 68 % de los remuestreos. Los 1.689 de la comparación del notebook 05 usaban hiperparámetros elegidos a mano, así que estaban optimistas.
- **Decisión (2026-12-05): modelo final = Elo + Monte Carlo** (confirmado por Diego).
- Siguiente paso: generar la predicción de cierre de temporada regular 2026-27 (el pronóstico actual es de mitad de temporada) y cerrar la entrega final.
- Campeones recientes: 2022-23 Cañeros de Los Mochis; 2023-24 Naranjeros de Hermosillo; 2024-25 Charros de Jalisco; 2025-26 Charros de Jalisco (bicampeones).

## Decisión de datos (resuelta el 2026-12-04: opción 1)

Opciones que se consideraron:

1. **Armar con lo disponible.** Columnas: ganados, perdidos, pct, puntos, fue_campeon, y vueltas donde existan. Carreras vacías. El modelo se entrena sin variables de carreras. Las temporadas sin dato se marcan.
2. **Diego entrega sus propios datos.** Un CSV o Excel con carreras y vueltas. Se limpia y se ordena al formato del README.
3. **Ajustar el alcance.** Mantener solo el Enfoque 1 (regresión logística, Random Forest, XGBoost) y posponer el Elo hasta tener juego por juego.

No inventar datos ni rellenar carreras con valores estimados.

## Reglas del proyecto (no negociables)

- Cada fila es un equipo en una temporada, solo temporada regular. Nada de playoffs como entrada, porque hay fuga de información.
- Validación Leave-One-Season-Out. Nunca split aleatorio.
- Métricas: log-loss y calibración. No usar accuracy como métrica principal, porque hay solo 20 campeones.
- Orden de trabajo: baseline de regresión logística, luego Random Forest, luego XGBoost solo como comparación. No avanzar de paso sin revisar el anterior.
- Regresión lineal solo como paso intermedio opcional (predecir victorias o diferencia de carreras), nunca como modelo principal de probabilidades.
- Advertir que con 20 temporadas los modelos complejos se sobreajustan con facilidad.

## Entregables esperados

- `data/standings_lmp.csv`: base limpia, una fila por equipo-temporada.
- `notebooks/01_exploracion_datos.ipynb`
- `notebooks/02_baseline_regresion_logistica.ipynb`
- `notebooks/03_random_forest_y_comparacion.ipynb`
- `notebooks/04_elo_y_simulacion.ipynb` (solo si hay datos juego por juego)
- `results/probabilidades_campeon.csv`
- Una explicación breve de limitaciones: pocos datos, pocos campeones distintos, riesgo de sobreajuste.

## Cómo quiere Diego que le entreguen

- En español.
- Visual: tablas, diagramas o un resumen de una página antes que párrafos largos.
- Antes de avanzar a un paso nuevo, mostrar el resultado del anterior y esperar su visto bueno.

## Primer paso para Cowork

1. Preguntarle a Diego cuál de las tres opciones de datos elige.
2. Según la respuesta, crear el CSV o recibir su archivo.
3. Solo después, empezar el notebook 01 de exploración.
