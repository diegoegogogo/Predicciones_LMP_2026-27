# Recomendaciones de Modelado y Benchmark de Juegos — Proyecto LMP

Este documento resume la revisión técnica del repositorio frente a las recomendaciones de modelado, los riesgos de fuga de datos (*data leakage*) detectados y el plan propuesto para implementar un benchmark reproducible de predicción juego a juego.

---

## 1. Diagnóstico del estado actual del repositorio

### Arquitectura e interfaz
- **Interfaz actual:** No existe una aplicación en Streamlit. El proyecto genera un dashboard HTML estático (`app/index.html`) a partir de `app/plantilla.html` mediante `scripts/generar_app_lmp.py`.
- **Implicación para UX:** Si en una etapa posterior se mantiene HTML estático, las métricas y probabilidades de los nuevos modelos pueden precalcularse en `scripts/generar_app_lmp.py` e incrustarse en el JSON de la plantilla. Si se desea reentrenamiento o simulación interactiva en vivo, habría que migrar la vista a Streamlit.

### Datos disponibles
- **`data/juegos_lmp.csv`:** Contiene **5,835 partidos** desde `2006-07` hasta `2025-26`, con columnas `temporada`, `fecha`, `fecha_hora_utc`, `juego_num`, `game_pk`, `local`, `visitante`, `carreras_local`, `carreras_visitante`, `resultado_local` (`1`, `0` o `0.5` para empates) y `estado`.
- **`data/standings_lmp.csv` y `data/raw_mlb_api/`:** Caché JSON de la API de MLB Stats (`schedule_R`, `standings`, `hitting`, `pitching` desde 2006) y datos de la temporada en curso (`2026-27`).

### Modelado actual
- **Predicción de campeón (nivel equipo-temporada):** Ya existe una comparativa completa en `results/comparacion_modelos_05.csv` y `results/metricas_05_comparacion.csv` (200 filas, validación *Leave-One-Season-Out*) con **Random Forest + carreras** (`log-loss` 1.6891), **Elo + Monte Carlo** (`log-loss` 1.7025), **XGBoost** (`log-loss` 1.7349), **Regresión Logística** y **Gradient Boosting**.
- **Elo + Monte Carlo (`scripts/predecir_2026_27.py`):** Calcula ratings Elo históricos (`K_OPT = 4.0`, `CARRY_OPT = 0.50`), ajusta una regresión logística de una variable ($\Delta\text{Elo} \to P(\text{gana local})$), actualiza con los juegos disputados de `2026-27` y simula 20,000 veces el cierre de temporada regular y playoffs (8 equipos, formato 2-3-2).
- **Backtest de Elo (`src/backtest_elo.py`):** Ya implementa evaluación *walk-forward* juego a juego para variantes de Elo (localía expansiva, herencia entre temporadas y margen de carreras).

---

## 2. Riesgos de *data leakage* y limitaciones de datos

1. **Parámetros globales en `scripts/predecir_2026_27.py`:** La ventaja de localía `H` y la regresión logística $\Delta\text{Elo} \to P(\text{local})$ se ajustan con toda la muestra histórica (válido para pronóstico futuro, pero **no** para evaluar rendimiento histórico). En el benchmark se debe usar cálculo estrictamente *walk-forward*.
2. **Orden cronológico y dobles carteleras (`juego_num`):** Ordenar solo por `fecha` puede mezclar el orden real cuando hay doble cartelera. Se debe ordenar por `["temporada", "fecha", "fecha_hora_utc", "game_pk"]` y actualizar estadísticas **después** de predecir cada partido.
3. **Estadísticas agregadas de temporada:** No usar `standings_lmp.csv`, `hitting.json` ni `pitching.json` como *features* de un partido, ya que contienen información del cierre de temporada. Todas las *features* deben derivarse exclusivamente de juegos previos en `juegos_lmp.csv`.
4. **Empates (`resultado_local == 0.5`):** Deben excluirse de las métricas binarias (`Log Loss`, `Brier Score`, `Accuracy`), aunque pueden seguir actualizando el Elo y las rachas.
5. **Variables ausentes en el histórico:** `juegos_lmp.csv` no incluye pitchers abridores, lesiones ni alineaciones.
6. **Tamaño de muestra por temporada:** Cada temporada tiene ~300–350 juegos (~68 por equipo), por lo que modelos basados en árboles (Gradient Boosting) requieren regularización y profundidad baja para evitar sobreajuste.

---

## 3. Plan recomendado para el benchmark juego a juego

### Paso 1: Nuevo módulo reproducible (sin tocar el flujo actual)
- Crear `src/benchmark_modelos_juego.py`, manteniendo intactos `scripts/predecir_2026_27.py` y `scripts/generar_app_lmp.py`.

### Paso 2: *Features* estrictamente pre-partido (*walk-forward*)
- **Elo previo:** `elo_local_pre`, `elo_visitante_pre`, `diff_elo` y `p_elo` (con ventaja de localía `H` expansiva calculada solo con juegos anteriores).
- **Ventanas móviles (últimos $N = 10$ y $N = 20$ juegos):** porcentaje de victorias, promedio de carreras anotadas, promedio de carreras permitidas y diferencial de carreras por juego para local y visitante.
- **Contexto de calendario:** días de descanso desde el último partido (`rest_local`, `rest_visitante`) y juegos disputados en la temporada.

### Paso 3: Modelos a comparar
1. **Elo actual** (baseline dinámico).
2. **Regresión Logística** (`StandardScaler` + `LogisticRegression` con regularización L2).
3. **Gradient Boosting** (`HistGradientBoostingClassifier` o `XGBClassifier`, con profundidad y `learning_rate` controlados).
4. *(Opcional futuro)* **Ensemble:** promedio simple o ponderado de las probabilidades antes de alimentar la simulación Monte Carlo.

### Paso 4: Validación temporal y métricas
- **Validación *walk-forward* por temporada:** entrenar con temporadas $1 \dots t-1$ y evaluar en la temporada $t$ (iniciando tras un mínimo de temporadas iniciales para estabilizar promedios). Nunca usar cortes aleatorios.
- **Métricas:** **Log Loss**, **Brier Score** y **Accuracy** sobre juegos decididos (`resultado_local != 0.5`), con desglose global y por temporada.

### Paso 5: Salidas del benchmark
- `results/benchmark_juegos_metricas.csv`: tabla comparativa de métricas por modelo.
- `results/benchmark_juegos_predicciones.csv`: probabilidades predichas por partido y modelo para consulta y análisis.
