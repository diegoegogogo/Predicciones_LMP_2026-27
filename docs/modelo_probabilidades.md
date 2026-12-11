# Probabilidades de cada juego: método y validación

Este documento explica cómo la app calcula la probabilidad de victoria de cada juego, qué se probó para mejorarla y qué resultó.

## 1. Cómo se calcula hoy

1. **Elo por equipo.** Cada equipo empieza en 1500. Tras cada juego, el rating sube o baja con `K = 4`. Entre temporadas, la diferencia con 1500 se conserva al 50 % por temporada de ausencia (`CARRY = 0.5`). Solo cuentan victorias y derrotas; las carreras no entran al Elo.
2. **Probabilidad de cada juego.** Una regresión logística convierte la diferencia de Elo en probabilidad de victoria del local:

   `P(local gana) = sigmoide(a + b · ΔElo)`, con `a = 0.20145` y `b = 0.0063078`.

   Estos parámetros los ajusta `fit_logistic` en `scripts/predecir_2026_27.py` con toda la historia (20 temporadas, 5,835 juegos).

**Advertencia:** como los parámetros se ajustan con toda la historia, cualquier evaluación de la app sobre datos pasados es optimista. Para el pronóstico de 2026-27 es el enfoque correcto; para medir desempeño, usa los resultados de la sección 2.

## 2. Pruebas realizadas (walk-forward)

Todas las pruebas usan el mismo protocolo: cada temporada se predice con un modelo entrenado solo con temporadas anteriores. Los juegos empatados se excluyen de las métricas.

- **Validación:** temporadas 2009-10 a 2016-17. Se usa para elegir configuraciones.
- **Prueba:** temporadas 2017-18 a 2025-26. Se evalúa una sola vez, sin usarla para decidir.

### 2.1 Backtest de variantes de Elo (`src/backtest_elo.py`)

5,822 juegos decididos. Log-loss (menor es mejor):

| Variante | Log-loss |
|---|---:|
| Moneda al aire | 0.6931 |
| Solo localía | 0.6888 |
| **v0 (localía + herencia 0.5, sin margen de carreras)** | **0.6865** |
| Mejor variante con margen truncado | 0.6855 |

Quitar la localía empeora el log-loss unas 0.005. El margen de carreras mejora apenas 0.0009, con IC que roza cero.

### 2.2 Benchmark de modelos juego a juego (`src/benchmark_modelos_juego.py`)

5,017 juegos (2009-10 a 2025-26), con features solo de juegos previos:

| Modelo | Log-loss | Brier | Accuracy |
|---|---:|---:|---:|
| **Elo** | **0.6857** | **0.2463** | 55.2 % |
| Regresión logística | 0.6871 | 0.2469 | 55.6 % |
| Gradient boosting | 0.6966 | 0.2514 | 54.2 % |

El gradient boosting empeora 0.0115 frente al Elo (IC 95 % excluye cero) y está peor calibrado (ECE 0.047 contra 0.009).

### 2.3 Optimización de la logística y el boosting (`src/optimizar_benchmark.py`)

Hiperparámetros y conjuntos de variables elegidos solo con validación; prueba evaluada una vez:

| Modelo | Dif. vs Elo (prueba) | IC 95 % | Temporadas mejor que Elo |
|---|---:|---|---:|
| Logística (C = 0.01, variables compactas) | +0.0006 | [−0.0009, +0.0020] | 5/9 |
| Gradient boosting (profundidad 2, 50 iteraciones) | +0.0017 | [−0.0008, +0.0040] | 3/9 |

Ninguna diferencia es significativa, y ambos quedan ligeramente peor que el Elo.

### 2.4 Recalibración del Elo con logística (`src/recalibrar_elo.py`)

Se ajusta `sigmoide(a + b · ΔElo)` solo con temporadas anteriores:

| Conjunto | Elo crudo | Elo + Platt | Dif. (IC 95 %) |
|---|---:|---:|---|
| Validación | 0.68644 | 0.68649 | no mejora |
| Prueba | 0.68515 | 0.68538 | +0.00024 [−0.00008, +0.00060] |

Platt no mejora el log-loss y empeora un poco la calibración en prueba (ECE 0.017 → 0.025). Los parámetros de Platt con toda la historia (`a = 0.20180`, `b = 0.006344`) son prácticamente iguales a los que usa la app, por eso la app ya incluye esta calibración.

## 3. Conclusiones

- El Elo con localía y herencia entre temporadas es el modelo más sólido de los probados.
- Ni la logística, ni el gradient boosting, ni la recalibración con logística mejoran al Elo en validación fuera de muestra.
- La diferencia entre modelos es pequeña: predecir un juego individual es difícil, y la accuracy ronda 55 %.
- **Decisión:** la app mantiene el modelo actual sin cambios.
- La regresión logística y el gradient boosting están disponibles en el selector de modelo de la app solo como comparación (forma reciente congelada al día de corte; código en `scripts/modelos_alternativos.py`). El modelo principal sigue siendo Elo + Monte Carlo.
- La página **Metodología** de la app explica estos modelos para un público general.

## 4. Límites

- Solo se usan resultados y carreras históricas. No hay datos de abridores, lesiones, alineaciones ni clima.
- Las probabilidades de campeón son orientativas: la muestra de campeones es de 20 temporadas.
- El formato de playoffs (8 equipos, cuartos 1-8, 4-5, 2-7, 3-6, series 2-3-2) sigue sin confirmar oficialmente.
