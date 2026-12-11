# Predicción del campeón de la Liga Mexicana del Pacífico

Proyecto de Machine Learning para estimar, con datos de las últimas 20 temporadas de la Liga Mexicana del Pacífico (LMP), qué equipo tiene más probabilidades de ser el próximo campeón.

El resultado que busca el proyecto no es un solo nombre. Es una tabla de probabilidades por equipo, por ejemplo:

| Equipo | Probabilidad de ser campeón |
| --- | ---: |
| Naranjeros de Hermosillo | 32% |
| Charros de Jalisco | 24% |
| Águilas de Mexicali | 18% |

> Esta tabla es solo un ejemplo del formato de salida, no una predicción del proyecto.

## Objetivo

- Construir una base de datos con los standings de temporada regular de las últimas 20 temporadas.
- Entrenar un modelo que estime la probabilidad de que cada equipo sea campeón.
- Comparar varios modelos con una validación honesta, pensada para predecir una temporada futura.
- Llegar a una segunda versión más realista con rating Elo y simulación de playoffs.

## Por qué no es regresión lineal

Predecir al campeón es un problema de **clasificación**, no de regresión.

El campeón es una categoría: un equipo fue campeón o no fue campeón. En los datos eso se representa como `fue_campeon = 1` o `fue_campeon = 0`.

La regresión lineal está pensada para números continuos y puede entregar valores sin sentido como probabilidad, por ejemplo 1.3 o -0.2.

La regresión lineal sí tiene un lugar en el proyecto, pero como paso intermedio:

- Predecir el número de victorias de un equipo, que sí es un número continuo.
- Predecir su diferencia de carreras.
- Ordenar a los equipos según esa predicción.

El modelo principal, en cambio, debe entregar probabilidades entre 0 y 1.

## Datos que se necesitan

Cada fila de la base de datos es un equipo en una temporada, con datos de **temporada regular únicamente**.

| Columna | Qué significa |
| --- | --- |
| `temporada` | Temporada, por ejemplo 2024-25 |
| `equipo` | Nombre del equipo |
| `ganados` | Juegos ganados |
| `perdidos` | Juegos perdidos |
| `pct` | Porcentaje de ganados |
| `carreras_a_favor` | Carreras anotadas |
| `carreras_en_contra` | Carreras recibidas |
| `diferencia_carreras` | Carreras a favor menos carreras en contra |
| `puntos_1ra_vuelta` | Puntos de la primera vuelta |
| `puntos_2da_vuelta` | Puntos de la segunda vuelta |
| `fue_campeon` | Variable objetivo: 1 si fue campeón, 0 si no |

### El problema de tener pocos datos

Con 20 temporadas y 10 equipos por temporada, la base completa tiene **200 filas y 20 campeones**.

Se eligieron 20 temporadas como punto medio: el doble de datos que con 10, sin retroceder a épocas con otro formato y menos equipos. La LMP nació en 1945, pero las primeras temporadas tenían solo 4 equipos y un formato muy distinto al actual, por lo que esos datos compararían mal con los de hoy.

Eso condiciona todo el proyecto:

- Los modelos complejos se sobreajustan con facilidad.
- En 20 años hay más equipos distintos campeones que en 5 o 10 años, pero los históricos siguen dominando, así que el modelo tenderá a favorecer a los equipos con más títulos.
- Como contexto, los campeones recientes mencionados al plantear el proyecto fueron Charros de Jalisco en 2024-25 y 2025-26, Naranjeros de Hermosillo en 2023-24 y Cañeros de Los Mochis en 2022-23.

Por eso el proyecto empieza con un modelo simple e interpretable y solo avanza a modelos más complejos para comparar.

## Enfoque 1: modelo directo por equipo-temporada

Este es el primer enfoque y el punto de partida. El modelo recibe las estadísticas de temporada regular de cada equipo y estima su probabilidad de ser campeón.

### Modelos recomendados, en este orden

1. **Regresión Logística — el baseline**

   Es el primer modelo a entrenar. Es interpretable: permite ver cuánto sube la probabilidad de ser campeón por cada victoria extra o por cada carrera adicional de diferencia. En scikit-learn es `LogisticRegression`.

2. **Random Forest — el segundo paso**

   Captura relaciones no lineales. Por ejemplo, que no basta con ganar muchos juegos, también importa la diferencia de carreras. En scikit-learn es `RandomForestClassifier`.

3. **Gradient Boosting / XGBoost — solo para comparar**

   Suele dar el mejor resultado en datos tabulares como estos, pero también es el que más fácil se sobreajusta cuando hay pocos datos. Se usa al final, para comparar contra los dos anteriores, no como modelo principal desde el inicio.

## Enfoque 2: Elo + simulación Monte Carlo

Este es el enfoque que se usa en serio para predecir deportes y el que convierte el proyecto en su versión completa.

Funciona en tres pasos:

1. **Calcular un rating Elo por equipo**

   Cada equipo tiene un rating que sube o baja después de cada juego, según el resultado y la fuerza del rival al que ganó o contra el que perdió.

2. **Predecir la probabilidad de ganar cada juego**

   Con la diferencia de Elo entre dos equipos se entrena un modelo sencillo que estima la probabilidad de que uno le gane al otro en un juego individual.

3. **Simular los playoffs 10,000 veces**

   Se simula la postemporada completa muchas veces con esas probabilidades y se cuenta en cuántas simulaciones queda campeón cada equipo. Esa frecuencia es su probabilidad estimada de ser campeón.

La ventaja de este enfoque es que no intenta adivinar un único campeón: entrega probabilidades para todos los equipos, que es una respuesta más útil y más honesta.

## Validación y errores a evitar

### No usar datos de playoffs como entrada

Si el modelo usa resultados de playoffs para predecir al campeón, hay fuga de información: ya estaría usando datos que revelan quién avanzó. Todas las variables de entrada deben venir solo de la temporada regular.

### No dividir train y test al azar

La división aleatoria no simula el problema real, que es predecir una temporada que todavía no se juega.

La validación correcta es **Leave-One-Season-Out**:

- Se entrena con 9 temporadas y se prueba con la temporada que quedó fuera.
- Se repite el proceso dejando fuera una temporada distinta cada vez.
- Así, cada prueba equivale a predecir una temporada futura.

### Medir con log-loss y calibración, no solo con accuracy

Con solo 20 campeones en los datos, acertar al campeón exacto es muy difícil y el accuracy dice poco.

- **Log-loss:** penaliza más al modelo cuando está muy seguro y se equivoca.
- **Calibración:** revisa si las probabilidades significan lo que dicen. Si el modelo le dio 30% de probabilidad al campeón real, eso ya es un buen resultado, aunque no haya sido su primera opción.

## Plan paso a paso

1. Armar el CSV con los standings por temporada, usando solo datos de temporada regular de las últimas 20 temporadas.
2. Revisar el CSV: una fila por equipo-temporada, sin datos de playoffs y con `fue_campeon` bien marcado.
3. Entrenar el baseline con Regresión Logística.
4. Evaluar con Leave-One-Season-Out, reportando log-loss y calibración de las probabilidades.
5. Entrenar Random Forest y comparar sus resultados contra el baseline.
6. Probar Gradient Boosting / XGBoost solo como comparación adicional.
7. Opcional, con regresión lineal: predecir victorias o diferencia de carreras y ordenar a los equipos por esa predicción.
8. Construir el rating Elo juego por juego.
9. Estimar la probabilidad de ganar cada juego a partir del Elo.
10. Simular los playoffs 10,000 veces y calcular la probabilidad de campeonato de cada equipo.

No se avanza al siguiente paso hasta terminar y revisar el anterior.

## Tecnologías

- Python
- pandas, para armar y limpiar la base de datos
- scikit-learn, para `LogisticRegression`, `RandomForestClassifier` y la regresión lineal del paso intermedio
- XGBoost, opcional, solo en la fase de comparación

## Estructura propuesta del repositorio

```text
lmp-prediccion-campeon/
├── README.md
├── data/
│   └── standings_lmp.csv
├── notebooks/
│   ├── 01_exploracion_datos.ipynb
│   ├── 02_baseline_regresion_logistica.ipynb
│   ├── 03_random_forest_y_comparacion.ipynb
│   └── 04_elo_y_simulacion.ipynb
└── results/
    └── probabilidades_campeon.csv
```

## Resultados esperados

- Una base de datos limpia y reutilizable de standings de la LMP.
- Una comparación honesta de modelos, con la misma validación para todos.
- Una tabla final de probabilidades de campeonato por equipo, en lugar de una sola predicción cerrada.
- Una explicación de las limitaciones: pocos datos, pocos campeones distintos y el riesgo de sobreajuste en los modelos complejos.
