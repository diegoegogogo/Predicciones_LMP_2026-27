# Benchmark optimizado (validación + prueba)

- Validación: temporadas 2009-10 a 2016-17 (31 configuraciones).
- Prueba: temporadas 2017-18 a 2025-26 (una sola evaluación).

## Mejor configuración por modelo (elegida solo con validación)

| modelo | conjunto | hiperparametros | log_loss_val | brier_val | accuracy_val |
| --- | --- | --- | --- | --- | --- |
| Elo | elo | - | 0.68644 | 0.24665 | 0.55227 |
| Regresion Logistica | compacto | C=0.01 | 0.68680 | 0.24684 | 0.55180 |
| Gradient Boosting | compacto | prof=2 iter=50 hoja=50 | 0.68766 | 0.24726 | 0.55088 |

## Resultado en prueba

| modelo | hiperparametros | dif_vs_elo | ic95_bajo | ic95_alto | temporadas_mejor_que_elo | log_loss | brier | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Elo | - | 0.00000 | 0.00000 | 0.00000 | - | 0.68514 | 0.24603 | 0.55166 |
| Regresion Logistica | C=0.01 | 0.00059 | -0.00089 | 0.00204 | 5/9 | 0.68589 | 0.24639 | 0.54536 |
| Gradient Boosting | prof=2 iter=50 hoja=50 | 0.00168 | -0.00077 | 0.00398 | 3/9 | 0.68688 | 0.24687 | 0.54851 |
