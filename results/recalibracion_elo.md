# Recalibración del Elo con logística (Platt)

- Validación: 2009-10 a 2016-17 (2162 juegos).
- Prueba: 2017-18 a 2025-26 (2855 juegos), una sola evaluación.
- Decisión con validación: Platt NO mejora el log-loss del Elo crudo.
- Parámetros con toda la historia (para la app): a = 0.20180, b = 0.006344.

## Validación

| modelo | log_loss | brier | accuracy | ece |
| --- | --- | --- | --- | --- |
| Elo crudo | 0.68644 | 0.24665 | 0.55227 | 0.02982 |
| Elo + Platt walk-forward | 0.68649 | 0.24668 | 0.55227 | 0.02976 |

## Prueba

| modelo | log_loss | brier | accuracy | ece | dif_vs_crudo | ic95_bajo | ic95_alto | temporadas_mejor_que_crudo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Elo crudo | 0.68514 | 0.24603 | 0.55166 | 0.01653 | 0.00000 | 0.00000 | 0.00000 | - |
| Elo + Platt walk-forward | 0.68538 | 0.24615 | 0.55061 | 0.02541 | 0.00024 | -0.00008 | 0.00060 | 4/9 |
