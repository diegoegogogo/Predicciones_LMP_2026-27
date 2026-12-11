# Fase 2-3: backtesting de variantes de Elo (juego por juego)

Juegos decididos (sin empates): 5,822. Temporadas 2006-07 a 2025-26. Predicción walk-forward: cada juego usa solo juegos anteriores. K fijo = 4.

## Tabla de variantes (ordenada por log-loss)

| Variante | Log-loss | Brier | Accuracy |
| --- | ---: | ---: | ---: |
| BASELINE moneda 50 % | 0.6931 | 0.2500 | 0.450 |
| BASELINE localía expansiva | 0.6888 | 0.2478 | 0.550 |
| herencia=0.5 | localía=sí | margen=truncado | 0.6855 | 0.2462 | 0.551 |
| herencia=0.25 | localía=sí | margen=truncado | 0.6856 | 0.2463 | 0.551 |
| herencia=0.5 | localía=sí | margen=logaritmico | 0.6857 | 0.2463 | 0.551 |
| herencia=0.75 | localía=sí | margen=truncado | 0.6858 | 0.2463 | 0.554 |
| herencia=0.25 | localía=sí | margen=logaritmico | 0.6859 | 0.2464 | 0.550 |
| herencia=0.75 | localía=sí | margen=logaritmico | 0.6859 | 0.2464 | 0.550 |
| herencia=0 | localía=sí | margen=truncado | 0.6861 | 0.2465 | 0.550 |
| herencia=0 | localía=sí | margen=logaritmico | 0.6863 | 0.2466 | 0.548 |
| herencia=0.5 | localía=sí | margen=ninguno | 0.6865 | 0.2467 | 0.551 |
| herencia=0.75 | localía=sí | margen=ninguno | 0.6866 | 0.2467 | 0.550 |
| herencia=0.25 | localía=sí | margen=ninguno | 0.6867 | 0.2468 | 0.548 |
| herencia=0 | localía=sí | margen=ninguno | 0.6871 | 0.2470 | 0.546 |
| herencia=0.5 | localía=no | margen=truncado | 0.6898 | 0.2484 | 0.538 |
| herencia=0.25 | localía=no | margen=truncado | 0.6900 | 0.2484 | 0.531 |
| herencia=0.5 | localía=no | margen=logaritmico | 0.6900 | 0.2485 | 0.534 |
| herencia=0.75 | localía=no | margen=truncado | 0.6902 | 0.2485 | 0.536 |
| herencia=0.25 | localía=no | margen=logaritmico | 0.6902 | 0.2485 | 0.531 |
| herencia=0.75 | localía=no | margen=logaritmico | 0.6903 | 0.2486 | 0.533 |
| herencia=0 | localía=no | margen=truncado | 0.6904 | 0.2486 | 0.524 |
| herencia=0 | localía=no | margen=logaritmico | 0.6906 | 0.2487 | 0.526 |
| herencia=0.5 | localía=no | margen=ninguno | 0.6909 | 0.2489 | 0.526 |
| herencia=0.75 | localía=no | margen=ninguno | 0.6910 | 0.2489 | 0.525 |
| herencia=0.25 | localía=no | margen=ninguno | 0.6911 | 0.2490 | 0.528 |
| herencia=0 | localía=no | margen=ninguno | 0.6915 | 0.2492 | 0.521 |

## Diferencia de log-loss contra el modelo v0 (herencia=0.5 | localía=sí | margen=ninguno)

Diferencia = variante − v0. Negativa = la variante predice mejor. El IC 95 % remuestrea temporadas completas.
Si el IC cruza cero, la diferencia no es clara.

| Variante | Dif. log-loss | IC 95 % bajo | IC 95 % alto |
| --- | ---: | ---: | ---: |
| herencia=0.5 | localía=sí | margen=truncado | -0.0009 | -0.0018 | -0.0001 |
| herencia=0.25 | localía=sí | margen=truncado | -0.0008 | -0.0016 | -0.0001 |
| herencia=0.5 | localía=sí | margen=logaritmico | -0.0008 | -0.0013 | -0.0002 |
| herencia=0.25 | localía=sí | margen=logaritmico | -0.0006 | -0.0012 | -0.0001 |
| herencia=0.75 | localía=sí | margen=truncado | -0.0006 | -0.0020 | +0.0010 |
| herencia=0 | localía=sí | margen=truncado | -0.0005 | -0.0014 | +0.0005 |
| herencia=0.75 | localía=sí | margen=logaritmico | -0.0005 | -0.0016 | +0.0008 |
| herencia=0 | localía=sí | margen=logaritmico | -0.0003 | -0.0011 | +0.0006 |
| herencia=0.25 | localía=sí | margen=ninguno | +0.0002 | -0.0003 | +0.0006 |
| herencia=0.75 | localía=sí | margen=ninguno | +0.0002 | -0.0004 | +0.0008 |
| herencia=0 | localía=sí | margen=ninguno | +0.0005 | -0.0003 | +0.0014 |
| herencia=0.5 | localía=no | margen=truncado | +0.0036 | +0.0010 | +0.0061 |
| herencia=0.25 | localía=no | margen=truncado | +0.0037 | +0.0015 | +0.0059 |
| herencia=0.5 | localía=no | margen=logaritmico | +0.0038 | +0.0012 | +0.0061 |
| herencia=0.25 | localía=no | margen=logaritmico | +0.0039 | +0.0017 | +0.0061 |
| herencia=0.75 | localía=no | margen=truncado | +0.0040 | +0.0008 | +0.0070 |
| herencia=0 | localía=no | margen=truncado | +0.0041 | +0.0020 | +0.0062 |
| herencia=0.75 | localía=no | margen=logaritmico | +0.0041 | +0.0011 | +0.0069 |
| herencia=0 | localía=no | margen=logaritmico | +0.0043 | +0.0022 | +0.0064 |
| herencia=0.5 | localía=no | margen=ninguno | +0.0046 | +0.0023 | +0.0068 |
| herencia=0.25 | localía=no | margen=ninguno | +0.0047 | +0.0027 | +0.0069 |
| herencia=0.75 | localía=no | margen=ninguno | +0.0048 | +0.0021 | +0.0072 |
| herencia=0 | localía=no | margen=ninguno | +0.0051 | +0.0030 | +0.0073 |

## Lectura

- Las variantes con carreras se comparan contra la misma base de juegos y el mismo K.
- K no se optimizó en esta corrida; se usa 4, como en el modelo v0.
- Esta es la validación juego por juego del plan (Fase 3). La decisión final se toma con estos números.
