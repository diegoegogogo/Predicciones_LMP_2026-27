# Diagnóstico: caso Charros (Fase 1.3) y caso Mayos (Fase 4.4)

Datos: `data/raw_mlb_api` (corte 2026-12-09), 97 juegos pendientes, 100,000 simulaciones, semilla 42.

## 1. Descomposición del Elo actual

- *Elo cierre 2025-26*: rating al terminar la temporada anterior, con el modelo actual (peso 0.5 entre temporadas).
- *Herencia (peso 0.5)*: `0.5 × (Elo cierre − 1500)`. Positiva si el equipo terminó la temporada anterior arriba de 1500.
- *Elo 2026-27 actual*: después de los juegos ya jugados.

| Equipo | Elo cierre 2025-26 | Herencia (peso 0.5) | Elo 2026-27 actual |
| --- | ---: | ---: | ---: |
| Cañeros de Los Mochis | 1517.60 | 8.80 | 1524.90 |
| Naranjeros de Hermosillo | 1532.00 | 16.00 | 1521.60 |
| Tomateros de Culiacán | 1530.30 | 15.10 | 1520.70 |
| Águilas de Mexicali | 1497.10 | -1.40 | 1519.10 |
| Charros de Jalisco | 1518.30 | 9.20 | 1505.80 |
| Algodoneros de Guasave | 1479.80 | -10.10 | 1505.70 |
| Yaquis de Obregón | 1518.60 | 9.30 | 1503.10 |
| Jaguares de Nayarit | 1522.20 | 11.10 | 1495.30 |
| Venados de Mazatlán | 1458.70 | -20.70 | 1469.20 |
| Mayos de Navojoa | 1458.30 | -10.40 | 1461.50 |

## 2. Sensibilidad al peso de la herencia (solo 2026-27)

Se cambia únicamente el arranque de 2026-27. El historial 2006-2025 no se reentrena. Esto es sensibilidad, no validación: el peso se elige en la Fase 2 con backtesting.

| Equipo | Playoffs (peso 0.0) | Playoffs (peso 0.25) | Playoffs (peso 0.5) | Playoffs (peso 0.75) | Campeón (peso 0.0) | Campeón (peso 0.25) | Campeón (peso 0.5) | Campeón (peso 0.75) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Algodoneros de Guasave | 100.0% | 100.0% | 100.0% | 100.0% | 15.4% | 13.5% | 11.6% | 9.9% |
| Cañeros de Los Mochis | 100.0% | 100.0% | 100.0% | 100.0% | 16.8% | 17.2% | 17.6% | 17.9% |
| Charros de Jalisco | 93.4% | 94.2% | 95.2% | 96.2% | 8.4% | 8.8% | 9.0% | 9.3% |
| Jaguares de Nayarit | 46.2% | 49.1% | 52.4% | 56.3% | 3.0% | 3.4% | 3.9% | 4.2% |
| Mayos de Navojoa | 20.6% | 20.1% | 18.2% | 15.2% | 0.8% | 0.7% | 0.5% | 0.3% |
| Naranjeros de Hermosillo | 100.0% | 100.0% | 100.0% | 100.0% | 14.0% | 15.1% | 16.3% | 17.6% |
| Tomateros de Culiacán | 99.8% | 99.9% | 99.9% | 99.9% | 12.6% | 13.8% | 15.0% | 16.1% |
| Venados de Mazatlán | 45.8% | 41.8% | 38.4% | 35.8% | 2.8% | 2.0% | 1.4% | 0.9% |
| Yaquis de Obregón | 94.1% | 95.0% | 95.8% | 96.6% | 7.9% | 8.1% | 8.3% | 8.5% |
| Águilas de Mexicali | 100.0% | 100.0% | 100.0% | 100.0% | 18.3% | 17.4% | 16.5% | 15.2% |

## 3. Caso Charros

- Elo cierre 2025-26: **1518.3**. Con peso 0.5 la herencia suma **+9.2** puntos Elo.
- Elo actual 2026-27: **1505.8**. Es decir, la temporada en curso restó **-3.4** puntos desde el arranque.
- Con peso 0 (sin herencia) P(campeón) pasaría de 9.0% a 8.4%. Con peso 0.75 sería 9.3%.

Lectura: la herencia de la temporada pasada suma unos 9 puntos Elo a Charros; no le resta. Sin ella, su probabilidad de campeón baja de 9.0% a 8.4%. Su Elo actual está por debajo de su arranque porque 2026-27 va 24-25. El Elo solo usa victorias y derrotas: la diferencia de carreras (-43) no entra en el rating. La hipótesis de que la temporada pasada lo castiga no se sostiene con estos números.

## 4. Caso Mayos y el "17.8"

- Probabilidad de clasificar a playoffs: **18.2%** (100,000 simulaciones, peso 0.5). Probabilidad de campeón: **0.5%**.
- El 17.8 que se leyó como Mayos coincide con su **probabilidad de clasificar** en la referencia de Python del 9 de diciembre (20,000 simulaciones). No son sus puntos ni su probabilidad de campeonato.
- En la tabla provisional, Mayos aparece en la posición 8 con 8.5 puntos totales. Jaguares y Venados tienen 8.0, así que la zona se decide por décimas. Esos puntos de 2.ª vuelta usan el orden actual, no el final.
- Por qué la probabilidad es baja: Mayos tiene el Elo más bajo de la liga y le quedan 19 juegos. La tabla es una foto del corte; la probabilidad considera cómo puede terminar la temporada.

