# Notas de `standings_lmp.csv`

**Fuentes:**
- Wikipedia en español (`Liga Mexicana del Pacífico AAAA-AA`), descargada el 2026-12-04 (`data/raw_wikipedia/`), para puntos por vuelta y campeón.
- API oficial de MLB Stats (`statsapi.mlb.com`, `leagueId=132`, `sportId=17`), descargada el 2026-12-04 (`data/raw_mlb_api/`), para carreras a favor/en contra/diferencia y verificación de récords.

Para regenerar el CSV desde cero:

```
python scripts/extraer_standings_wikipedia.py
python scripts/enriquecer_carreras_mlb_api.py
```

## Cobertura

| | |
| --- | --- |
| Temporadas | 20 (2006-07 a 2025-26) |
| Filas | 174 (8 equipos hasta 2018-19, 10 desde 2019-20) |
| Campeones | 20 (uno por temporada) |
| Con ganados/perdidos/pct | 174 (completa, incluida 2009-10) |
| Carreras a favor / en contra / diferencia | 174 (completa, las 20 temporadas) |

## Cambios de equipos

| Temporadas | Equipos |
| --- | --- |
| 2006-07 a 2013-14 | Mexicali, Guasave, Los Mochis, Navojoa, Hermosillo, Culiacán, Mazatlán, Obregón |
| 2014-15 a 2018-19 | Entra Charros de Jalisco y sale Guasave |
| 2019-20 a 2024-25 | 10 equipos: regresa Guasave y entra Sultanes de Monterrey |
| 2025-26 | Entra Jaguares de Nayarit (por Sultanes) y Tucson Baseball Team (por Mayos) |

Los nombres se unificaron: "Yaquis de Ciudad Obregón" se registra como "Yaquis de Obregón".

## Cómo se calculó cada columna

- `ganados` y `perdidos`: suma de la primera y la segunda vuelta. Los empates (JE) no se cuentan.
- `pct`: ganados / (ganados + perdidos), con 3 decimales. Se calcula aquí y no se copia de Wikipedia, porque ahí tiene varios errores de captura.
- `puntos_1ra_vuelta` y `puntos_2da_vuelta`: la columna PTS de la tabla de cada vuelta.
- `fue_campeon`: el campo "Campeón" del cuadro de información de la página.

## Correcciones e incidencias

| Temporada | Problema en Wikipedia | Qué se hizo |
| --- | --- | --- |
| 2007-08 | `standings` de MLB Stats API viene vacío para esta temporada. | Las carreras (`RS`/`RA`) se toman de `teams/stats` bateo y pitcheo (`2,183` = `2,183`, balance exacto). |
| 2009-10 | Wikipedia tiene la 2.ª vuelta y tabla general inconsistentes. | `ganados`, `perdidos`, `pct` y carreras se toman de MLB Stats API (`268 G - 268 P`, `2,572 RS - 2,572 RA`). |
| 2011-12 | La suma de vueltas en Wikipedia daba Mochis `27-41` y Mazatlán `31-37`, distinto a la tabla general. | MLB Stats API (`standings`, pitcheo y suma juego por juego) confirma **Mochis `31-37` y Mazatlán `27-41`**; se corrige en el CSV. |
| 2012-13 | En Mazatlán, `teams/stats` bateo marca `296` carreras y `standings` marca `297`. | Se usa `standings` (`297`), que coincide con la suma juego por juego y balancea la liga. |
| 2021-22 | La tabla "Puntos" le da 5.5 en la 2.ª vuelta a Guasave, pero la tabla de la vuelta (empatado 18-18 con Obregón) dice 5.0 y el total publicado (14.0) coincide con 5.0. | Se usa 5.0. |
| 2025-26 | La página de Wikipedia no tiene tabla general. | Puntos de las vueltas; récord y carreras verificados con MLB Stats API. |
| Varias | PCT mal capturado en Wikipedia (por ejemplo 2007-08 Obregón .552 en lugar de .582). | Se recalcula a 3 decimales. |

## Estado de verificación

- Todas las temporadas (20 de 20) balancean exactamente en `sum(ganados) == sum(perdidos)` y `sum(carreras_a_favor) == sum(carreras_en_contra)`.
- `data/juegos_lmp.csv` (`scripts/extraer_juegos_mlb_api.py`): **5,835 juegos** de temporada regular (`2006-07` a `2025-26`, 13 empates y 1 forfeit en `2020-21`), deduplicados por `game_pk`, con coincidencia exacta **174/174** en ganados y perdidos contra `standings_lmp.csv`.
## Escala de puntos (verificada)

Los puntos por vuelta se asignan según la posición y la escala cambia con el número de equipos:

- Con 8 equipos: 3, 3.5, 4, 4.5, 5, 6, 7, 8.
- Con 10 equipos: 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10.

Todas las temporadas cumplen su escala. **Antes de usar los puntos como variable, conviene normalizarlos por temporada** (por ejemplo, con el rango dentro de la temporada), porque 8 puntos no significa lo mismo en 2015 que en 2022.
