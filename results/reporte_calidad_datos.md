# Reporte de calidad de datos

Generado por `src/validate_data.py` sobre `data/juegos_lmp.csv` (5,835 juegos) y `data/standings_lmp.csv` (174 filas).

**Resultado:** 16 pruebas pasan, 0 fallan.

| Grupo | Prueba | Estado | Detalle |
| --- | --- | --- | --- |
| Juegos | game_pk único | PASA | duplicados: 0 |
| Juegos | sin duplicados fecha + local + visitante + juego_num + marcador | PASA | filas sospechosas: 0 |
| Juegos | todos los equipos están en el catálogo | PASA | fuera de catálogo: [] |
| Juegos | ningún equipo juega contra sí mismo | PASA |  |
| Juegos | temporada única por juego (formato AAAA-AA) | PASA |  |
| Juegos | fechas dentro del rango de su temporada | PASA | fuera de rango: 0 |
| Juegos | marcadores nulos solo en forfeits documentados | PASA | juegos con marcador nulo: 1, todos de estado Forfeit (no entran al ajuste por carreras) |
| Juegos | marcadores no negativos | PASA |  |
| Juegos | resultado_local coincide con el marcador (excluye forfeits y empates) | PASA | incoherentes: 0 |
| Standings | cada fila equipo-temporada tiene juegos en el dataset | PASA | filas sin juegos: 0 |
| Standings | ganados/perdidos = suma de juegos (empates excluidos) | PASA | filas que no coinciden: 0 |
| Standings | carreras a favor/en contra = suma de juegos | PASA | filas que no coinciden: 0 (ver incidencias conocidas en data/NOTAS_DATOS.md) |
| Standings | cada temporada balancea ganados = perdidos | PASA | temporadas que no balancean: [] |
| Standings | cada temporada balancea carreras a favor = en contra | PASA | temporadas que no balancean: [] |
| Standings | un solo campeón por temporada | PASA |  |
| Standings | equipos por temporada = 8 (hasta 2018-19) o 10 (desde 2019-20) | PASA | conteos: {8: 13, 10: 7} |

## Excepciones documentadas

- **empates:** 13 juegos con empate (resultado_local = 0.5); el Elo los excluye del ajuste logístico.
- **dobles jornadas:** 5 pares de dobles jornadas con mismo marcador (juego_num 1 y 2, game_pk distinto), no son duplicados: 2007-12-09 Águilas de Mexicali vs Venados de Mazatlán 7-1; 2011-11-26 Cañeros de Los Mochis vs Venados de Mazatlán 2-1; 2019-11-17 Charros de Jalisco vs Venados de Mazatlán 4-3; 2020-10-21 Venados de Mazatlán vs Mayos de Navojoa 4-3; 2025-12-23 Jaguares de Nayarit vs Charros de Jalisco 4-2
- **forfeit:** 2020-21, Águilas de Mexicali vs Yaquis de Obregón (22-nov-2020): forfeit sin marcador, registrado como victoria local en el Elo y en los standings.
