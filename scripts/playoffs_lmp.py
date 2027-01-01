"""Postemporada LMP: lectura de las series en curso y simulación de una serie a partir de su marcador.

- series_postemporada: victorias de cada equipo en cada serie de playoffs ya iniciada (calendario de la API).
- sim_serie: serie a ganar 4 de 7 con formato 2-3-2 (el mejor sembrado abre en casa), que puede arrancar
  de un marcador parcial. Con marcador 0-0 da exactamente lo mismo que predecir_2026_27.sim_series_vec.
"""
import numpy as np

HOME_PATTERN = np.array([1, 1, 0, 0, 0, 1, 1], dtype=bool)  # el mejor sembrado es local en los juegos 1, 2, 6 y 7
TIPOS_POST = ("D", "L", "W")  # Primer Play-off, Semifinal y Final en la API
TERMINADO = ("F", "O", "R")   # mismos códigos que la temporada regular


def series_postemporada(sch, norm_team):
    """{(equipo_a, equipo_b) en orden alfabético: [victorias_a, victorias_b]} de los juegos de playoffs terminados.

    sch: JSON del calendario de la API. Ignora los juegos sin ganador o con equipos aún por definir.
    """
    series = {}
    for dia in sch.get("dates", []):
        for g in dia.get("games", []):
            if g.get("gameType") not in TIPOS_POST or g["status"]["codedGameState"] not in TERMINADO:
                continue
            casa, visita = g["teams"]["home"], g["teams"]["away"]
            if not (casa.get("isWinner") or visita.get("isWinner")):
                continue
            ht, at = norm_team(casa["team"]["name"]), norm_team(visita["team"]["name"])
            par = tuple(sorted((ht, at)))
            ganador = ht if casa.get("isWinner") else at
            series.setdefault(par, [0, 0])[par.index(ganador)] += 1
    return series


def marcador(series, hi, lo):
    """(victorias de hi, victorias de lo) en su serie; (0, 0) si no ha empezado."""
    par = tuple(sorted((hi, lo)))
    v = series.get(par, (0, 0))
    return (v[0], v[1]) if par[0] == hi else (v[1], v[0])


def sim_serie(p_hi_casa, p_hi_visita, rng, n_sim, w_hi=0, w_lo=0):
    """True donde el mejor sembrado gana la serie, partiendo de un marcador w_hi-w_lo.

    Siempre consume 7 números al azar por simulación, para que el resto de la simulación no se mueva
    según el marcador de la serie.
    """
    u = rng.random((n_sim, 7))
    if w_hi >= 4:
        return np.ones(n_sim, dtype=bool)
    if w_lo >= 4:
        return np.zeros(n_sim, dtype=bool)
    jugados = w_hi + w_lo
    p = np.where(HOME_PATTERN[jugados:], p_hi_casa, p_hi_visita)
    gana = u[:, : 7 - jugados] < p
    cw_hi = w_hi + np.cumsum(gana, axis=1)
    cw_lo = w_lo + np.cumsum(~gana, axis=1)
    fin = np.argmax((cw_hi == 4) | (cw_lo == 4), axis=1)
    return cw_hi[np.arange(n_sim), fin] == 4
