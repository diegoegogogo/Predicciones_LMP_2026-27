"""Reglas oficiales de desempate de la LMP, vectorizadas para el Monte Carlo.

Desempate en vueltas y en el Standing General, en orden consecutivo y sin regresar a criterios previos:
  1.º Mayor porcentaje de ganados y perdidos en los juegos entre los equipos empatados.
  2.º Dominio entre los clubes empatados: con 2 equipos, quien ganó más juegos al rival; con 3 o más,
      solo procede si un club domina a todos los demás (nunca si el dominio es alterno).
  3.º Mayor Run-Average general: (total de carreras anotadas × 100) / total de carreras recibidas.
  4.º Sorteo (aleatorio en la simulación).

Lo usan scripts/predecir_2026_27.py, scripts/generar_app_lmp.py y la app de Streamlit. La app HTML
(app/plantilla.html) tiene la misma lógica escrita en JavaScript.
"""
import warnings
from collections import Counter

import numpy as np


def run_average(rs, ra):
    """(carreras anotadas × 100) / carreras recibidas, por equipo."""
    rs, ra = np.asarray(rs, float), np.asarray(ra, float)
    return rs * 100.0 / np.maximum(ra, 1.0)


def h2h_jugados(juegos, t2i, juegos_2v):
    """Enfrentamientos directos de los juegos ya disputados.

    juegos: lista cronológica de (local, visitante, y) con y = 1 si ganó el local, 0 si ganó el visitante.
    juegos_2v: {equipo: juegos jugados en la 2.ª vuelta} según la tabla oficial de la vuelta.
    Devuelve (H_temporada, H_2v) con H[i, j] = victorias de i sobre j.

    La API no marca la vuelta de cada juego: la 2.ª vuelta son los últimos juegos disputados, y se
    comprueba que el conteo por equipo coincida con la tabla oficial. Si no coincide, se avisa y la
    vuelta usa los enfrentamientos de toda la temporada.
    """
    n = len(t2i)
    h_temp = np.zeros((n, n), dtype=np.int16)
    h_2v = np.zeros((n, n), dtype=np.int16)
    n_2v = sum(juegos_2v.values()) // 2
    inicio_2v = len(juegos) - n_2v
    cuenta = Counter()
    for k, (local, visita, y) in enumerate(juegos):
        en_2v = k >= inicio_2v
        if en_2v:
            cuenta[local] += 1
            cuenta[visita] += 1
        if y not in (0, 1):
            continue
        i, j = t2i[local], t2i[visita]
        g, p = (i, j) if y == 1 else (j, i)
        h_temp[g, p] += 1
        if en_2v:
            h_2v[g, p] += 1
    if dict(cuenta) != {e: c for e, c in juegos_2v.items() if c}:
        warnings.warn("No se pudo identificar la 2.ª vuelta en el calendario; "
                      "su desempate usa los enfrentamientos de toda la temporada.")
        return h_temp, h_temp.copy()
    return h_temp, h_2v


def _ordenar_bloque(prim, h2h, ra, rnd):
    s, n = prim.shape
    eye = np.eye(n, dtype=bool)
    h = h2h.astype(np.int32)
    ht = h.transpose(0, 2, 1)
    empatado = prim[:, :, None] == prim[:, None, :]
    otros = empatado & ~eye

    # 1.º porcentaje G/P en los juegos entre los empatados
    gan = (h * otros).sum(2)
    pj = ((h + ht) * otros).sum(2)
    c1 = np.where(pj > 0, gan / np.maximum(pj, 1), 0.0)
    # si algún empatado no tiene juegos contra el resto, el criterio no se puede aplicar a ese grupo
    sin_juegos = (pj == 0) & otros.any(2)
    c1[(empatado & sin_juegos[:, None, :]).any(2)] = 0.0

    # 2.º dominio: entre los que siguen empatados, un club que le ganó más juegos a cada uno de los demás
    vivo = empatado & (c1[:, :, None] == c1[:, None, :])
    gana = h > ht
    c2 = np.zeros((s, n))
    for paso in range(n):
        domina = (vivo.sum(2) > 1) & np.all(~vivo | eye | gana, axis=2)
        if not domina.any():
            break
        c2[domina] = n - paso
        vivo &= ~domina[:, :, None]
        vivo &= ~domina[:, None, :]

    # 3.º Run-Average y 4.º sorteo; np.lexsort usa la última clave como la principal
    return np.lexsort((-rnd, -ra, -c2, -c1, -prim), axis=-1)


def ordenar(primario, h2h, run_avg, sorteo=None, bloque=20000):
    """Orden de 1.º a último aplicando las reglas oficiales de desempate.

    primario: (S, N) o (N,), valor por ordenar (mayor es mejor): porcentaje o puntos.
    h2h: (S, N, N) o (N, N), victorias de i sobre j en los juegos que cuentan para ese ordenamiento.
    run_avg: (N,), Run-Average general.
    sorteo: (S, N) de números aleatorios para el 4.º criterio; None deja el orden fijo (para la tabla).
    """
    prim = np.atleast_2d(np.asarray(primario, float))
    s, n = prim.shape
    h = np.asarray(h2h)
    if h.ndim == 2:
        h = np.broadcast_to(h, (s, n, n))
    ra = np.broadcast_to(np.asarray(run_avg, float), (s, n))
    rnd = np.zeros((s, n)) if sorteo is None else np.asarray(sorteo, float)
    out = np.empty((s, n), dtype=int)
    for a in range(0, s, bloque):
        b = min(s, a + bloque)
        out[a:b] = _ordenar_bloque(prim[a:b], h[a:b], ra[a:b], rnd[a:b])
    return out
