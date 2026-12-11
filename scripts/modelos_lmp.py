"""Funciones compartidas del proyecto LMP: Elo juego por juego con afinación interna
y simulación de playoffs.

La afinación de K, carry y H se hace DENTRO de cada pliegue Leave-One-Season-Out:
la temporada de prueba nunca participa en elegir parámetros, ni en ajustar la
relación ΔElo -> probabilidad.

Solo se usan juegos de temporada regular (data/juegos_lmp.csv).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
MALLA_K = [1, 2, 3, 4, 6, 8, 10, 15]
MALLA_CARRY = [0.2, 0.35, 0.5, 0.65, 0.8, 0.9]


def cargar():
    juegos = pd.read_csv(ROOT / "data" / "juegos_lmp.csv")
    standings = pd.read_csv(ROOT / "data" / "standings_lmp.csv")
    todas = sorted(juegos.temporada.unique())
    return juegos, standings, todas


def h_empirica(juegos_dec):
    """Ventaja de localía en puntos Elo, a partir de la tasa de victorias de local."""
    p = juegos_dec.resultado_local.mean()
    return 400.0 * np.log10(p / (1.0 - p))


def elo_cadena(juegos, todas, K, H, carry, hasta=None, omitir=None):
    """Corre Elo juego por juego en orden cronológico.

    - `todas`: lista completa de temporadas (define el índice para el carry).
    - `hasta`: procesa solo temporadas <= hasta.
    - `omitir`: temporada que no se procesa (para no usar sus resultados).
    - El carry se aplica con la brecha real: si un equipo no jugó una temporada,
      su rating regresa más hacia 1500.

    Devuelve (DataFrame de juegos con d_elo, eh y sh; dict {(temporada, equipo): rating al cierre}).
    """
    idx_de = {t: i for i, t in enumerate(todas)}
    grupos = {t: g for t, g in juegos.groupby("temporada")}
    limite = idx_de[hasta] if hasta is not None else len(todas) - 1
    ratings, ultima = {}, {}
    filas, elo_fin = [], {}
    for temp in todas:
        if idx_de[temp] > limite or temp == omitir:
            continue
        g = grupos[temp]
        equipos = sorted(set(g.local) | set(g.visitante))
        for eq in equipos:
            if eq not in ratings:
                ratings[eq] = 1500.0
            else:
                gap = idx_de[temp] - ultima[eq]
                ratings[eq] = 1500.0 + carry ** gap * (ratings[eq] - 1500.0)
        for row in g.itertuples(index=False):
            rh, ra = ratings[row.local], ratings[row.visitante]
            eh = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))
            sh = float(row.resultado_local)
            filas.append((temp, rh - ra, eh, sh))
            delta = K * (sh - eh)
            ratings[row.local] = rh + delta
            ratings[row.visitante] = ra - delta
        for eq in equipos:
            ultima[eq] = idx_de[temp]
            elo_fin[(temp, eq)] = ratings[eq]
    return pd.DataFrame(filas, columns=["temporada", "d_elo", "eh", "sh"]), elo_fin


def logloss_juego(f):
    p = np.clip(f.eh.values, 1e-6, 1 - 1e-6)
    s = f.sh.values
    return float(-np.mean(s * np.log(p) + (1 - s) * np.log(1 - p)))


def elegir_elo(juegos, todas, temp_prueba=None):
    """Elige (K, carry) por log-loss a nivel juego, usando solo temporadas distintas de temp_prueba.
    H se estima con esas mismas temporadas. Con temp_prueba=None usa todas (para el pronóstico)."""
    entrena = [t for t in todas if t != temp_prueba]
    dec = juegos[juegos.temporada.isin(entrena) & (juegos.resultado_local != 0.5)]
    H = h_empirica(dec)
    mejor = None
    for K in MALLA_K:
        for c in MALLA_CARRY:
            f, _ = elo_cadena(juegos, todas, K, H, c, omitir=temp_prueba)
            f = f[f.sh != 0.5]
            ll = logloss_juego(f)
            if mejor is None or ll < mejor["ll_juego"]:
                mejor = {"K": K, "carry": c, "H": H, "ll_juego": ll}
    return mejor


def ajustar_pliegue(juegos, todas, temp_prueba):
    """Para una temporada de prueba: afina K/carry/H sin ella, ajusta ΔElo -> P(gana local)
    sin ella, y devuelve los ratings al cierre de la temporada de prueba."""
    sel = elegir_elo(juegos, todas, temp_prueba)
    K, c, H = sel["K"], sel["carry"], sel["H"]

    f_tr, _ = elo_cadena(juegos, todas, K, H, c, omitir=temp_prueba)
    f_tr = f_tr[f_tr.sh != 0.5]
    lr = LogisticRegression(C=1000.0).fit(f_tr[["d_elo"]], f_tr.sh)
    coef, inter = float(lr.coef_[0, 0]), float(lr.intercept_[0])

    _, elo_fin = elo_cadena(juegos, todas, K, H, c, hasta=temp_prueba)
    return {**sel, "coef": coef, "intercept": inter}, elo_fin


def _sim_serie(p_hi_casa, p_hi_visita, rng, n_sim, home_pattern):
    p_games = np.where(home_pattern, p_hi_casa, p_hi_visita)
    u = rng.random((n_sim, 7))
    hi_win = u < p_games
    cw_hi = np.cumsum(hi_win, axis=1)
    cw_lo = np.cumsum(~hi_win, axis=1)
    done = (cw_hi == 4) | (cw_lo == 4)
    idx_end = np.argmax(done, axis=1)
    rows = np.arange(n_sim)
    w_hi = cw_hi[rows, idx_end]
    w_lo = cw_lo[rows, idx_end]
    return (w_hi == 4), w_hi, w_lo


def simular_playoffs(n_eq, elo, pct, dif, coef, intercept, n_sim=10000, seed=42):
    """Simula los playoffs LMP. Los índices 0..n_eq-1 son los equipos en orden de siembra
    (por puntos totales). 8 equipos: 6 califican + comodín (formato hasta 2018-19).
    10 equipos: 8 califican, cuartos 1v8, 4v5, 2v7, 3v6. Series 2-3-2 (7 juegos).

    Devuelve la probabilidad de campeonato por equipo, en el mismo orden de entrada.
    """
    rng = np.random.default_rng(seed)
    home = np.array([1, 1, 0, 0, 0, 1, 1], dtype=bool)
    elo_arr = np.asarray(elo, dtype=float)

    def p_pair(i_hi, i_lo):
        d_hh = elo_arr[i_hi] - elo_arr[i_lo]
        d_ha = elo_arr[i_lo] - elo_arr[i_hi]
        p_hh = 1.0 / (1.0 + np.exp(-(intercept + coef * d_hh)))
        p_ha = 1.0 - 1.0 / (1.0 + np.exp(-(intercept + coef * d_ha)))
        return p_hh, p_ha

    orden_gen = sorted(range(n_eq), key=lambda i: (-pct[i], -dif[i]))
    gen_rank = np.empty(n_eq, dtype=int)
    gen_rank[orden_gen] = np.arange(n_eq)

    if n_eq == 8:
        pairs_r1 = [(0, 5), (1, 4), (2, 3)]
        winners = np.empty((n_sim, 3), dtype=int)
        losers = np.empty((n_sim, 3), dtype=int)
        loser_wins = np.empty((n_sim, 3), dtype=int)
        for j, (hi, lo) in enumerate(pairs_r1):
            p_hh, p_ha = p_pair(hi, lo)
            hi_won, w_hi, w_lo = _sim_serie(p_hh, p_ha, rng, n_sim, home)
            winners[:, j] = np.where(hi_won, hi, lo)
            losers[:, j] = np.where(hi_won, lo, hi)
            loser_wins[:, j] = np.where(hi_won, w_lo, w_hi)
        score_comodin = loser_wins * 100 - gen_rank[losers]
        best_l_idx = np.argmax(score_comodin, axis=1)
        comodin = losers[np.arange(n_sim), best_l_idx]
        sf_teams = np.column_stack([winners, comodin])
        sf_ranks = gen_rank[sf_teams]
        seeded = np.take_along_axis(sf_teams, np.argsort(sf_ranks, axis=1), axis=1)
        w_comodin_series = winners[np.arange(n_sim), best_l_idx]
        repeat_1v4 = ((seeded[:, 0] == w_comodin_series) & (seeded[:, 3] == comodin)) | (
            (seeded[:, 3] == w_comodin_series) & (seeded[:, 0] == comodin)
        )
        seeded[repeat_1v4, 2], seeded[repeat_1v4, 3] = seeded[repeat_1v4, 3], seeded[repeat_1v4, 2]
        n_qual = 6
    else:
        pairs_r1 = [(0, 7), (3, 4), (1, 6), (2, 5)]
        qf_w = np.empty((n_sim, 4), dtype=int)
        for j, (hi, lo) in enumerate(pairs_r1):
            p_hh, p_ha = p_pair(hi, lo)
            hi_won, _, _ = _sim_serie(p_hh, p_ha, rng, n_sim, home)
            qf_w[:, j] = np.where(hi_won, hi, lo)
        sf_ranks = gen_rank[qf_w]
        seeded = np.take_along_axis(qf_w, np.argsort(sf_ranks, axis=1), axis=1)
        n_qual = 8

    sf_w1 = np.empty(n_sim, dtype=int)
    sf_w2 = np.empty(n_sim, dtype=int)
    for a_idx, b_idx, out_arr in [(0, 3, sf_w1), (1, 2, sf_w2)]:
        pairs = np.column_stack([seeded[:, a_idx], seeded[:, b_idx]])
        uniq, inv = np.unique(pairs, axis=0, return_inverse=True)
        for k, (hi, lo) in enumerate(uniq):
            mask = inv == k
            p_hh, p_ha = p_pair(hi, lo)
            hi_won, _, _ = _sim_serie(p_hh, p_ha, rng, mask.sum(), home)
            out_arr[mask] = np.where(hi_won, hi, lo)

    r1, r2 = gen_rank[sf_w1], gen_rank[sf_w2]
    f_hi = np.where(r1 < r2, sf_w1, sf_w2)
    f_lo = np.where(r1 < r2, sf_w2, sf_w1)
    uniq, inv = np.unique(np.column_stack([f_hi, f_lo]), axis=0, return_inverse=True)
    champs = np.empty(n_sim, dtype=int)
    for k, (hi, lo) in enumerate(uniq):
        mask = inv == k
        p_hh, p_ha = p_pair(hi, lo)
        hi_won, _, _ = _sim_serie(p_hh, p_ha, rng, mask.sum(), home)
        champs[mask] = np.where(hi_won, hi, lo)

    conteo = np.bincount(champs, minlength=n_eq).astype(float)
    probs = np.zeros(n_eq)
    probs[:n_qual] = (conteo[:n_qual] + 0.5) / (n_sim + 0.5 * n_qual)
    return probs


def preparar_standings(standings):
    st = standings.copy()
    st["puntos_total"] = st.puntos_1ra_vuelta + st.puntos_2da_vuelta
    return st.sort_values(
        ["temporada", "puntos_total", "pct", "diferencia_carreras"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)


def loso_elo(juegos, standings, todas, n_sim=10000):
    """Corre el pipeline Elo + Monte Carlo en cada pliegue LOSO.

    Devuelve un DataFrame con una fila por equipo-temporada y los parámetros elegidos por pliegue.
    """
    st = preparar_standings(standings)
    filas = []
    for temp in todas:
        sub = st[st.temporada == temp].reset_index(drop=True)
        par, elo_fin = ajustar_pliegue(juegos, todas, temp)
        elo = np.array([elo_fin[(temp, eq)] for eq in sub.equipo])
        probs = simular_playoffs(
            len(sub), elo, sub.pct.values, sub.diferencia_carreras.values,
            par["coef"], par["intercept"], n_sim=n_sim, seed=42,
        )
        for i, r in sub.iterrows():
            filas.append({
                "temporada": temp, "equipo": r.equipo, "seed_pts": i + 1,
                "elo_fin": elo[i], "p_campeon_elo": probs[i],
                "K": par["K"], "carry": par["carry"], "H": par["H"],
                "fue_campeon": int(r.fue_campeon),
            })
    return pd.DataFrame(filas)
