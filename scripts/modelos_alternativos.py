"""Modelos alternativos al Elo para la app: regresión logística y gradient boosting.

Usan la configuración elegida en la optimización del benchmark (bloque de validación 2009-10 a 2016-17):
- Variables (conjunto compacto): p_elo, d_rd10, d_rd20, d_win20, d_rest.
- Regresión logística: escalado + L2 con C = 0.01.
- Gradient boosting: profundidad 2, 50 iteraciones, hoja mínima 50, tasa 0.03.

En la temporada en curso:
- La forma reciente (carreras y victorias de los últimos 10 y 20 juegos) se congela al día de corte.
- Los días de descanso de los juegos pendientes se calculan con el calendario, porque no dependen de resultados.
"""
import warnings
from collections import deque

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

K_ELO = 4.0
CARRY_ELO = 0.50
VARIABLES = ["p_elo", "d_rd10", "d_rd20", "d_win20", "d_rest"]
DESCANSO_MAX = 14.0


def _forma(hist, n):
    """Porcentaje de victorias y diferencia de carreras por juego en los últimos n juegos."""
    if not hist:
        return np.nan, np.nan
    sub = list(hist)[-n:]
    return float(np.mean([x[0] for x in sub])), float(np.mean([x[1] - x[2] for x in sub]))


def construir_entrenamiento(juegos):
    """Variables previas a cada juego histórico, calculadas solo con juegos anteriores."""
    df = juegos.sort_values(["temporada", "fecha", "fecha_hora_utc", "game_pk"]).reset_index(drop=True)
    df["fecha_dt"] = pd.to_datetime(df["fecha"])
    ratings, ultima_temp, hist, ultima_fecha = {}, {}, {}, {}
    h_w, h_n = 0.0, 0.0
    filas = []
    for s_idx, temp in enumerate(dict.fromkeys(df["temporada"])):
        g = df[df["temporada"] == temp]
        equipos = set(g["local"]) | set(g["visitante"])
        for eq in equipos:
            if eq not in ratings:
                ratings[eq] = 1500.0
                hist[eq] = deque(maxlen=20)
            else:
                ratings[eq] = 1500.0 + (CARRY_ELO ** (s_idx - ultima_temp[eq])) * (ratings[eq] - 1500.0)
        for r in g.itertuples(index=False):
            loc, vis = r.local, r.visitante
            rh, ra = ratings[loc], ratings[vis]
            p_base = (h_w + 1.0) / (h_n + 2.0)
            H = 400.0 * np.log10(p_base / (1.0 - p_base))
            p_elo = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))
            w20h, rd20h = _forma(hist[loc], 20)
            w20a, rd20a = _forma(hist[vis], 20)
            _, rd10h = _forma(hist[loc], 10)
            _, rd10a = _forma(hist[vis], 10)
            dh = min(float((r.fecha_dt - ultima_fecha[loc]).days), DESCANSO_MAX) if loc in ultima_fecha else np.nan
            da = min(float((r.fecha_dt - ultima_fecha[vis]).days), DESCANSO_MAX) if vis in ultima_fecha else np.nan
            y = float(r.resultado_local)
            if y != 0.5:
                filas.append({"y": int(y), "p_elo": p_elo, "d_rd10": rd10h - rd10a, "d_rd20": rd20h - rd20a,
                              "d_win20": w20h - w20a, "d_rest": dh - da})
                h_w += y
                h_n += 1.0
            delta = K_ELO * (y - p_elo)
            ratings[loc], ratings[vis] = rh + delta, ra - delta
            if pd.notna(r.carreras_local) and pd.notna(r.carreras_visitante):
                cl, cv = float(r.carreras_local), float(r.carreras_visitante)
                hist[loc].append((y, cl, cv))
                hist[vis].append((1.0 - y, cv, cl))
            ultima_fecha[loc] = ultima_fecha[vis] = r.fecha_dt
        for eq in equipos:
            ultima_temp[eq] = s_idx
    return pd.DataFrame(filas)


def entrenar(juegos):
    """Ajusta los dos modelos con toda la historia (para pronosticar, no para evaluar)."""
    d = construir_entrenamiento(juegos)
    X, y = d[VARIABLES], d["y"]
    logit = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.01, max_iter=2000)),
    ]).fit(X, y)
    gb = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=50, min_samples_leaf=50,
                                        l2_regularization=1.0, random_state=42).fit(X, y)
    return {"logit": logit, "gb": gb}


def forma_al_corte(juegos, jugados):
    """Forma de cada equipo al día de corte: (dif. carreras en 10, en 20, % de victorias en 20).

    juegos: histórico. jugados: lista de dicts {local, visitante, cl, cv, y} de la temporada en curso, en orden.
    """
    hist = {}
    df = juegos.sort_values(["temporada", "fecha", "fecha_hora_utc", "game_pk"])
    filas = [(r.local, r.visitante, r.carreras_local, r.carreras_visitante, float(r.resultado_local))
             for r in df.itertuples(index=False)]
    filas += [(j["local"], j["visitante"], j["cl"], j["cv"], j["y"]) for j in jugados]
    for loc, vis, cl, cv, y in filas:
        hist.setdefault(loc, deque(maxlen=20))
        hist.setdefault(vis, deque(maxlen=20))
        if pd.notna(cl) and pd.notna(cv):
            hist[loc].append((y, float(cl), float(cv)))
            hist[vis].append((1.0 - y, float(cv), float(cl)))
    out = {}
    for eq, h in hist.items():
        w20, rd20 = _forma(h, 20)
        _, rd10 = _forma(h, 10)
        out[eq] = (rd10, rd20, w20)
    return out


def descanso_pendientes(jugados, pendientes):
    """Días de descanso (tope 14) de local y visitante en cada juego pendiente, según el calendario.

    pendientes: lista de (local, visitante, fecha) en orden cronológico.
    """
    ultima = {}
    for j in jugados:
        f = pd.Timestamp(j["fecha"])
        ultima[j["local"]] = ultima[j["visitante"]] = f
    dh, da = [], []
    for loc, vis, fecha in pendientes:
        f = pd.Timestamp(fecha)
        dh.append(min(float((f - ultima[loc]).days), DESCANSO_MAX) if loc in ultima else np.nan)
        da.append(min(float((f - ultima[vis]).days), DESCANSO_MAX) if vis in ultima else np.nan)
        ultima[loc] = ultima[vis] = f
    return np.array(dh), np.array(da)


def probabilidades(modelo, p_elo, forma, pendientes, dh, da):
    """P(gana local) para cada juego pendiente con el modelo dado ('logit' o 'gb')."""
    filas = []
    for i, (loc, vis, _f) in enumerate(pendientes):
        fl = forma.get(loc, (np.nan, np.nan, np.nan))
        fv = forma.get(vis, (np.nan, np.nan, np.nan))
        filas.append({"p_elo": p_elo[i], "d_rd10": fl[0] - fv[0], "d_rd20": fl[1] - fv[1],
                      "d_win20": fl[2] - fv[2], "d_rest": dh[i] - da[i]})
    X = pd.DataFrame(filas, columns=VARIABLES)
    return modelo.predict_proba(X)[:, 1]
