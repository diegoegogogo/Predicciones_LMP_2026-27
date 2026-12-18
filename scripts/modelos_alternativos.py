"""Modelos alternativos al Elo para la app: regresión logística y gradient boosting.

Usan la configuración elegida en la optimización del benchmark (bloque de validación 2009-10 a 2016-17):
- Variables (conjunto compacto): p_elo, d_rd10, d_rd20, d_win20, d_rest.
- Regresión logística: escalado + L2 con C = 0.01.
- Gradient boosting: profundidad 2, 50 iteraciones, hoja mínima 50, tasa 0.03.

En la temporada en curso:
- La forma reciente (carreras y victorias de los últimos 10 y 20 juegos) se congela al día de corte.
- Los días de descanso de los juegos pendientes se calculan con el calendario, porque no dependen de resultados.

El Elo base usado aquí para p_elo corresponde a la Variante D (K=8, carry=0.5, trunc5).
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

# Elo base para p_elo: Variante D (validada en Fase 2/3)
K_ELO = 8.0
CARRY_ELO = 0.50
MARGEN_TIPO = "trunc5"
VARIABLES = ["p_elo", "d_rd10", "d_rd20", "d_win20", "d_rest"]
DESCANSO_MAX = 14.0


def margen_factor(dif, tipo):
    d = np.abs(dif)
    if tipo == 'none':
        return 1.0
    elif tipo == 'trunc5':
        return np.minimum(d, 5.0) / 5.0
    elif tipo == 'log1p':
        return np.log1p(d) / np.log1p(5.0)
    elif tipo == 'k_mult':
        return 1.0 + 0.1 * d
    return 1.0


def _forma(hist, n):
    """Porcentaje de victorias y diferencia de carreras por juego en los últimos n juegos."""
    if not hist:
        return np.nan, np.nan
    sub = list(hist)[-n:]
    return float(np.mean([x[0] for x in sub])), float(np.mean([x[1] - x[2] for x in sub]))


def _h_empirica(resultados):
    p = resultados.mean()
    if p <= 0 or p >= 1:
        return 0.0
    return 400.0 * np.log10(p / (1.0 - p))


def _entrenar_calibracion(d_elo_hist, resultados_hist):
    if len(d_elo_hist) < 50:
        return 0.0025, 0.0
    x = np.asarray(d_elo_hist, dtype=float).reshape(-1, 1)
    y = np.asarray(resultados_hist, dtype=float)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1000.0, max_iter=1000, solver='lbfgs')
    lr.fit(x, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _predecir_prob(coef, intercept, d_elo):
    z = intercept + coef * d_elo
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def _build_historical_elo_for_pelo():
    """Construye ratings Elo históricos con Variante D para generar p_elo en el entrenamiento."""
    from pathlib import Path
    import urllib.request
    import json

    ROOT = Path(__file__).resolve().parent.parent
    JUEGOS_CSV = ROOT / "data" / "juegos_lmp.csv"

    juegos = pd.read_csv(JUEGOS_CSV)
    juegos = juegos[juegos["estado"] == "Final"].copy()
    juegos = juegos.dropna(subset=["carreras_local", "carreras_visitante"])
    juegos["fecha_dt"] = pd.to_datetime(juegos["fecha"])
    juegos = juegos.sort_values(["fecha_dt", "game_pk"]).reset_index(drop=True)

    ratings = {}
    ultima_temp_idx = {}
    temp_idx_map = {t: i for i, t in enumerate(sorted(juegos["temporada"].unique()))}

    d_elo_hist = []
    res_hist = []
    home_wins_hist = []
    home_total_hist = []

    for _, row in juegos.iterrows():
        temp = row["temporada"]
        local = row["local"]
        visita = row["visitante"]
        runs_l = row["carreras_local"]
        runs_v = row["carreras_visitante"]
        resultado = float(row["resultado_local"])

        for eq in [local, visita]:
            if eq not in ratings:
                ratings[eq] = 1500.0
                ultima_temp_idx[eq] = temp_idx_map[temp]

        for eq in [local, visita]:
            if temp_idx_map[temp] > ultima_temp_idx[eq]:
                gap = temp_idx_map[temp] - ultima_temp_idx[eq]
                ratings[eq] = 1500.0 + (CARRY_ELO ** gap) * (ratings[eq] - 1500.0)
                ultima_temp_idx[eq] = temp_idx_map[temp]

        if len(home_wins_hist) > 20:
            H = _h_empirica(np.array(home_wins_hist) / np.array(home_total_hist))
        else:
            H = 34.6

        d_elo = ratings[local] - ratings[visita]
        coef, intercept = _entrenar_calibracion(d_elo_hist, res_hist)

        if resultado != 0.5:
            d_elo_hist.append(d_elo)
            res_hist.append(resultado)

        home_wins_hist.append(1.0 if resultado == 1.0 else 0.0)
        home_total_hist.append(1.0)

        if resultado != 0.5:
            m = margen_factor(runs_l - runs_v, MARGEN_TIPO)
            eh = _predecir_prob(coef, intercept, d_elo)
            delta = K_ELO * m * (resultado - eh)
            ratings[local] += delta
            ratings[visita] -= delta

    coef_final, intercept_final = _entrenar_calibracion(d_elo_hist, res_hist)
    H_final = _h_empirica(np.array(home_wins_hist) / np.array(home_total_hist))
    return ratings, ultima_temp_idx, temp_idx_map, H_final, coef_final, intercept_final


# Cache global para p_elo
_ELO_CACHE = None


def _get_p_elo(local, visita, fecha_dt, ultima_fecha):
    """Calcula p_elo para un par de equipos en una fecha dada (para entrenamiento)."""
    global _ELO_CACHE
    if _ELO_CACHE is None:
        _ELO_CACHE = _build_historical_elo_for_pelo()
    ratings, ultima_temp_idx, temp_idx_map, H, coef, intercept = _ELO_CACHE

    # Carry-over
    for eq in [local, visita]:
        if eq not in ratings:
            ratings[eq] = 1500.0
            ultima_temp_idx[eq] = 0

    # Nota: en entrenamiento usamos ratings tal cual están al final de la historia
    # Para fechas intermedias se requeriría más lógica; aquí usamos ratings finales como aproximación
    rh, ra = ratings.get(local, 1500.0), ratings.get(visita, 1500.0)
    return _predecir_prob(coef, intercept, rh - ra)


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

            # p_elo usando Elo Variante D (walk-forward simplificado para entrenamiento)
            if len(hist[loc]) > 5 and len(hist[vis]) > 5:
                # Usar ratings actuales con H walk-forward aproximado
                p_base = (h_w + 1.0) / (h_n + 2.0)
                H = 400.0 * np.log10(p_base / (1.0 - p_base))
            else:
                H = 34.6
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
            m = margen_factor(r.carreras_local - r.carreras_visitante, MARGEN_TIPO) if pd.notna(r.carreras_local) and pd.notna(r.carreras_visitante) else 1.0
            eh = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))
            delta = K_ELO * m * (y - eh)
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
    """Forma de cada equipo al día de corte: (dif. carreras en 10, en 20, % de victorias en 20)."""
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
    """Días de descanso (tope 14) de local y visitante en cada juego pendiente, según el calendario."""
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