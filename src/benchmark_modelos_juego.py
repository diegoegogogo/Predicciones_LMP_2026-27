"""Benchmark juego a juego de modelos de predicción para la LMP.

Compara de forma estrictamente cronológica (walk-forward, sin data leakage):
- Elo (baseline dinámico con ventaja de localía expansiva)
- Regresión Logística (L2 con escalado)
- Gradient Boosting (HistGradientBoostingClassifier regularizado)

Uso (desde la raíz del proyecto):
    python src/benchmark_modelos_juego.py

Salidas:
- results/benchmark_juegos_metricas.csv: métricas globales por modelo (Log Loss, Brier, Accuracy).
- results/benchmark_juegos_predicciones.csv: probabilidades predichas por partido y modelo.
"""
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
JUEGOS_CSV = ROOT / "data" / "juegos_lmp.csv"
OUT_METRICAS = ROOT / "results" / "benchmark_juegos_metricas.csv"
OUT_METRICAS_TEMP = ROOT / "results" / "benchmark_juegos_por_temporada.csv"
OUT_PREDS = ROOT / "results" / "benchmark_juegos_predicciones.csv"

K_ELO = 4.0
CARRY_ELO = 0.50
MIN_TRAIN_SEASONS = 3


def _rolling_stats(hist: deque, n: int) -> tuple[float, float, float, float]:
    """Calcula win_pct, rs_avg, ra_avg, rd_avg sobre los últimos n juegos."""
    if not hist:
        return np.nan, np.nan, np.nan, np.nan
    sub = list(hist)[-n:]
    wins = np.mean([x[0] for x in sub])
    rs = np.mean([x[1] for x in sub])
    ra = np.mean([x[2] for x in sub])
    return float(wins), float(rs), float(ra), float(rs - ra)


def build_walkforward_features(juegos: pd.DataFrame) -> pd.DataFrame:
    """Construye features estrictamente pre-partido en orden cronológico."""
    df = juegos.sort_values(
        ["temporada", "fecha", "fecha_hora_utc", "game_pk"]
    ).reset_index(drop=True)
    df["fecha_dt"] = pd.to_datetime(df["fecha"])

    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    h_w, h_n = 0.0, 0.0

    # Historial reciente por equipo (últimos 20 juegos)
    team_hist: dict[str, deque] = {}
    last_date: dict[str, pd.Timestamp] = {}

    seasons = list(dict.fromkeys(df["temporada"]))
    rows = []

    for s_idx, temp in enumerate(seasons):
        g = df[df["temporada"] == temp]
        equipos = set(g["local"]) | set(g["visitante"])
        season_games: dict[str, int] = {eq: 0 for eq in equipos}

        for eq in equipos:
            if eq not in ratings:
                ratings[eq] = 1500.0
                team_hist[eq] = deque(maxlen=20)
            else:
                gap = s_idx - last_season[eq]
                ratings[eq] = 1500.0 + (CARRY_ELO ** gap) * (ratings[eq] - 1500.0)

        for r in g.itertuples(index=False):
            loc, vis = r.local, r.visitante
            rh, ra = ratings[loc], ratings[vis]
            p_loc_base = (h_w + 1.0) / (h_n + 2.0)
            H = 400.0 * np.log10(p_loc_base / (1.0 - p_loc_base))
            p_elo = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))

            w10_h, rs10_h, ra10_h, rd10_h = _rolling_stats(team_hist[loc], 10)
            w10_a, rs10_a, ra10_a, rd10_a = _rolling_stats(team_hist[vis], 10)
            w20_h, rs20_h, ra20_h, rd20_h = _rolling_stats(team_hist[loc], 20)
            w20_a, rs20_a, ra20_a, rd20_a = _rolling_stats(team_hist[vis], 20)

            rest_h = (
                float((r.fecha_dt - last_date[loc]).days)
                if loc in last_date
                else np.nan
            )
            rest_a = (
                float((r.fecha_dt - last_date[vis]).days)
                if vis in last_date
                else np.nan
            )

            y = float(r.resultado_local)
            if y != 0.5:
                rows.append(
                    {
                        "season_idx": s_idx,
                        "temporada": temp,
                        "fecha": r.fecha,
                        "game_pk": r.game_pk,
                        "local": loc,
                        "visitante": vis,
                        "y": int(y),
                        "p_elo": p_elo,
                        "elo_local_pre": rh,
                        "elo_visitante_pre": ra,
                        "diff_elo": rh - ra,
                        "win10_local": w10_h,
                        "win10_visitante": w10_a,
                        "rd10_local": rd10_h,
                        "rd10_visitante": rd10_a,
                        "rs10_local": rs10_h,
                        "ra10_local": ra10_h,
                        "rs10_visitante": rs10_a,
                        "ra10_visitante": ra10_a,
                        "win20_local": w20_h,
                        "win20_visitante": w20_a,
                        "rd20_local": rd20_h,
                        "rd20_visitante": rd20_a,
                        "rest_local": min(rest_h, 14.0) if pd.notna(rest_h) else np.nan,
                        "rest_visitante": min(rest_a, 14.0) if pd.notna(rest_a) else np.nan,
                        "games_local": season_games[loc],
                        "games_visitante": season_games[vis],
                    }
                )
                h_w += y
                h_n += 1.0

            # Actualizar estado DESPUÉS de registrar las features del juego
            delta = K_ELO * (y - p_elo)
            ratings[loc] = rh + delta
            ratings[vis] = ra - delta

            if pd.notna(r.carreras_local) and pd.notna(r.carreras_visitante):
                cl, cv = float(r.carreras_local), float(r.carreras_visitante)
                team_hist[loc].append((y, cl, cv))
                team_hist[vis].append((1.0 - y, cv, cl))

            last_date[loc] = r.fecha_dt
            last_date[vis] = r.fecha_dt
            season_games[loc] += 1
            season_games[vis] += 1

        for eq in equipos:
            last_season[eq] = s_idx

    return pd.DataFrame(rows)


def run_benchmark() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ejecuta validación walk-forward por temporada y calcula métricas."""
    juegos = pd.read_csv(JUEGOS_CSV)
    data = build_walkforward_features(juegos)

    feature_cols = [
        "diff_elo",
        "p_elo",
        "win10_local",
        "win10_visitante",
        "rd10_local",
        "rd10_visitante",
        "rs10_local",
        "ra10_local",
        "rs10_visitante",
        "ra10_visitante",
        "win20_local",
        "win20_visitante",
        "rd20_local",
        "rd20_visitante",
        "rest_local",
        "rest_visitante",
        "games_local",
        "games_visitante",
    ]

    eval_seasons = sorted(data.loc[data["season_idx"] >= MIN_TRAIN_SEASONS, "season_idx"].unique())
    preds_list = []

    for s_idx in eval_seasons:
        train = data[data["season_idx"] < s_idx]
        test = data[data["season_idx"] == s_idx].copy()

        X_train, y_train = train[feature_cols], train["y"]
        X_test = test[feature_cols]

        logreg = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
            ]
        )
        logreg.fit(X_train, y_train)
        test["p_logreg"] = logreg.predict_proba(X_test)[:, 1]

        gb = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=150,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=42,
        )
        gb.fit(X_train, y_train)
        test["p_gb"] = gb.predict_proba(X_test)[:, 1]

        preds_list.append(
            test[
                [
                    "temporada",
                    "fecha",
                    "game_pk",
                    "local",
                    "visitante",
                    "y",
                    "p_elo",
                    "p_logreg",
                    "p_gb",
                ]
            ]
        )

    preds = pd.concat(preds_list, ignore_index=True)
    preds["p_ensemble_elo_lr"] = 0.5 * (preds["p_elo"] + preds["p_logreg"])

    modelos = {
        "Elo": "p_elo",
        "Regresion Logistica": "p_logreg",
        "Gradient Boosting": "p_gb",
        "Ensemble (Elo + LogReg)": "p_ensemble_elo_lr",
    }
    metricas_rows = []
    for nombre, col in modelos.items():
        p = np.clip(preds[col].values, 1e-6, 1.0 - 1e-6)
        y = preds["y"].values
        metricas_rows.append(
            {
                "modelo": nombre,
                "juegos_evaluados": len(y),
                "log_loss": round(float(log_loss(y, p)), 5),
                "brier_score": round(float(brier_score_loss(y, p)), 5),
                "accuracy": round(float(accuracy_score(y, (p >= 0.5).astype(int))), 5),
            }
        )

    temp_rows = []
    for temp, g_temp in preds.groupby("temporada", sort=False):
        y_t = g_temp["y"].values
        for nombre, col in modelos.items():
            p_t = np.clip(g_temp[col].values, 1e-6, 1.0 - 1e-6)
            temp_rows.append(
                {
                    "temporada": temp,
                    "modelo": nombre,
                    "juegos": len(y_t),
                    "log_loss": round(float(log_loss(y_t, p_t)), 5),
                    "brier_score": round(float(brier_score_loss(y_t, p_t)), 5),
                    "accuracy": round(float(accuracy_score(y_t, (p_t >= 0.5).astype(int))), 5),
                }
            )

    metricas = pd.DataFrame(metricas_rows).sort_values("log_loss").reset_index(drop=True)
    metricas_temp = pd.DataFrame(temp_rows)
    OUT_METRICAS.parent.mkdir(parents=True, exist_ok=True)
    metricas.to_csv(OUT_METRICAS, index=False)
    metricas_temp.to_csv(OUT_METRICAS_TEMP, index=False)
    preds.to_csv(OUT_PREDS, index=False)
    return metricas, preds


if __name__ == "__main__":
    metricas, _ = run_benchmark()
    print(metricas.to_string(index=False))
