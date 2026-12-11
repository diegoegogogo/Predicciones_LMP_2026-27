"""Optimización del benchmark juego a juego (src/benchmark_modelos_juego.py).

Protocolo sin fuga de información:
- Bloque de VALIDACIÓN (temporadas 2009-10 a 2016-17): se eligen hiperparámetros y conjuntos de variables.
  Cada temporada se predice con walk-forward (entrenamiento solo con temporadas anteriores).
- Bloque de PRUEBA (temporadas 2017-18 a 2025-26): se evalúa UNA sola vez, con la configuración elegida.
  Nunca se usa para elegir nada.

Uso (desde la raíz del proyecto):
    python src/optimizar_benchmark.py

Salidas:
- results/benchmark_optimizado_validacion.csv: todas las configuraciones probadas (bloque de validación).
- results/benchmark_optimizado_prueba.csv: métricas finales en el bloque de prueba, con IC 95 % contra Elo.
- results/benchmark_optimizado.md: resumen.
"""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# El parámetro C se mantiene por compatibilidad con la versión original del benchmark.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import benchmark_modelos_juego as bm  # noqa: E402

OUT_VAL = ROOT / "results" / "benchmark_optimizado_validacion.csv"
OUT_TEST = ROOT / "results" / "benchmark_optimizado_prueba.csv"
OUT_MD = ROOT / "results" / "benchmark_optimizado.md"

VAL_SEASONS = (3, 10)   # índices de temporada (inclusive): 2009-10 .. 2016-17
TEST_SEASONS = (11, 19)  # 2017-18 .. 2025-26

CONJUNTOS = {
    # Solo Elo: punto de referencia mínimo
    "elo": ["p_elo"],
    # Compacto: Elo más diferenciales de forma reciente (menos variables, menos sobreajuste)
    "compacto": ["p_elo", "d_rd10", "d_rd20", "d_win20", "d_rest"],
    # Completo: todas las features del benchmark original
    "completo": [
        "diff_elo", "p_elo", "win10_local", "win10_visitante", "rd10_local", "rd10_visitante",
        "rs10_local", "ra10_local", "rs10_visitante", "ra10_visitante", "win20_local",
        "win20_visitante", "rd20_local", "rd20_visitante", "rest_local", "rest_visitante",
        "games_local", "games_visitante",
    ],
}


def md_tabla(df):
    """Tabla en Markdown sin dependencias extra."""
    cab = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    filas = ["| " + " | ".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in f) + " |"
             for f in df.itertuples(index=False, name=None)]
    return "\n".join([cab, sep] + filas)


def agregar_diferenciales(data):
    data = data.copy()
    data["d_rd10"] = data["rd10_local"] - data["rd10_visitante"]
    data["d_rd20"] = data["rd20_local"] - data["rd20_visitante"]
    data["d_win20"] = data["win20_local"] - data["win20_visitante"]
    data["d_rest"] = data["rest_local"] - data["rest_visitante"]
    return data


def modelo_logit(C):
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=2000)),
    ])


def modelo_gb(depth, iters, leaf, lr=0.03):
    return HistGradientBoostingClassifier(
        max_depth=depth, learning_rate=lr, max_iter=iters, min_samples_leaf=leaf,
        l2_regularization=1.0, random_state=42,
    )


def predecir_walkforward(data, cols, factory, seasons):
    """Predicción walk-forward: para cada temporada en `seasons`, entrena con las anteriores."""
    out = []
    for s in range(seasons[0], seasons[1] + 1):
        train = data[data.season_idx < s]
        test = data[data.season_idx == s]
        m = factory()
        m.fit(train[cols], train.y)
        out.append(pd.Series(m.predict_proba(test[cols])[:, 1], index=test.index))
    return pd.concat(out)


def metricas(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return (
        -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
        np.mean((p - y) ** 2),
        np.mean((p >= 0.5) == (y == 1)),
    )


def ll_por_temporada(data, p):
    """Log-loss por temporada, para IC pareado por bootstrap."""
    d = pd.DataFrame({"t": data.temporada.values, "y": data.y.values, "p": np.clip(p, 1e-6, 1 - 1e-6)})
    d["l"] = -(d.y * np.log(d.p) + (1 - d.y) * np.log(1 - d.p))
    return d.groupby("t").l.mean()


def ic_pareado(ll_a, ll_b, n=5000, seed=7):
    rng = np.random.default_rng(seed)
    dif = (ll_a - ll_b).values
    boot = [dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(n)]
    return dif.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), int((dif < 0).sum()), len(dif)


def main():
    juegos = pd.read_csv(bm.JUEGOS_CSV)
    data = agregar_diferenciales(bm.build_walkforward_features(juegos))
    data = data.reset_index(drop=True)

    # Candidatos (los de validación)
    candidatos = []
    for c_name, cols in CONJUNTOS.items():
        if c_name == "elo":
            continue
        for C in [0.01, 0.1, 1.0]:
            candidatos.append(("Regresion Logistica", c_name, f"C={C}", cols,
                               lambda C=C, cols=cols: modelo_logit(C)))
        for depth, iters, leaf in itertools.product([2, 3], [50, 100, 200], [50, 100]):
            candidatos.append(("Gradient Boosting", c_name, f"prof={depth} iter={iters} hoja={leaf}", cols,
                               lambda d=depth, it=iters, lf=leaf: modelo_gb(d, it, lf)))

    filas = []
    for nombre, c_name, hp, cols, fac in candidatos:
        p = predecir_walkforward(data[data.season_idx <= VAL_SEASONS[1]], cols, fac, VAL_SEASONS)
        sub = data.loc[p.index]
        ll, br, ac = metricas(sub.y.values, p.values)
        filas.append({"modelo": nombre, "conjunto": c_name, "hiperparametros": hp,
                      "log_loss_val": ll, "brier_val": br, "accuracy_val": ac})
    val = pd.DataFrame(filas)
    # Elo en validación (referencia)
    ll_e, br_e, ac_e = metricas(data.loc[data.season_idx.between(*VAL_SEASONS)].y.values,
                                data.loc[data.season_idx.between(*VAL_SEASONS)].p_elo.values)
    val = pd.concat([pd.DataFrame([{"modelo": "Elo", "conjunto": "elo", "hiperparametros": "-",
                                    "log_loss_val": ll_e, "brier_val": br_e, "accuracy_val": ac_e}]),
                     val], ignore_index=True).sort_values("log_loss_val").reset_index(drop=True)
    OUT_VAL.parent.mkdir(parents=True, exist_ok=True)
    val.to_csv(OUT_VAL, index=False, float_format="%.5f")

    # Elegir el mejor candidato por modelo SOLO con validación
    mapa = {(nombre, c_name, hp): (cols, fac) for nombre, c_name, hp, cols, fac in candidatos}
    cfg = {}
    for nombre in ["Regresion Logistica", "Gradient Boosting"]:
        fila = val[val.modelo == nombre].iloc[0]
        cfg[nombre] = mapa[(nombre, fila.conjunto, fila.hiperparametros)]

    # Prueba final: una sola vez
    test_data = data[data.season_idx.between(*TEST_SEASONS)]
    p_elo = test_data.p_elo.values
    ll_elo_t = ll_por_temporada(test_data, p_elo)
    lista = [{"modelo": "Elo", "hiperparametros": "-", "dif_vs_elo": 0.0, "ic95_bajo": 0.0,
              "ic95_alto": 0.0, "temporadas_mejor_que_elo": "-",
              **dict(zip(["log_loss", "brier", "accuracy"], metricas(test_data.y.values, p_elo)))}]
    for nombre, (cols, fac) in cfg.items():
        hp = val[(val.modelo == nombre)].iloc[0].hiperparametros
        p = predecir_walkforward(data[data.season_idx <= TEST_SEASONS[1]], cols, fac, TEST_SEASONS)
        sub = data.loc[p.index]
        ll_m = ll_por_temporada(sub, p.values)
        dif, lo, hi, gana, total = ic_pareado(ll_m, ll_elo_t.reindex(ll_m.index))
        lista.append({"modelo": nombre, "hiperparametros": hp,
                      **dict(zip(["log_loss", "brier", "accuracy"], metricas(sub.y.values, p.values))),
                      "dif_vs_elo": dif, "ic95_bajo": lo, "ic95_alto": hi,
                      "temporadas_mejor_que_elo": f"{gana}/{total}"})
    prueba = pd.DataFrame(lista)
    prueba.to_csv(OUT_TEST, index=False, float_format="%.5f")

    lineas = [
        "# Benchmark optimizado (validación + prueba)",
        "",
        f"- Validación: temporadas {data.loc[data.season_idx == VAL_SEASONS[0], 'temporada'].iloc[0]} a "
        f"{data.loc[data.season_idx == VAL_SEASONS[1], 'temporada'].iloc[0]} ({len(val)} configuraciones).",
        f"- Prueba: temporadas {data.loc[data.season_idx == TEST_SEASONS[0], 'temporada'].iloc[0]} a "
        f"{data.loc[data.season_idx == TEST_SEASONS[1], 'temporada'].iloc[0]} (una sola evaluación).",
        "",
        "## Mejor configuración por modelo (elegida solo con validación)",
        "",
        md_tabla(val.groupby("modelo").head(1)),
        "",
        "## Resultado en prueba",
        "",
        md_tabla(prueba),
        "",
    ]
    OUT_MD.write_text("\n".join(lineas), encoding="utf-8")
    print("VALIDACIÓN (top 6):")
    print(val.head(6).to_string(index=False))
    print("\nPRUEBA:")
    print(prueba.to_string(index=False))
    print(f"\nEscritos: {OUT_VAL}, {OUT_TEST}, {OUT_MD}")


if __name__ == "__main__":
    main()
