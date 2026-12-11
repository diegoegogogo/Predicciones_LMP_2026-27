"""Recalibración del Elo con regresión logística (Platt), con el mismo protocolo que optimizar_benchmark.py.

Probabilidad de victoria local:
    p_platt = sigmoide(a + b * diff_elo)
donde a y b se ajustan SOLO con temporadas anteriores (walk-forward).

Protocolo:
- Validación (2009-10 a 2016-17): decide si la recalibración mejora el Elo crudo.
- Prueba (2017-18 a 2025-26): se evalúa una sola vez.

Comparación incluida:
- Elo crudo (p_elo, fórmula con localía expansiva).
- Platt walk-forward sobre diff_elo (mismo tipo de función que usa la app).

Uso (desde la raíz del proyecto):
    python src/recalibrar_elo.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import benchmark_modelos_juego as bm  # noqa: E402
import optimizar_benchmark as ob  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

OUT_VAL = ROOT / "results" / "recalibracion_elo_validacion.csv"
OUT_TEST = ROOT / "results" / "recalibracion_elo_prueba.csv"
OUT_MD = ROOT / "results" / "recalibracion_elo.md"

VAL = (3, 10)
TEST = (11, 19)


def platt_walkforward(data, seasons):
    """p_platt para cada juego de `seasons`, con a,b ajustados solo con temporadas previas."""
    out = []
    for s in range(seasons[0], seasons[1] + 1):
        train = data[data.season_idx < s]
        test = data[data.season_idx == s]
        m = LogisticRegression(C=1e6, max_iter=1000)
        m.fit(train[["diff_elo"]].values, train.y.values)
        out.append(pd.Series(m.predict_proba(test[["diff_elo"]].values)[:, 1], index=test.index))
    return pd.concat(out)


def ece(y, p, bins=10):
    """Error de calibración esperado sobre deciles de probabilidad predicha."""
    d = pd.DataFrame({"p": p, "y": y})
    d["q"] = pd.qcut(d.p, bins, duplicates="drop")
    g = d.groupby("q", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return float((g.n / g.n.sum() * (g.pred - g.obs).abs()).sum())


def fila(nombre, data, p):
    ll, br, ac = ob.metricas(data.y.values, p)
    return {"modelo": nombre, "log_loss": ll, "brier": br, "accuracy": ac, "ece": ece(data.y.values, p)}


def main():
    juegos = pd.read_csv(bm.JUEGOS_CSV)
    data = bm.build_walkforward_features(juegos).reset_index(drop=True)

    # --- Validación ---
    val = data[data.season_idx.between(*VAL)]
    p_plat_val = platt_walkforward(data, VAL).loc[val.index].values
    filas_val = [fila("Elo crudo", val, val.p_elo.values),
                 fila("Elo + Platt walk-forward", val, p_plat_val)]
    val_df = pd.DataFrame(filas_val)
    val_df.to_csv(OUT_VAL, index=False, float_format="%.5f")
    gana_val = val_df.loc[1, "log_loss"] < val_df.loc[0, "log_loss"]

    # --- Prueba (una sola vez) ---
    test = data[data.season_idx.between(*TEST)]
    p_plat_test = platt_walkforward(data, TEST).loc[test.index].values
    filas_test = [fila("Elo crudo", test, test.p_elo.values),
                  fila("Elo + Platt walk-forward", test, p_plat_test)]
    ll_crudo = ob.ll_por_temporada(test, test.p_elo.values)
    ll_plat = ob.ll_por_temporada(test, p_plat_test)
    dif, lo, hi, gana, total = ob.ic_pareado(ll_plat, ll_crudo.reindex(ll_plat.index))
    filas_test[1].update({"dif_vs_crudo": dif, "ic95_bajo": lo, "ic95_alto": hi,
                          "temporadas_mejor_que_crudo": f"{gana}/{total}"})
    filas_test[0].update({"dif_vs_crudo": 0.0, "ic95_bajo": 0.0, "ic95_alto": 0.0,
                          "temporadas_mejor_que_crudo": "-"})
    test_df = pd.DataFrame(filas_test)
    test_df.to_csv(OUT_TEST, index=False, float_format="%.5f")

    # Parámetros finales (ajustados con todos los datos, solo para la app)
    m_full = LogisticRegression(C=1e6, max_iter=1000).fit(data[["diff_elo"]].values, data.y.values)
    a_full, b_full = float(m_full.intercept_[0]), float(m_full.coef_[0][0])

    lineas = [
        "# Recalibración del Elo con logística (Platt)",
        "",
        f"- Validación: {data.loc[data.season_idx == VAL[0], 'temporada'].iloc[0]} a "
        f"{data.loc[data.season_idx == VAL[1], 'temporada'].iloc[0]} ({len(val)} juegos).",
        f"- Prueba: {data.loc[data.season_idx == TEST[0], 'temporada'].iloc[0]} a "
        f"{data.loc[data.season_idx == TEST[1], 'temporada'].iloc[0]} ({len(test)} juegos), una sola evaluación.",
        f"- Decisión con validación: {'Platt mejora' if gana_val else 'Platt NO mejora'} el log-loss del Elo crudo.",
        f"- Parámetros con toda la historia (para la app): a = {a_full:.5f}, b = {b_full:.6f}.",
        "",
        "## Validación",
        "",
        ob.md_tabla(val_df),
        "",
        "## Prueba",
        "",
        ob.md_tabla(test_df),
        "",
    ]
    OUT_MD.write_text("\n".join(lineas), encoding="utf-8")
    print(val_df.to_string(index=False))
    print()
    print(test_df.to_string(index=False))
    print(f"\nValidación: Platt {'mejora' if gana_val else 'no mejora'} el crudo.")
    print(f"a={a_full:.5f} b={b_full:.6f}")


if __name__ == "__main__":
    main()
