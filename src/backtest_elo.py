"""Fase 2-3 del plan: comparación de variantes de Elo con backtesting juego por juego.

Uso (desde la raíz del proyecto):
    python src/backtest_elo.py

Walk-forward: cada juego se predice solo con información de juegos anteriores (cronológico),
temporada por temporada, y después se actualiza el Elo con el resultado real.

Variantes (grid):
- localía: sí / no (H = 0)
- herencia entre temporadas: peso 0, 0.25, 0.5, 0.75
- margen de carreras: ninguno (solo W/L), truncado min(|d|, 5)/3, logarítmico log(1+|d|)/log(4)

Parámetros fijos (no optimizados aquí): K = 4, como en el modelo v0.
La ventaja de local H se estima en forma expansiva, solo con juegos ya jugados.

Salidas:
- results/backtest_elo_fase2.csv: métricas por variante.
- results/backtest_elo_fase2.md: resumen y comparación contra baselines.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
JUEGOS = ROOT / "data" / "juegos_lmp.csv"
SALIDA_CSV = ROOT / "results" / "backtest_elo_fase2.csv"
SALIDA_MD = ROOT / "results" / "backtest_elo_fase2.md"
K = 4.0
N_BOOT = 2000
SEED = 7


def cargar():
    j = pd.read_csv(JUEGOS)
    j = j.sort_values(["temporada", "fecha", "fecha_hora_utc", "game_pk"]).reset_index(drop=True)
    return j


def correr(j, peso, con_local, margen):
    """Walk-forward sobre todos los juegos. Devuelve una fila por juego decidido (sin empates)."""
    ratings, last, h_w, h_n = {}, {}, 0.0, 0.0
    seasons = list(dict.fromkeys(j.temporada))
    filas = []
    for s_idx, temp in enumerate(seasons):
        g = j[j.temporada == temp]
        equipos = set(g.local) | set(g.visitante)
        for eq in equipos:
            if eq not in ratings:
                ratings[eq] = 1500.0
            else:
                ratings[eq] = 1500.0 + (peso ** (s_idx - last[eq])) * (ratings[eq] - 1500.0)
        for r in g.itertuples(index=False):
            rh, ra = ratings[r.local], ratings[r.visitante]
            p_loc = (h_w + 1.0) / (h_n + 2.0)  # localía expansiva con suavizado de Laplace
            H = 400.0 * np.log10(p_loc / (1.0 - p_loc)) if con_local else 0.0
            p_pred = 1.0 / (1.0 + 10.0 ** ((ra - (rh + H)) / 400.0))
            y = float(r.resultado_local)
            if y != 0.5:
                filas.append((temp, p_pred, y, (h_w + 1.0) / (h_n + 2.0)))
                h_w += y
                h_n += 1.0
            if margen == "ninguno":
                mult = 1.0
            else:
                d = abs(r.carreras_local - r.carreras_visitante) if pd.notna(r.carreras_local) else 1.0
                mult = min(d, 5.0) / 3.0 if margen == "truncado" else np.log1p(d) / np.log(4.0)
            delta = K * mult * (y - p_pred)
            ratings[r.local] = rh + delta
            ratings[r.visitante] = ra - delta
        for eq in equipos:
            last[eq] = s_idx
    return pd.DataFrame(filas, columns=["temporada", "p", "y", "p_base_local"])


def metricas(df):
    p = df.p.clip(1e-6, 1 - 1e-6).values
    y = df.y.values
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    brier = np.mean((p - y) ** 2)
    acc = np.mean((p > 0.5) == (y == 1))
    return ll, brier, acc


def bootstrap_dif(df_a, df_b, n=N_BOOT, seed=SEED):
    """IC 95 % de la diferencia de log-loss (a − b) remuestreando temporadas completas."""
    rng = np.random.default_rng(seed)
    temps = sorted(df_a.temporada.unique())
    la = df_a.groupby("temporada").apply(lambda g: -np.mean(
        g.y * np.log(g.p.clip(1e-6, 1 - 1e-6)) + (1 - g.y) * np.log(1 - g.p.clip(1e-6, 1 - 1e-6))), include_groups=False)
    lb = df_b.groupby("temporada").apply(lambda g: -np.mean(
        g.y * np.log(g.p.clip(1e-6, 1 - 1e-6)) + (1 - g.y) * np.log(1 - g.p.clip(1e-6, 1 - 1e-6))), include_groups=False)
    d = (la - lb).reindex(temps).values
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def main():
    j = cargar()
    variantes = list(itertools.product([0.0, 0.25, 0.5, 0.75], [True, False], ["ninguno", "truncado", "logaritmico"]))
    resultados, preds = [], {}
    for peso, con_local, margen in variantes:
        df = correr(j, peso, con_local, margen)
        ll, br, acc = metricas(df)
        nombre = f"herencia={peso:g} | localía={'sí' if con_local else 'no'} | margen={margen}"
        preds[nombre] = df
        resultados.append({"variante": nombre, "herencia": peso, "localia": con_local, "margen": margen,
                           "log_loss": ll, "brier": br, "accuracy": acc, "juegos": len(df)})
    res = pd.DataFrame(resultados).sort_values("log_loss").reset_index(drop=True)

    # Baselines: moneda al aire y localía fija (expansiva), sobre los mismos juegos
    ref = preds[res.iloc[0].variante]
    base_coin = ref.assign(p=0.5)
    ll_c, br_c, acc_c = metricas(base_coin)
    base_loc = ref.assign(p=ref.p_base_local)
    ll_l, br_l, acc_l = metricas(base_loc)
    res = pd.concat([pd.DataFrame([
        {"variante": "BASELINE moneda 50 %", "herencia": None, "localia": None, "margen": None,
         "log_loss": ll_c, "brier": br_c, "accuracy": acc_c, "juegos": len(base_coin)},
        {"variante": "BASELINE localía expansiva", "herencia": None, "localia": None, "margen": None,
         "log_loss": ll_l, "brier": br_l, "accuracy": acc_l, "juegos": len(base_loc)},
    ]), res], ignore_index=True)

    SALIDA_CSV.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(SALIDA_CSV, index=False, float_format="%.4f")

    # Comparaciones pareadas contra la variante del modelo v0 (herencia 0.5, localía sí, margen ninguno)
    v0 = "herencia=0.5 | localía=sí | margen=ninguno"
    pareadas = []
    for nombre, df in preds.items():
        if nombre == v0:
            continue
        dif, lo, hi = bootstrap_dif(df, preds[v0])
        pareadas.append((nombre, dif, lo, hi))
    pareadas = sorted(pareadas, key=lambda x: x[1])

    lineas = [
        "# Fase 2-3: backtesting de variantes de Elo (juego por juego)",
        "",
        f"Juegos decididos (sin empates): {len(preds[v0]):,}. Temporadas 2006-07 a 2025-26. "
        "Predicción walk-forward: cada juego usa solo juegos anteriores. K fijo = 4.",
        "",
        "## Tabla de variantes (ordenada por log-loss)",
        "",
        "| Variante | Log-loss | Brier | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in res.itertuples():
        lineas.append(f"| {r.variante} | {r.log_loss:.4f} | {r.brier:.4f} | {r.accuracy:.3f} |")
    lineas += [
        "",
        f"## Diferencia de log-loss contra el modelo v0 ({v0})",
        "",
        "Diferencia = variante − v0. Negativa = la variante predice mejor. El IC 95 % remuestrea temporadas completas.",
        "Si el IC cruza cero, la diferencia no es clara.",
        "",
        "| Variante | Dif. log-loss | IC 95 % bajo | IC 95 % alto |",
        "| --- | ---: | ---: | ---: |",
    ]
    for nombre, dif, lo, hi in pareadas:
        lineas.append(f"| {nombre} | {dif:+.4f} | {lo:+.4f} | {hi:+.4f} |")
    lineas += [
        "",
        "## Lectura",
        "",
        "- Las variantes con carreras se comparan contra la misma base de juegos y el mismo K.",
        "- K no se optimizó en esta corrida; se usa 4, como en el modelo v0.",
        "- Esta es la validación juego por juego del plan (Fase 3). La decisión final se toma con estos números.",
    ]
    SALIDA_MD.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(res.head(8).to_string(index=False))
    print(f"\nPeor 3:\n{res.tail(3).to_string(index=False)}")
    print(f"\nComparación vs v0 (los 5 mejores y peores):")
    for p in pareadas[:5] + pareadas[-5:]:
        print(f"  {p[0]:60s} {p[1]:+.4f} [{p[2]:+.4f}, {p[3]:+.4f}]")
    print(f"\nEscritos: {SALIDA_CSV} y {SALIDA_MD}")


if __name__ == "__main__":
    main()
