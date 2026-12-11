"""Random Forest con afinación anidada dentro de cada pliegue LOSO.

Igual que el Elo corregido: en cada una de las 20 temporadas de prueba, los
hiperparámetros del Random Forest se eligen con validación interna LOSO usando
solo las otras 19 temporadas. La temporada de prueba nunca participa.

Dos variantes:
  - RF (puntos, pct, posición, 1.ª y 2.ª vuelta)
  - RF + carreras (igual, más diferencia de carreras normalizada)

Salida: results/loso_06_rf_anidado.csv, results/hiperparametros_rf_06.csv
y un resumen en consola comparado con el Elo (results/loso_04_elo.csv).
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent.parent
PISO = 0.005
N_ARBOLES = 150
GRID = list(itertools.product([2, 3, None], [5, 10, 20], [2, 3]))  # max_depth, min_samples_leaf, max_features

st = pd.read_csv(ROOT / "data" / "standings_lmp.csv")
elo = pd.read_csv(ROOT / "results" / "loso_04_elo.csv")


def minmax(s):
    return (s - s.min()) / (s.max() - s.min())


st["puntos_total"] = st.puntos_1ra_vuelta + st.puntos_2da_vuelta
g = st.groupby("temporada")
st["n_equipos"] = g.equipo.transform("size")
st["puntos_norm"] = g.puntos_total.transform(minmax)
st["p1_norm"] = g.puntos_1ra_vuelta.transform(minmax)
st["p2_norm"] = g.puntos_2da_vuelta.transform(minmax)
st["rank_puntos"] = g.puntos_total.rank(ascending=False, method="min")
st["rank_rel"] = (st.rank_puntos - 1) / (st.n_equipos - 1)
st["pct_rel"] = st.pct - g.pct.transform("mean")
st["dif_norm"] = g.diferencia_carreras.transform(minmax)

VARS = {
    "RF anidado": ["puntos_norm", "p1_norm", "p2_norm", "rank_rel", "pct_rel"],
    "RF anidado + carreras": ["puntos_norm", "p1_norm", "p2_norm", "rank_rel", "pct_rel", "dif_norm"],
}
TEMPS = sorted(st.temporada.unique())


def normalizar(p, temporadas):
    s = pd.Series(p, index=temporadas.index).groupby(temporadas).transform("sum")
    return p / s.values


def rf_prob(tr, te, vars_, params):
    m = RandomForestClassifier(n_estimators=N_ARBOLES, random_state=0, n_jobs=1, **params)
    m.fit(tr[vars_], tr.fue_campeon)
    return np.maximum(m.predict_proba(te[vars_])[:, 1], PISO)


def elegir(tr, vars_):
    """Validación interna LOSO sobre las 19 (o 18) temporadas de entrenamiento."""
    mejor = None
    for md, msl, mf in GRID:
        params = {"max_depth": md, "min_samples_leaf": msl, "max_features": mf}
        lls = []
        for t in tr.temporada.unique():
            a, b = tr[tr.temporada != t], tr[tr.temporada == t]
            p = normalizar(rf_prob(a, b, vars_, params), b.temporada)
            lls.append(-np.log(p[b.fue_campeon.values == 1]).mean())
        score = float(np.mean(lls))
        if mejor is None or score < mejor[1]:
            mejor = (params, score)
    return mejor


partes, hiper = [], []
for t in TEMPS:
    tr, te = st[st.temporada != t], st[st.temporada == t].copy()
    for nombre, vars_ in VARS.items():
        par, ll_int = elegir(tr, vars_)
        te[nombre] = normalizar(rf_prob(tr, te, vars_, par), te.temporada)
        hiper.append({"temporada": t, "modelo": nombre,
                      "max_depth": par["max_depth"], "min_samples_leaf": par["min_samples_leaf"],
                      "max_features": par["max_features"], "ll_interno": round(ll_int, 4)})
    partes.append(te)
    print(f"{t} listo", flush=True)

pred = pd.concat(partes)
pred = pred.merge(elo[["temporada", "equipo", "p_campeon_elo"]], on=["temporada", "equipo"], how="left")
pred = pred.rename(columns={"p_campeon_elo": "Elo + Monte Carlo"})
assert pred["Elo + Monte Carlo"].notna().all()
pred["Uniforme"] = 1.0 / pred.n_equipos

COLS = ["Uniforme", "RF anidado", "RF anidado + carreras", "Elo + Monte Carlo"]


def ll_temp(col):
    c = pred[pred.fue_campeon == 1]
    return pd.Series(-np.log(c[col].values), index=c.temporada.values)


L = pd.DataFrame({c: ll_temp(c) for c in COLS})
resumen = pd.DataFrame({
    "log-loss": L.mean(),
    "mejora al uniforme": [f"{int((L[c] < L['Uniforme']).sum())} de 20" for c in COLS],
})
print("\n=== Log-loss LOSO ===")
print(resumen.round(3).to_string())

rng = np.random.default_rng(7)
B = 5000
idx = rng.integers(0, len(L), size=(B, len(L)))
medias = np.stack([L.values[i].mean(axis=0) for i in idx])
p_mejor = pd.Series(np.bincount(medias.argmin(axis=1), minlength=len(COLS)) / B, index=COLS)
print("\nP(mejor) por remuestreo:")
print(p_mejor.round(3).to_string())

print("\n=== Diferencia contra Elo (positivo = Elo mejor) ===")
for c in ["RF anidado", "RF anidado + carreras"]:
    d = (L[c] - L["Elo + Monte Carlo"]).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{c}: diferencia media {d.mean():+.3f}, IC 95 % [{lo:+.3f}, {hi:+.3f}], "
          f"temporadas donde Elo gana {int((d < 0).sum())} de 20")

out = pred[["temporada", "equipo", "fue_campeon"] + COLS]
out.to_csv(ROOT / "results" / "loso_06_rf_anidado.csv", index=False, float_format="%.4f")
pd.DataFrame(hiper).to_csv(ROOT / "results" / "hiperparametros_rf_06.csv", index=False)
print("\nGuardados: results/loso_06_rf_anidado.csv, results/hiperparametros_rf_06.csv")
