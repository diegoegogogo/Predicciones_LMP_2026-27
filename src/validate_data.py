"""Auditoría de calidad de datos (Fase 1 del plan de recomendaciones).

Uso (desde la raíz del proyecto):
    python src/validate_data.py

Revisa data/juegos_lmp.csv contra data/standings_lmp.csv y escribe
results/reporte_calidad_datos.md con las pruebas pasadas, falladas y excepciones.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
JUEGOS = ROOT / "data" / "juegos_lmp.csv"
STANDINGS = ROOT / "data" / "standings_lmp.csv"
REPORTE = ROOT / "results" / "reporte_calidad_datos.md"

CATALOGO = {
    "Águilas de Mexicali", "Algodoneros de Guasave", "Cañeros de Los Mochis", "Charros de Jalisco",
    "Jaguares de Nayarit", "Mayos de Navojoa", "Naranjeros de Hermosillo", "Sultanes de Monterrey",
    "Tomateros de Culiacán", "Tucson Baseball Team", "Venados de Mazatlán", "Yaquis de Obregón",
}
# Excepciones documentadas en data/NOTAS_DATOS.md
EXCEPCIONES = {
    "empates": "13 juegos con empate (resultado_local = 0.5); el Elo los excluye del ajuste logístico.",
}


def main():
    j = pd.read_csv(JUEGOS)
    s = pd.read_csv(STANDINGS)
    resultados = []  # (grupo, prueba, estado, detalle)

    def prueba(grupo, nombre, ok, detalle=""):
        resultados.append((grupo, nombre, "PASA" if ok else "FALLA", detalle))

    # --- juegos
    prueba("Juegos", "game_pk único", not j.game_pk.duplicated().any(),
           f"duplicados: {j.game_pk.duplicated().sum()}")
    # Dobles jornadas con el mismo marcador son válidas: se distinguen por juego_num y game_pk.
    dup_partido = j.duplicated(subset=["fecha", "local", "visitante", "juego_num",
                                       "carreras_local", "carreras_visitante"], keep=False)
    prueba("Juegos", "sin duplicados fecha + local + visitante + juego_num + marcador", not dup_partido.any(),
           f"filas sospechosas: {dup_partido.sum()}")
    dobles = j[j.duplicated(subset=["fecha", "local", "visitante", "carreras_local", "carreras_visitante"], keep=False)]
    lista_dobles = [
        f"{r.fecha} {r.local} vs {r.visitante} {int(r.carreras_local)}-{int(r.carreras_visitante)}"
        for r in dobles.sort_values(["fecha", "game_pk"]).drop_duplicates(
            subset=["fecha", "local", "visitante", "carreras_local", "carreras_visitante"]).itertuples()
    ]
    EXCEPCIONES["dobles jornadas"] = (
        f"{dobles.game_pk.nunique() // 2} pares de dobles jornadas con mismo marcador (juego_num 1 y 2, "
        f"game_pk distinto), no son duplicados: " + "; ".join(lista_dobles)
    )
    equipos = set(j.local) | set(j.visitante)
    fuera = sorted(equipos - CATALOGO)
    prueba("Juegos", "todos los equipos están en el catálogo", not fuera, f"fuera de catálogo: {fuera}")
    prueba("Juegos", "ningún equipo juega contra sí mismo", not (j.local == j.visitante).any())
    prueba("Juegos", "temporada única por juego (formato AAAA-AA)",
           j.temporada.str.match(r"^\d{4}-\d{2}$").all())
    fechas = pd.to_datetime(j.fecha)
    anio_ini = j.temporada.str[:4].astype(int)
    fuera_rango = ((fechas.dt.year != anio_ini) & (fechas.dt.year != anio_ini + 1)).sum()
    prueba("Juegos", "fechas dentro del rango de su temporada", fuera_rango == 0, f"fuera de rango: {fuera_rango}")
    nulos = j[["carreras_local", "carreras_visitante"]].isna().any(axis=1)
    prueba("Juegos", "marcadores nulos solo en forfeits documentados", (nulos <= (j.estado == "Forfeit")).all(),
           f"juegos con marcador nulo: {nulos.sum()}, todos de estado Forfeit (no entran al ajuste por carreras)")
    prueba("Juegos", "marcadores no negativos", not ((j.carreras_local < 0) | (j.carreras_visitante < 0)).any())
    jugados = j[j.estado != "Forfeit"]
    coherente = ((jugados.resultado_local == 1) == (jugados.carreras_local > jugados.carreras_visitante)) \
        | jugados.resultado_local.eq(0.5)
    prueba("Juegos", "resultado_local coincide con el marcador (excluye forfeits y empates)", coherente.all(),
           f"incoherentes: {(~coherente).sum()}")
    EXCEPCIONES["forfeit"] = ("2020-21, Águilas de Mexicali vs Yaquis de Obregón (22-nov-2020): forfeit sin marcador, "
                              "registrado como victoria local en el Elo y en los standings.")

    # --- coherencia con standings
    gan = pd.concat([
        j.assign(eq=j.local, w=(j.resultado_local == 1).astype(int), l=(j.resultado_local == 0).astype(int)),
        j.assign(eq=j.visitante, w=(j.resultado_local == 0).astype(int), l=(j.resultado_local == 1).astype(int)),
    ]).groupby(["temporada", "eq"])[["w", "l"]].sum().reset_index()
    cruce = s.merge(gan, left_on=["temporada", "equipo"], right_on=["temporada", "eq"], how="left")
    prueba("Standings", "cada fila equipo-temporada tiene juegos en el dataset",
           cruce.w.notna().all(), f"filas sin juegos: {cruce.w.isna().sum()}")
    dif_wl = cruce[(cruce.ganados != cruce.w) | (cruce.perdidos != cruce.l)]
    prueba("Standings", "ganados/perdidos = suma de juegos (empates excluidos)", dif_wl.empty,
           f"filas que no coinciden: {len(dif_wl)}")
    rs = pd.concat([
        j.assign(eq=j.local, rf=j.carreras_local, rc=j.carreras_visitante),
        j.assign(eq=j.visitante, rf=j.carreras_visitante, rc=j.carreras_local),
    ]).groupby(["temporada", "eq"])[["rf", "rc"]].sum().reset_index()
    cr = s.merge(rs, left_on=["temporada", "equipo"], right_on=["temporada", "eq"], how="left")
    dif_r = cr[(cr.carreras_a_favor != cr.rf) | (cr.carreras_en_contra != cr.rc)]
    prueba("Standings", "carreras a favor/en contra = suma de juegos", dif_r.empty,
           f"filas que no coinciden: {len(dif_r)} "
           "(ver incidencias conocidas en data/NOTAS_DATOS.md)")
    bal = s.groupby("temporada").agg(g=("ganados", "sum"), p=("perdidos", "sum"),
                                     rf=("carreras_a_favor", "sum"), rc=("carreras_en_contra", "sum"))
    prueba("Standings", "cada temporada balancea ganados = perdidos", (bal.g == bal.p).all(),
           f"temporadas que no balancean: {list(bal.index[bal.g != bal.p])}")
    prueba("Standings", "cada temporada balancea carreras a favor = en contra", (bal.rf == bal.rc).all(),
           f"temporadas que no balancean: {list(bal.index[bal.rf != bal.rc])}")
    prueba("Standings", "un solo campeón por temporada", (s.groupby("temporada").fue_campeon.sum() == 1).all())

    # --- estadísticas de conteo por equipo
    juegos_eq = s.groupby("temporada").size()
    prueba("Standings", "equipos por temporada = 8 (hasta 2018-19) o 10 (desde 2019-20)", juegos_eq.isin([8, 10]).all(),
           f"conteos: {juegos_eq.value_counts().to_dict()}")

    pasa = sum(1 for r in resultados if r[2] == "PASA")
    falla = [r for r in resultados if r[2] == "FALLA"]
    lineas = [
        "# Reporte de calidad de datos",
        "",
        f"Generado por `src/validate_data.py` sobre `data/juegos_lmp.csv` ({len(j):,} juegos) "
        f"y `data/standings_lmp.csv` ({len(s)} filas).",
        "",
        f"**Resultado:** {pasa} pruebas pasan, {len(falla)} fallan.",
        "",
        "| Grupo | Prueba | Estado | Detalle |",
        "| --- | --- | --- | --- |",
    ]
    lineas += [f"| {g} | {n} | {e} | {d} |" for g, n, e, d in resultados]
    lineas += ["", "## Excepciones documentadas", ""]
    lineas += [f"- **{k}:** {v}" for k, v in EXCEPCIONES.items()]
    REPORTE.parent.mkdir(parents=True, exist_ok=True)
    REPORTE.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    for g, n, e, d in resultados:
        print(f"[{e}] {g}: {n}" + (f" -> {d}" if d and e == 'FALLA' else ""))
    print(f"\n{pasa} pasan, {len(falla)} fallan. Reporte en {REPORTE}")


if __name__ == "__main__":
    main()
