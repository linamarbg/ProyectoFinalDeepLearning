"""Análisis exploratorios del Entregable 2 (preregistro v2, sección 9). No deciden nada.

Todos salen de las predicciones de 2025 que ya guardó la corrida definitiva: no se entrena ni se
evalúa nada nuevo, así que el conjunto de prueba no se vuelve a consultar.

1. Segmentos: MAE por historia del corredor (menos o más de 52 semanas), por semestre, por estrato
   del objetivo (semana de interrupción o no) y por mercado.
2. Incertidumbre conforme por bloques semanales en los tres modelos de menor MAE medio. Para cada
   semana de 2025 el cuantil sale de los residuos de las semanas anteriores (al menos 8), así que la
   calibración es disjunta de la semana que se evalúa. Cobertura marginal y por subgrupo.
3. Techo de desempeño: MAE del pronóstico por conjunto (mediana de los modelos), como estimación de
   la predictibilidad (sección 12.1 del enunciado), y la distancia γ. También la correlación de
   errores entre modelos.
4. Costo: frontera de Pareto del MAE frente a parámetros, tiempo de entrenamiento y de inferencia, y
   costo por unidad de mejora η frente a la CNN, con IC por bootstrap sobre semillas.

Uso:
    python src/exploratorios_e2.py --predicciones RUTA/resultados/predicciones/prueba \
        --metricas RUTA_E2/metricas_por_corrida.csv resultados/definitiva_metricas_por_corrida.csv \
        --salida resultados/exploratorios_e2
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import UMBRAL_Y

REFERENCIAS = {"mediana_entrenamiento", "persistencia", "ingenuo_estacional"}
BASE = "cnn"
SEMANAS_MINIMAS = 8
ALFAS = (0.1, 0.2)
HISTORIA = 52
COSTOS = ("parametros", "segundos_entrenamiento", "segundos_inferencia")
PATRON = re.compile(r"^(?P<modelo>.+)_s(?P<semilla>\d+)\.parquet$")


def leer_predicciones(carpeta: Path) -> pd.DataFrame:
    """Une las predicciones en formato largo: fila, semana_t1, y_real, y_pred, modelo, semilla."""
    partes = []
    for ruta in sorted(Path(carpeta).glob("*.parquet")):
        m = PATRON.match(ruta.name)
        if not m:
            continue
        d = pd.read_parquet(ruta, columns=["fila", "semana_t1", "y_real", "y_pred"])
        d["modelo"], d["semilla"] = m["modelo"], int(m["semilla"])
        partes.append(d)
    if not partes:
        raise FileNotFoundError(f"No hay predicciones <modelo>_s<semilla>.parquet en {carpeta}.")
    return pd.concat(partes, ignore_index=True)


def atributos(panel: pd.DataFrame, filas: np.ndarray) -> pd.DataFrame:
    """Segmentos de cada fila de prueba, a partir del panel ordenado como en `datos.cargar_panel`."""
    p = panel.sort_values(["semana_t1", "mercado", "cod_mpio"], kind="mergesort").reset_index(drop=True)
    p = p.iloc[filas]
    return pd.DataFrame({
        "fila": filas,
        "historia": np.where(p["antig_sem"].to_numpy() >= HISTORIA, f">={HISTORIA}", f"<{HISTORIA}"),
        "mercado": p["mercado"].to_numpy(),
        "semestre": np.where(pd.to_datetime(p["semana_t1"]).dt.month.to_numpy() <= 6, "S1", "S2"),
    })


def ic_semillas(x: pd.Series) -> tuple[float, float, float]:
    """Media e IC 95 % t sobre semillas (la unidad de independencia de la corrida)."""
    from scipy import stats
    x = x.dropna().to_numpy()
    if len(x) < 2:
        return float(x.mean()), np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def segmentos(pred: pd.DataFrame, attr: pd.DataFrame) -> pd.DataFrame:
    d = pred.merge(attr, on="fila", how="left")
    d["estrato"] = np.where(d["y_real"] < UMBRAL_Y, "interrupcion", "normal")
    d["error"] = (d["y_real"] - d["y_pred"]).abs()
    filas = []
    for tipo in ("historia", "semestre", "estrato", "mercado"):
        por = d.groupby(["modelo", "semilla", tipo])["error"].agg(["mean", "size"]).reset_index()
        for (modelo, seg), g in por.groupby(["modelo", tipo]):
            media, lo, hi = ic_semillas(g["mean"])
            filas.append({"tipo": tipo, "segmento": seg, "modelo": modelo, "filas": int(g["size"].iloc[0]),
                          "semillas": len(g), "mae": media, "ic_inf": lo, "ic_sup": hi})
    return pd.DataFrame(filas)


def cuantil_conforme(residuos: np.ndarray, alfa: float) -> float:
    n = len(residuos)
    k = min(int(np.ceil((n + 1) * (1 - alfa))), n)
    return float(np.sort(residuos)[k - 1])


def conforme_bloques(d: pd.DataFrame, alfa: float, minimas: int = SEMANAS_MINIMAS) -> pd.DataFrame:
    """Intervalo ŷ ± q por semana, con q calibrado en las semanas anteriores de la misma corrida.

    Returns
    -------
    Las filas evaluadas (desde la semana `minimas` + 1) con `cubre` y `ancho`.
    """
    d = d.sort_values("semana_t1")
    semanas = np.sort(d["semana_t1"].unique())
    res = (d["y_real"] - d["y_pred"]).abs().to_numpy()
    sem = d["semana_t1"].to_numpy()
    partes = []
    for i in range(minimas, len(semanas)):
        cal = res[sem < semanas[i]]
        q = cuantil_conforme(cal, alfa)
        en = sem == semanas[i]
        partes.append(pd.DataFrame({"fila": d["fila"].to_numpy()[en], "cubre": res[en] <= q, "ancho": 2 * q}))
    return pd.concat(partes, ignore_index=True)


def incertidumbre(pred: pd.DataFrame, modelos: list[str]) -> pd.DataFrame:
    filas = []
    for modelo in modelos:
        for semilla, d in pred[pred["modelo"] == modelo].groupby("semilla"):
            for alfa in ALFAS:
                c = conforme_bloques(d, alfa).merge(d[["fila", "y_real", "y_pred"]], on="fila")
                c["estrato"] = np.where(c["y_real"] < UMBRAL_Y, "interrupcion", "normal")
                c["tercil_pred"] = pd.qcut(c["y_pred"], 3, labels=["bajo", "medio", "alto"]).astype(str)
                grupos = [("marginal", "todas", c)]
                grupos += [("estrato", k, g) for k, g in c.groupby("estrato")]
                grupos += [("tercil_pred", k, g) for k, g in c.groupby("tercil_pred")]
                for tipo, seg, g in grupos:
                    filas.append({"modelo": modelo, "semilla": semilla, "alfa": alfa, "nominal": 1 - alfa,
                                  "tipo": tipo, "segmento": seg, "filas": len(g),
                                  "cobertura": g["cubre"].mean(), "ancho_medio": g["ancho"].mean()})
    return pd.DataFrame(filas)


def resumir_incertidumbre(u: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for (modelo, alfa, tipo, seg), g in u.groupby(["modelo", "alfa", "tipo", "segmento"]):
        media, lo, hi = ic_semillas(g["cobertura"])
        filas.append({"modelo": modelo, "nominal": 1 - alfa, "tipo": tipo, "segmento": seg,
                      "cobertura": media, "ic_inf": lo, "ic_sup": hi, "ancho_medio": g["ancho_medio"].mean()})
    return pd.DataFrame(filas)


def promedio_semillas(pred: pd.DataFrame) -> pd.DataFrame:
    """Predicción media de cada modelo por fila (ancho: una columna por modelo)."""
    return pred.pivot_table(index="fila", columns="modelo", values="y_pred", aggfunc="mean")


def techo(pred: pd.DataFrame, mae_medio: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MAE del conjunto por mediana de los modelos y γ frente a dos bases."""
    redes = pred[~pred["modelo"].isin(REFERENCIAS)]
    ancho = promedio_semillas(redes)
    y = redes.drop_duplicates("fila").set_index("fila")["y_real"].reindex(ancho.index)
    s_techo = float((y - ancho.median(axis=1)).abs().mean())
    s_media = float((y - ancho.mean(axis=1)).abs().mean())
    mejor = mae_medio.drop(list(REFERENCIAS), errors="ignore").idxmin()
    filas = [{"concepto": "conjunto_mediana", "valor": s_techo},
             {"concepto": "conjunto_media", "valor": s_media},
             {"concepto": f"mejor_modelo:{mejor}", "valor": float(mae_medio[mejor])}]
    for base in (BASE, "mediana_entrenamiento"):
        if base in mae_medio:
            s_base = float(mae_medio[base])
            filas.append({"concepto": f"base:{base}", "valor": s_base})
            filas.append({"concepto": f"gamma_frente_a_{base}",
                          "valor": (s_techo - float(mae_medio[mejor])) / (s_techo - s_base)})
    errores = ancho.sub(y, axis=0)
    return pd.DataFrame(filas), errores.corr().round(4)


def no_dominados(score: np.ndarray, costo: np.ndarray) -> np.ndarray:
    """True si ningún otro modelo es mejor o igual en ambos y estrictamente mejor en uno."""
    n = len(score)
    return np.array([not any((score[j] <= score[i] and costo[j] <= costo[i]) and
                             (score[j] < score[i] or costo[j] < costo[i]) for j in range(n))
                     for i in range(n)])


def costo(metricas: pd.DataFrame, reps: int = 2000, semilla: int = 0) -> pd.DataFrame:
    m = metricas[metricas["conjunto"] == "prueba"]
    t = m.groupby("modelo").agg(mae=("mae", "mean"), semillas=("semilla", "nunique"),
                                **{c: (c, "mean") for c in COSTOS}).reset_index()
    for c in COSTOS:
        t[f"pareto_{c}"] = no_dominados(t["mae"].to_numpy(), t[c].to_numpy())
    rng = np.random.default_rng(semilla)
    base = m[m["modelo"] == BASE]
    for c in COSTOS:
        t[f"eta_{c}"], t[f"eta_{c}_ic_inf"], t[f"eta_{c}_ic_sup"] = np.nan, np.nan, np.nan
        if base.empty:
            continue
        for i, fila in t.iterrows():
            g = m[m["modelo"] == fila["modelo"]]
            dc = fila[c] - base[c].mean()
            if fila["modelo"] == BASE or dc == 0:
                continue
            boot = [(rng.choice(g["mae"], len(g)).mean() - rng.choice(base["mae"], len(base)).mean()) /
                    (rng.choice(g[c], len(g)).mean() - rng.choice(base[c], len(base)).mean())
                    for _ in range(reps)]
            t.loc[i, f"eta_{c}"] = (fila["mae"] - base["mae"].mean()) / dc
            t.loc[i, [f"eta_{c}_ic_inf", f"eta_{c}_ic_sup"]] = np.percentile(boot, [2.5, 97.5])
    return t.sort_values("mae")


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--predicciones", type=Path, required=True)
    a.add_argument("--metricas", type=Path, nargs="+", required=True)
    a.add_argument("--panel", type=Path, default=None, help="por defecto, config.PANEL")
    a.add_argument("--salida", type=Path, required=True)
    a.add_argument("--tres", nargs=3, default=None, help="por defecto, los tres de menor MAE medio")
    args = a.parse_args()

    from config import PANEL
    pred = leer_predicciones(args.predicciones)
    panel = pd.read_parquet(args.panel or PANEL, columns=["semana_t1", "mercado", "cod_mpio", "antig_sem"])
    args.salida.mkdir(parents=True, exist_ok=True)

    mae = (pred.assign(e=(pred["y_real"] - pred["y_pred"]).abs())
           .groupby(["modelo", "semilla"])["e"].mean().groupby("modelo").mean())
    tres = args.tres or list(mae.drop(list(REFERENCIAS), errors="ignore").nsmallest(3).index)
    print("MAE medio por modelo:\n" + mae.sort_values().round(5).to_string())

    segmentos(pred, atributos(panel, np.sort(pred["fila"].unique()))).to_csv(
        args.salida / "segmentos.csv", index=False)
    u = incertidumbre(pred, tres)
    u.to_csv(args.salida / "conforme_por_corrida.csv", index=False)
    resumir_incertidumbre(u).to_csv(args.salida / "conforme_resumen.csv", index=False)
    t, corr = techo(pred, mae)
    t.to_csv(args.salida / "techo.csv", index=False)
    corr.to_csv(args.salida / "correlacion_errores.csv")
    metricas = pd.concat([pd.read_csv(r) for r in args.metricas], ignore_index=True)
    costo(metricas).to_csv(args.salida / "costo_pareto.csv", index=False)
    print(f"Tres para la incertidumbre: {', '.join(tres)}.\n" + t.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
