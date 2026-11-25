"""Junta las semillas 9 y 10 del Entregable 3 con las semillas 1 a 8 de las definitivas.

Entradas:
* `estadistica/resultados_e2/metricas_por_corrida.csv`: semillas 1 a 8 de toda la familia y las tres
  referencias (semilla 0), recalculadas desde las predicciones de 2025 (solo se lee).
* `resultados/semillas_e3/metricas_por_corrida_{a,b}.csv`: las 30 corridas nuevas, tal como las
  escribió `semillas_e3.py` en Colab.

Las métricas de entrenamiento y las recalculadas coinciden en las semillas 1 a 8 (diferencia máxima
del orden de 1e-16 en MAE, RMSE, MASE y AUC), así que se pueden juntar. El sesgo no está en las
corridas nuevas: hace falta bajar sus predicciones para calcularlo.

Salidas, en `resultados/semillas_e3/`:
* `diez_semillas_por_corrida.csv`: una fila por modelo y semilla, con su origen.
* `resumen_por_modelo.csv`: media, DE e IC 95 % (t de Student) con las diez semillas, y la media con
  las ocho anteriores para ver cuánto se mueve.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

from config import RAIZ

CARPETA = RAIZ / "resultados" / "semillas_e3"
ANTERIORES = RAIZ / "estadistica" / "resultados_e2" / "metricas_por_corrida.csv"
METRICAS = ["mae", "rmse", "mase", "auc_interrupcion"]


def nuevas() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(CARPETA / f"metricas_por_corrida_{g}.csv") for g in "ab"])
    d = d[d["conjunto"] == "prueba"].rename(columns={"auc": "auc_interrupcion"})
    if d.duplicated(["modelo", "semilla"]).any() or not set(d["semilla"]) <= {9, 10}:
        raise ValueError("Las corridas nuevas deben ser una por modelo y semilla, solo la 9 y la 10.")
    return d[["modelo", "semilla", *METRICAS, "gpu"]].assign(origen="e3")


def juntar(anteriores: pd.DataFrame, nuevas: pd.DataFrame) -> pd.DataFrame:
    a = anteriores[["modelo", "semilla", *METRICAS]].assign(origen="definitiva")
    d = pd.concat([a, nuevas], ignore_index=True)
    if d.duplicated(["modelo", "semilla"]).any():
        raise ValueError("Hay semillas repetidas entre las definitivas y las del E3.")
    return d.sort_values(["modelo", "semilla"]).reset_index(drop=True)


def resumen(d: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for modelo, g in d.groupby("modelo"):
        f = {"modelo": modelo, "corridas": len(g)}
        for m in METRICAS:
            x = g[m].to_numpy()
            f[f"{m}_media"] = x.mean()
            f[f"{m}_de"] = x.std(ddof=1) if len(x) > 1 else np.nan
            if len(x) > 1:
                h = stats.t.ppf(0.975, len(x) - 1) * f[f"{m}_de"] / np.sqrt(len(x))
                f[f"{m}_ic_inf"], f[f"{m}_ic_sup"] = f[f"{m}_media"] - h, f[f"{m}_media"] + h
            else:
                f[f"{m}_ic_inf"] = f[f"{m}_ic_sup"] = np.nan
        f["mae_media_8"] = g.loc[g["semilla"] <= 8, "mae"].mean()
        filas.append(f)
    r = pd.DataFrame(filas)
    r["mae_cambio"] = r["mae_media"] - r["mae_media_8"]
    return r.sort_values("mae_media").reset_index(drop=True)


def main() -> int:
    d = juntar(pd.read_csv(ANTERIORES), nuevas())
    r = resumen(d)
    d.to_csv(CARPETA / "diez_semillas_por_corrida.csv", index=False)
    r.to_csv(CARPETA / "resumen_por_modelo.csv", index=False)
    print(r[["modelo", "corridas", "mae_media", "mae_de", "mae_media_8", "mae_cambio"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
