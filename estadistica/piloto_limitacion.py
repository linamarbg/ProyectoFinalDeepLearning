"""Piloto de la limitación del paper guía (sección 5 del enunciado; preregistro v2, sección 8).

Métrica preregistrada: razón entre el MAE en las semanas de interrupción (y_real < ln 1,5) y el MAE en
el resto, en la validación de k4, con IC 95 % por bootstrap por corredor (B = 2000). Se declara
limitación si el IC de la razón queda por encima de 1 en los tres modelos (TFT, PatchTST, N-BEATS).

Uso:  python estadistica/piloto_limitacion.py --carpeta <predicciones de Drive>
Salida: resultados/piloto_limitacion_e2.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
UMBRAL = math.log(1.5)
MODELOS = ["tft", "patchtst", "nbeats"]


def razon_mae(d: pd.DataFrame) -> float:
    e = (d["y_real"] - d["y_pred"]).abs()
    i = d["y_real"] < UMBRAL
    return float(e[i].mean() / e[~i].mean())


def bootstrap_corredor(d: pd.DataFrame, B: int = 2000, semilla: int = 42) -> tuple[float, float]:
    """Remuestrea corredores completos con reemplazo; recalcula la razón con sus filas."""
    e = (d["y_real"] - d["y_pred"]).abs().to_numpy()
    i = (d["y_real"] < UMBRAL).to_numpy()
    cod, inv = np.unique(d["corredor"].to_numpy(), return_inverse=True)
    # sumas y conteos por corredor, separados por régimen
    s_i = np.bincount(inv, weights=e * i, minlength=len(cod))
    n_i = np.bincount(inv, weights=i.astype(float), minlength=len(cod))
    s_r = np.bincount(inv, weights=e * ~i, minlength=len(cod))
    n_r = np.bincount(inv, weights=(~i).astype(float), minlength=len(cod))
    rng = np.random.default_rng(semilla)
    est = np.empty(B)
    for b in range(B):
        w = np.bincount(rng.integers(0, len(cod), len(cod)), minlength=len(cod))
        est[b] = (w @ s_i / (w @ n_i)) / (w @ s_r / (w @ n_r))
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", type=Path, required=True)
    a = ap.parse_args()
    from datos import cargar_panel
    p = cargar_panel()[["fila", "mercado", "cod_mpio"]]
    p["corredor"] = p["mercado"].astype(str) + "|" + p["cod_mpio"].astype(str)
    res = {}
    for m in MODELOS:
        d = pd.read_parquet(a.carpeta / f"piloto_e2_{m}_s0.parquet").merge(p[["fila", "corredor"]], on="fila")
        e = (d["y_real"] - d["y_pred"]).abs()
        i = d["y_real"] < UMBRAL
        lo, hi = bootstrap_corredor(d)
        res[m] = {"filas": len(d), "frac_interrupcion": round(float(i.mean()), 4),
                  "mae_interrupcion": round(float(e[i].mean()), 4), "mae_resto": round(float(e[~i].mean()), 4),
                  "razon": round(razon_mae(d), 4), "ic95": [round(lo, 4), round(hi, 4)],
                  "ic_sobre_1": lo > 1}
    res["limitacion_declarada"] = all(res[m]["ic_sobre_1"] for m in MODELOS)
    res["criterio"] = "IC 95 % (bootstrap por corredor, B = 2000) de la razón por encima de 1 en los tres modelos"
    salida = RAIZ / "resultados" / "piloto_limitacion_e2.json"
    salida.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
