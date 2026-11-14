"""Escritura de predicciones y métricas. Cada archivo se reemplaza de una vez, nunca a medias."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import SALIDA

COLUMNAS_PREDICCION = ["fila", "semana_t1", "y_real", "y_pred"]


def ruta_predicciones(modelo: str, semilla: int, salida: Path = SALIDA, subcarpeta: str = "") -> Path:
    """Devuelve la ruta acordada en DECISIONES.md: `<modelo>_s<semilla>.parquet`."""
    return Path(salida) / "resultados" / "predicciones" / subcarpeta / f"{modelo}_s{semilla}.parquet"


def guardar_predicciones(modelo: str, semilla: int, fila: np.ndarray, semana_t1: np.ndarray,
                         y_real: np.ndarray, y_pred: np.ndarray, salida: Path = SALIDA,
                         subcarpeta: str = "") -> Path:
    """Guarda predicciones en el formato acordado con Camilo.

    Un modelo y una semilla comparten archivo entre pliegues. Si una `fila` ya estaba, se reemplaza,
    así que repetir un pliegue no duplica nada. Las de la prueba van en `subcarpeta="prueba"`.
    """
    ruta = ruta_predicciones(modelo, semilla, salida, subcarpeta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    nuevo = pd.DataFrame({"fila": fila, "semana_t1": semana_t1, "y_real": y_real, "y_pred": y_pred})
    if ruta.exists():
        previo = pd.read_parquet(ruta)
        nuevo = pd.concat([previo[~previo["fila"].isin(nuevo["fila"])], nuevo])
    temporal = ruta.with_suffix(".tmp")
    nuevo.sort_values("fila")[COLUMNAS_PREDICCION].to_parquet(temporal, index=False)
    os.replace(temporal, ruta)
    return ruta


def actualizar_csv(ruta: Path, filas: pd.DataFrame, clave: list[str]) -> None:
    """Agrega filas a un CSV de resultados; si la clave ya estaba, la reemplaza."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if ruta.exists():
        filas = pd.concat([pd.read_csv(ruta), filas]).drop_duplicates(clave, keep="last")
    temporal = ruta.with_suffix(".tmp")
    filas.to_csv(temporal, index=False)
    os.replace(temporal, ruta)
