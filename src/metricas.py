"""Métricas de DECISIONES.md: primaria MAE; secundarias RMSE, MASE y AUC de interrupción."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import UMBRAL_Y


def mae(y: np.ndarray, pred: np.ndarray) -> float:
    """Calcula el error absoluto medio."""
    return float(np.mean(np.abs(y - pred)))


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    """Calcula la raíz del error cuadrático medio."""
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def escala_mase(p: pd.DataFrame, filas: np.ndarray) -> float:
    """Calcula el denominador del MASE: el error de la persistencia en filas de entrenamiento.

    Es una sola escala para todo el panel en cada pliegue, no una por corredor, porque y_reg ya
    está normalizado por la base de cada corredor y las series cortas darían escalas inestables.
    """
    t = p.iloc[filas]
    return mae(t["y_reg"].to_numpy(), np.log1p(t["ratio_t"].to_numpy()))


def auc_interrupcion(y: np.ndarray, pred: np.ndarray) -> float:
    """Calcula el AUC de detectar una interrupción: entre menor el pronóstico, mayor el riesgo."""
    return float(roc_auc_score((y < UMBRAL_Y).astype(int), -pred))


def evaluar(y: np.ndarray, pred: np.ndarray, escala: float) -> dict[str, float]:
    """Calcula las cuatro métricas del proyecto.

    Parameters
    ----------
    y, pred : valores reales y pronosticados de y_reg.
    escala : denominador del MASE, de `escala_mase`, calculado con el entrenamiento del pliegue.
    """
    error = mae(y, pred)
    return {"mae": error, "rmse": rmse(y, pred), "mase": error / escala,
            "auc": auc_interrupcion(y, pred)}
