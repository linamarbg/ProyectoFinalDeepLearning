"""Datos sintéticos para las pruebas. Ninguna prueba lee 2025.

Uso, con pytest instalado:
    python3 -m pytest src/pruebas
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CATEGORICAS, DINAMICAS, DINAMICAS_LOG, ESTATICAS, ESTATICAS_LOG  # noqa: E402


@pytest.fixture
def panel_sintetico() -> pd.DataFrame:
    """Dos corredores por 80 semanas. Al corredor B le faltan las semanas 10 a 12 y 60."""
    rng = np.random.default_rng(7)
    semanas = pd.date_range("2020-01-06", periods=80, freq="W-MON")
    filas = []
    for corredor, mpio in [("A", "00001"), ("B", "00002")]:
        for i, s in enumerate(semanas):
            if corredor == "B" and (10 <= i <= 12 or i == 60):
                continue
            filas.append({"mercado": corredor, "cod_mpio": mpio, "semana": s, "numero": i})
    p = pd.DataFrame(filas)
    p["semana_t1"] = p["semana"] + pd.Timedelta(days=7)
    columnas = DINAMICAS_LOG + DINAMICAS + ESTATICAS_LOG + ESTATICAS
    for c in columnas:
        if c != "y_rezago":
            p[c] = rng.random(len(p))
    for c in CATEGORICAS:
        if c not in p:
            p[c] = "x"
    p["base8"] = 1.0 + rng.random(len(p))
    p["tasa_t1"] = rng.random(len(p))
    p["ratio_t"] = rng.random(len(p))
    p["y_reg"] = np.log1p(p["tasa_t1"] / p["base8"])
    p = p.sort_values(["semana_t1", "mercado", "cod_mpio"]).reset_index(drop=True)
    p["fila"] = np.arange(len(p))
    return p
