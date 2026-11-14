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

from config import CATEGORICAS, COVARIABLES, COVARIABLES_LOG  # noqa: E402


@pytest.fixture
def panel_sintetico() -> pd.DataFrame:
    """Tres corredores por 80 semanas. `numero` es la semana, y la tasa de c en τ es coherente entre
    filas: `tasa_t` de τ es igual a `tasa_t1` de τ-1.

    * A tiene todas las semanas.
    * A B le faltan las filas de las semanas 10 a 12 y 60.
    * C aparece en la semana 20.
    """
    rng = np.random.default_rng(7)
    semanas = pd.date_range("2020-01-06", periods=80, freq="W-MON")
    filas = []
    for mercado, mpio, ausentes in [("A", "00001", set()), ("B", "00002", {10, 11, 12, 60}),
                                    ("C", "00003", set(range(20)))]:
        tasas = rng.random(81) * 100
        for i, s in enumerate(semanas):
            if i not in ausentes:
                filas.append({"mercado": mercado, "cod_mpio": mpio, "semana": s, "numero": i,
                              "tasa_t": tasas[i], "tasa_t1": tasas[i + 1]})
    p = pd.DataFrame(filas)
    p["semana_t1"] = p["semana"] + pd.Timedelta(days=7)
    for c in COVARIABLES_LOG + COVARIABLES:
        p[c] = rng.random(len(p))
    for c in CATEGORICAS:
        if c not in p:
            p[c] = "x"
    p["base8"] = 1.0 + rng.random(len(p)) * 50
    p["ratio_t"] = p["tasa_t"] / p["base8"]
    p["y_reg"] = np.log1p(p["tasa_t1"] / p["base8"])
    p = p.sort_values(["semana_t1", "mercado", "cod_mpio"]).reset_index(drop=True)
    p["fila"] = np.arange(len(p))
    return p
