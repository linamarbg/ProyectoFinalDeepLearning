"""Pruebas de auditoria/auditar_fuga.py con datos sintéticos.  Ejecutar: python -m pytest auditoria/pruebas -q"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import auditar_fuga as F  # noqa: E402


def _panel(sem_ini, n=30, seed=0):
    r = np.random.default_rng(seed)
    s = pd.date_range(sem_ini, periods=n, freq="W-MON")
    d = pd.DataFrame({"mercado": "m", "cod_mpio": "00001", "semana": s, "semana_t1": s + pd.Timedelta(days=7)})
    for c in list(F.COVARIABLES) + list(F.COVARIABLES_LOG):
        d[c] = r.normal(size=n)
    d["y_reg"] = r.normal(size=n)
    return d


def test_fuga_temporal_detecta_solape_y_embargo_corto():
    tr, te = _panel("2020-01-06"), _panel("2021-06-07")
    assert F.fuga_temporal(tr, te)["ok"]
    assert not F.fuga_temporal(tr, _panel("2020-06-01"))["ok"]            # solape
    assert not F.fuga_temporal(tr, _panel("2020-08-03"), embargo_sem=8)["ok"]  # hueco menor al embargo


def test_duplicados_exactos_detecta_colision():
    tr = _panel("2020-01-06")
    assert F.duplicados_exactos(tr, _panel("2021-06-07"))["ok"]
    assert not F.duplicados_exactos(tr, tr.copy())["ok"]


def test_fuga_por_atributos_marca_variable_que_copia_el_objetivo():
    tr = _panel("2015-01-05", n=400)
    assert F.fuga_por_atributos(tr)["ok"]
    tr["cv8"] = tr["y_reg"] * 2 + 0.01
    r = F.fuga_por_atributos(tr)
    assert not r["ok"] and r["sospechosos"][0][0] == "cv8"


def test_covariables_permitidas_actual_no_incluye_objetivo():
    assert F.covariables_permitidas()["ok"]
