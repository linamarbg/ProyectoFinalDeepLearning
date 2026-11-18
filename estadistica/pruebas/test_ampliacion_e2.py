"""Pruebas de estadistica/ampliacion_e2.py.  Ejecutar: python -m pytest estadistica/pruebas -q"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ampliacion_e2 as A  # noqa: E402

RNG = np.random.default_rng(1)


def test_mcs_elimina_modelo_claramente_peor():
    T = 104
    base = RNG.gamma(4, 0.1, T)
    L = pd.DataFrame({"a": base + RNG.normal(0, 0.05, T), "b": base + RNG.normal(0, 0.05, T),
                      "malo": base + 0.5 + RNG.normal(0, 0.05, T)})
    r = A.model_confidence_set(L, alfa=0.10, B=500)
    assert "malo" not in r["conjunto"] and len(r["conjunto"]) >= 1


def test_mcs_conserva_equivalentes():
    T = 104
    base = RNG.gamma(4, 0.1, T)
    L = pd.DataFrame({m: base + RNG.normal(0, 0.05, T) for m in "abc"})
    assert len(A.model_confidence_set(L, alfa=0.10, B=500)["conjunto"]) == 3


def test_mincer_zarnowitz_insesgado_no_rechaza():
    yhat = RNG.normal(0, 1, 400)
    y = yhat + RNG.normal(0, 0.3, 400)
    assert A.mincer_zarnowitz(y, yhat)["p"] > 0.01


def test_mincer_zarnowitz_sesgado_rechaza():
    yhat = RNG.normal(0, 1, 400)
    y = 0.5 + 0.5 * yhat + RNG.normal(0, 0.3, 400)
    assert A.mincer_zarnowitz(y, yhat)["p"] < 0.001


def test_arch_lm_detecta_volatilidad_agrupada():
    e = np.zeros(600)
    sig = np.ones(600)
    for t in range(1, 600):
        sig[t] = np.sqrt(0.2 + 0.7 * e[t - 1] ** 2)
        e[t] = sig[t] * RNG.normal()
    assert A.arch_lm(e)["p_LM"] < 0.01
    assert A.arch_lm(RNG.normal(size=600))["p_LM"] > 0.01


def test_permutacion_bloques_distingue_senal_de_ruido():
    sem = np.repeat(np.arange(52), 10)
    y = np.repeat(np.sin(np.arange(52) / 3), 10) + RNG.normal(0, 0.1, 520)
    assert A.permutacion_bloques(y, y + RNG.normal(0, 0.1, 520), sem, B=200)["p"] < 0.05
    assert A.permutacion_bloques(y, RNG.normal(size=520), sem, B=200)["p"] > 0.01


def test_gamma_y_pareto():
    assert A.distancia_al_techo(0.20, 0.25, 0.30) == 0.5
    df = pd.DataFrame({"mae": [0.27, 0.28, 0.30], "c": [10, 5, 20]})
    assert list(A.frontera_pareto(df, "mae", "c")) == [True, True, False]


def test_kupiec_cobertura_nominal():
    y = RNG.normal(size=2000)
    r = A.cobertura_intervalos(y, y * 0 - 1.645, y * 0 + 1.645, 0.90)
    assert abs(r["cobertura"] - 0.90) < 0.03 and r["p_kupiec"] > 0.01


def test_entropia_permutacion_orden_y_ruido():
    assert A.entropia_permutacion(np.arange(200.0)) < 0.01
    assert A.entropia_permutacion(RNG.normal(size=5000)) > 0.97


def test_iman_davenport_coincide_con_la_formula():
    X = pd.DataFrame(RNG.normal(size=(8, 5)) + np.arange(5) * 0.3)
    r = A.friedman_iman_davenport(X)
    n, k = 8, 5
    ff = (n - 1) * r["chi2"] / (n * (k - 1) - r["chi2"])
    assert np.isclose(r["F"], ff) and r["gl"] == (4, 28)
    assert r["p_F"] <= r["p_chi2"] + 0.05
