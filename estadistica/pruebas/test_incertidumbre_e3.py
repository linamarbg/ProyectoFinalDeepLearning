"""Pruebas de estadistica/incertidumbre_e3.py con casos de solución conocida."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import incertidumbre_e3 as I  # noqa: E402

RNG = np.random.default_rng(0)


def _serie(semanas=52, por_semana=200, escala=None):
    semana = np.repeat(np.arange(semanas), por_semana)
    e = escala if escala is not None else np.ones(semanas)
    y = RNG.normal(size=len(semana)) * np.repeat(e, por_semana)
    return semana, y, np.zeros_like(y)


def test_cuantil_conformal_con_la_correccion_finita():
    r = np.arange(1, 11, dtype=float)                   # 1..10
    assert I.cuantil_conformal(r, 0.2) == 9.0           # ⌈11·0,8⌉ = 9
    assert I.cuantil_conformal(r, 0.05) == np.inf       # ⌈11·0,95⌉ = 11 > 10
    assert I.cuantil_conformal(np.array([]), 0.1) == np.inf


def test_conformal_es_causal_y_cubre_lo_nominal():
    semana, y, pred = _serie()
    t = I.conformal_en_linea(semana, y, pred, alfa=0.1)
    # cambiar el futuro no cambia el intervalo de una semana pasada
    y2 = y.copy()
    y2[semana == 51] *= 100
    t2 = I.conformal_en_linea(semana, y2, pred, alfa=0.1)
    assert np.array_equal(t["q"][t["semana"] < 51], t2["q"][t2["semana"] < 51])
    r = I.resumen_cobertura(t)
    assert r["filas"] == (52 - I.SEMANAS_ARRANQUE) * 200
    assert abs(r["cobertura_total"] - 0.9) < 0.02


def test_la_adaptativa_corrige_un_cambio_de_escala():
    escala = np.r_[np.ones(20), 3 * np.ones(32)]        # la varianza se triplica en la semana 20
    semana, y, pred = _serie(escala=escala)
    fija = I.resumen_cobertura(I.conformal_en_linea(semana, y, pred, alfa=0.1))
    adapt = I.resumen_cobertura(I.conformal_en_linea(semana, y, pred, alfa=0.1, adaptativa=True, gamma=0.05))
    assert adapt["cobertura_total"] > fija["cobertura_total"]
    assert abs(adapt["cobertura_total"] - 0.9) < abs(fija["cobertura_total"] - 0.9)


def test_cobertura_por_regimen():
    t = pd.DataFrame({"y": [0.0, 0.1, 1.0, 1.0], "q": [1.0] * 4, "cubre": [True, False, True, True],
                      "evaluada": [True] * 4})
    r = I.resumen_cobertura(t)
    assert r["cobertura_interrupcion"] == 0.5 and r["cobertura_resto"] == 1.0 and r["ancho_total"] == 2.0


def test_ece_y_brier_con_probabilidades_conocidas():
    p = np.r_[np.full(100, 0.2), np.full(100, 0.8)]
    y = np.r_[np.r_[np.ones(20), np.zeros(80)], np.r_[np.ones(80), np.zeros(20)]]
    assert I.ece(p, y) == pytest.approx(0.0)
    assert I.ece(np.full(200, 0.5), y) == pytest.approx(0.0)   # frecuencia global 0,5
    assert I.ece(np.r_[np.full(100, 0.4), np.full(100, 0.6)], y) == pytest.approx(0.2)
    assert I.brier(p, y) == pytest.approx(0.16)


def test_la_temperatura_recupera_la_que_genero_los_datos():
    z = RNG.normal(scale=3, size=20000)
    y = (RNG.random(len(z)) < 1 / (1 + np.exp(-z / 2.0))).astype(float)   # T verdadera = 2
    assert I.ajustar_temperatura(z, y) == pytest.approx(2.0, rel=0.08)


def test_frente_de_pareto():
    t = pd.DataFrame({"mae": [1.0, 2.0, 1.5, 1.0], "costo": [3.0, 1.0, 2.0, 4.0]})
    assert I.frente_pareto(t, "mae", "costo").tolist() == [True, True, True, False]
