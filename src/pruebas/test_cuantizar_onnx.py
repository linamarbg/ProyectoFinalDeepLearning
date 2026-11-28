"""Prueba de equivalencia TOST de src/cuantizar_onnx.py."""
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from cuantizar_onnx import tost  # noqa: E402


def test_tost_declara_equivalencia_solo_dentro_del_margen():
    rng = np.random.default_rng(0)
    assert tost(rng.normal(0.0, 1e-4, 52), delta=0.0032)["equivalente"]
    assert not tost(rng.normal(0.005, 1e-4, 52), delta=0.0032)["equivalente"]
    assert not tost(rng.normal(0.0, 0.05, 52), delta=0.0032)["equivalente"]   # demasiado ruido


def test_tost_con_diferencias_constantes():
    assert tost(np.zeros(10))["equivalente"] and not tost(np.full(10, 0.01))["equivalente"]
