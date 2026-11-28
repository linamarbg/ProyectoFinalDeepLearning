"""Pruebas del dashboard: inferencia ONNX, explicación por oclusión, datos y que las páginas se armen.

Arma un artefacto pequeño con src/exportar.py y src/exportar_onnx.py en una carpeta temporal, así que
necesita el entorno de entrenamiento (torch y onnx). La app en sí no importa torch.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "src"))
pytest.importorskip("onnxruntime")
torch = pytest.importorskip("torch")


@pytest.fixture
def artefactos(tmp_path, monkeypatch):
    from exportar import exportar
    from exportar_onnx import exportar_carpeta
    from modelo_original import construir_original
    from ventanas import Transformador

    sys.path.insert(0, str(RAIZ / "src" / "pruebas"))
    from conftest import panel_sintetico
    p = panel_sintetico.__wrapped__()
    t = Transformador().ajustar(p, np.flatnonzero(p["numero"] < 60))
    d = {"ventana": 8, "n_canales": 3, "n_covariables": t.covariables(p.iloc[:1]).shape[1],
         "cardinalidades": t.cardinalidades()}
    torch.manual_seed(0)
    m = construir_original(d, unidades=8, capas=1).eval()
    exportar(m, t, d, tmp_path / "original_s1", "modelo_original.construir_original",
             {"unidades": 8, "capas": 1}, {"modelo": "original", "semilla": 1})
    exportar_carpeta(tmp_path / "original_s1", calentamiento=1, repeticiones=1)
    from dashboard import inference
    monkeypatch.setattr(inference, "ARTEFACTOS", tmp_path)
    inference._SESIONES.clear()
    return d, m


def _entradas(d, n):
    from exportar_onnx import entradas_sinteticas
    return [v.numpy() for v in entradas_sinteticas(d, n)]


def test_inferencia_onnx_igual_a_pytorch(artefactos):
    from dashboard import inference
    from exportar_onnx import EntradasSeparadas

    d, m = artefactos
    x, c, k = _entradas(d, 5)
    y = inference.predecir("original", x, c, k)
    with torch.no_grad():
        esperado = EntradasSeparadas(m)(*map(torch.from_numpy, (x, c, k))).numpy()
    np.testing.assert_allclose(y, esperado, atol=1e-5)
    assert inference.disponible("original") and not inference.disponible("tft")


def test_un_onnx_alterado_no_se_carga(artefactos):
    from dashboard import inference

    ruta = inference.archivo_onnx("original")
    with open(ruta, "ab") as f:
        f.write(b"0")
    with pytest.raises(ValueError, match="hash"):
        inference.sesion("original")


def test_oclusion_da_un_aporte_por_grupo(artefactos):
    from dashboard import explain

    d, _ = artefactos
    x, c, k = _entradas(d, 1)
    if c.shape[1] < len(explain.NOMBRES):
        pytest.skip("el panel sintético no tiene todas las covariables")
    ap = explain.oclusion("original", x, c, k)
    assert len(ap) == len(explain._grupos(c.shape[1])) + len(explain.TRAMOS)
    assert all(abs(a) >= abs(b) for (_, a), (_, b) in zip(ap, ap[1:]))


def test_las_paginas_se_arman_con_los_datos_del_repositorio():
    import app  # noqa: F401  registra las páginas
    from pages import contexto, eda, modelos
    for pagina in (contexto, eda, modelos):
        assert pagina.layout() is not None
