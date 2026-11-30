"""Exportación a ONNX, verificación con ONNX Runtime, FLOPs y latencia, con un modelo pequeño."""
import json

import numpy as np
import pytest
import torch
from torch import nn

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from config import CANALES  # noqa: E402
from exportar import exportar  # noqa: E402
from exportar_onnx import exportar_carpeta, flops_por_observacion  # noqa: E402
from modelo_original import construir_original  # noqa: E402
from ventanas import Transformador  # noqa: E402


@pytest.fixture
def carpeta(panel_sintetico, tmp_path):
    p = panel_sintetico
    t = Transformador().ajustar(p, np.flatnonzero(p["numero"] < 60))
    d = {"ventana": 8, "n_canales": len(CANALES), "n_covariables": t.covariables(p.iloc[:1]).shape[1],
         "cardinalidades": t.cardinalidades()}
    torch.manual_seed(0)
    modelo = construir_original(d, unidades=16, capas=2).eval()
    return exportar(modelo, t, d, tmp_path / "a", "modelo_original.construir_original",
                    {"unidades": 16, "capas": 2}, {"corrida": "prueba"})


def test_onnx_coincide_con_pytorch_y_queda_en_metadata(carpeta):
    info = exportar_carpeta(carpeta, calentamiento=1, repeticiones=3)
    assert info["verificacion"]["diferencia_maxima_y"] <= info["verificacion"]["tolerancia"]
    meta = json.loads((carpeta / "metadata.json").read_text())
    assert meta["onnx"]["sha256"] == info["sha256"]
    # Es una diferencia de RSS pico; con un modelo de prueba tan chico puede quedar en 0 en Linux.
    assert info["memoria_pico_mb_lote_512"] >= 0
    assert not (carpeta / "modelo.onnx.data").exists()
    assert {(f["motor"], f["lote"]) for f in info["latencia_cpu_un_hilo"]} == {
        ("pytorch", 1), ("onnxruntime", 1), ("pytorch", 512), ("onnxruntime", 512)}
    props = {p.key: p.value for p in onnx.load(str(carpeta / "modelo.onnx")).metadata_props}
    assert props["pesos_sha256"] == meta["sha256"]["pesos.pt"]
    assert props["objetivo"] == "log1p(tasa_t1 / base8)"


def test_el_onnx_acepta_cualquier_tamano_de_lote(carpeta):
    import onnxruntime as ort
    from exportar_onnx import entradas_sinteticas

    exportar_carpeta(carpeta, calentamiento=1, repeticiones=1)
    d = json.loads((carpeta / "metadata.json").read_text())["dimensiones"]
    s = ort.InferenceSession(str(carpeta / "modelo.onnx"), providers=["CPUExecutionProvider"])
    for n in (1, 3, 1000):
        x, c, k = entradas_sinteticas(d, n)
        y = s.run(None, {"x": x.numpy(), "covariables": c.numpy(), "categoricas": k.numpy()})[0]
        assert y.shape == (n,)


def test_flops_coinciden_con_la_cuenta_a_mano(carpeta):
    from exportar import cargar

    art = cargar(carpeta)
    d = art.metadata["dimensiones"]
    esperado = 0
    for m in art.modelo.modules():
        if isinstance(m, nn.Conv1d):   # salida de largo `ventana` por el relleno causal
            esperado += 2 * m.in_channels * m.out_channels * m.kernel_size[0] * d["ventana"]
        elif isinstance(m, nn.Linear):
            esperado += 2 * m.in_features * m.out_features
    assert flops_por_observacion(art.modelo, d) == esperado
