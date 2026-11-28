"""Ida y vuelta de `src/exportar.py` con el panel sintético: exportar, cargar y pronosticar igual."""
import json

import numpy as np
import pytest
import torch

from config import CANALES
from entrenamiento import TensoresVentanas, predecir
from exportar import cargar, diferencia_maxima, exportar, transformador_a_dict, transformador_desde_dict
from modelo_original import construir_original
from ventanas import Transformador


@pytest.fixture
def entrenado(panel_sintetico):
    p = panel_sintetico
    filas_tr = np.flatnonzero(p["numero"] < 60)
    t = Transformador().ajustar(p, filas_tr)
    d = {"ventana": 8, "n_canales": len(CANALES), "n_covariables": t.covariables(p.iloc[:1]).shape[1],
         "cardinalidades": t.cardinalidades()}
    torch.manual_seed(0)
    modelo = construir_original(d, unidades=16, capas=2)
    with torch.no_grad():   # pesos que no sean los de la inicialización
        for w in modelo.parameters():
            w.add_(0.01 * torch.randn_like(w))
    return p, t, d, modelo.eval()


def _exportar(entrenado, carpeta):
    p, t, d, modelo = entrenado
    return exportar(modelo, t, d, carpeta, "modelo_original.construir_original",
                    {"unidades": 16, "capas": 2}, {"semilla": 0})


def test_ida_y_vuelta_da_las_mismas_predicciones(entrenado, tmp_path):
    p, t, d, modelo = entrenado
    carpeta = _exportar(entrenado, tmp_path / "a")
    art = cargar(carpeta)
    filas = np.flatnonzero(p["numero"] >= 60)
    c = art.conjunto(p, filas)
    original = predecir(modelo, TensoresVentanas(c, "cpu"))
    np.testing.assert_array_equal(art.predecir(p, filas)["y_pred"].to_numpy(), original.astype(np.float64))
    ref = art.predecir(p, filas)[["fila", "y_pred"]]
    assert diferencia_maxima(art, p, filas, ref) == 0.0
    assert not art.modelo.training


def test_metadata_describe_el_modelo(entrenado, tmp_path):
    m = json.loads((_exportar(entrenado, tmp_path / "a") / "metadata.json").read_text())
    assert m["parametros"] == sum(w.numel() for w in entrenado[3].parameters())
    assert m["salida"]["definicion"] == "log1p(tasa_t1 / base8)"
    assert set(m["sha256"]) == {"pesos.pt", "transformador.json"}
    assert m["semilla"] == 0 and m["entrada"]["ventana"] == 8


def test_transformador_conserva_vocabularios_y_escalas(entrenado):
    p, t, _, _ = entrenado
    u = transformador_desde_dict(json.loads(json.dumps(transformador_a_dict(t))))
    np.testing.assert_array_equal(u.covariables(p), t.covariables(p))
    np.testing.assert_array_equal(u.categoricas(p), t.categoricas(p))


def test_un_archivo_alterado_no_se_carga(entrenado, tmp_path):
    carpeta = _exportar(entrenado, tmp_path / "a")
    with open(carpeta / "pesos.pt", "ab") as f:
        f.write(b"0")
    with pytest.raises(ValueError, match="hash"):
        cargar(carpeta)


def test_no_sobrescribe_un_artefacto(entrenado, tmp_path):
    _exportar(entrenado, tmp_path / "a")
    with pytest.raises(FileExistsError):
        _exportar(entrenado, tmp_path / "a")


def test_rechaza_un_constructor_desconocido(entrenado, tmp_path):
    p, t, d, modelo = entrenado
    with pytest.raises(ValueError, match="Constructor"):
        exportar(modelo, t, d, tmp_path / "a", "os.system", {})
