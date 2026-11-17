"""El paso que fija la tasa de los modelos publicados corre, retoma y elige bien."""
from types import SimpleNamespace

import pandas as pd

import tasa_publicados as T
from medir_tiempo import conjunto_sintetico

D = {"ventana": 52, "n_canales": 3, "n_covariables": 33, "cardinalidades": [30, 31, 865, 9]}


def _datos():
    return SimpleNamespace(entrenamiento=conjunto_sintetico(300, D["cardinalidades"], 1),
                           parada=conjunto_sintetico(100, D["cardinalidades"], 2), dimensiones=D)


def test_corre_retoma_y_borra_checkpoints(tmp_path):
    t = T.correr(tmp_path, ["dlinear"], [1e-3], datos=_datos(), dispositivo="cpu", max_epocas=2)
    assert len(t) == 1 and t["mae_parada"].notna().all() and t["pliegue"].eq(4).all()
    assert not list((tmp_path / "checkpoints").rglob("*.pt"))
    primera = t["segundos"].iloc[0]
    t2 = T.correr(tmp_path, ["dlinear", "patchtst"], [1e-3, 3e-4], datos=_datos(), dispositivo="cpu", max_epocas=1)
    assert len(t2) == 4
    hecha = t2[(t2["modelo"] == "dlinear") & (t2["tasa_aprendizaje"] == 1e-3)]
    assert hecha["segundos"].iloc[0] == primera           # no la volvió a entrenar


def test_elegir_toma_la_menor_mae_y_en_empate_la_menor_tasa():
    tabla = pd.DataFrame({"modelo": ["a"] * 3 + ["b"] * 3 + ["c"] * 2,
                          "tasa_aprendizaje": [1e-4, 3e-4, 1e-3] * 2 + [1e-4, 3e-4],
                          "mae_parada": [0.30, 0.28, 0.29, 0.27, 0.27, 0.31, 0.1, 0.2]})
    e = T.elegir(tabla).set_index("modelo")["tasa_aprendizaje"]
    assert e["a"] == 3e-4 and e["b"] == 1e-4
    assert "c" not in e.index                             # le falta una tasa: aún no se elige
