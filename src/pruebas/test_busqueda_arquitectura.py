"""La búsqueda en dos fases reparte, retoma y elige como dice la sección 14."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import arquitecturas as A
import busqueda_arquitectura as B
import correr
import datos
from medir_tiempo import conjunto_sintetico


def test_las_partes_cubren_las_mil_sin_repetir():
    todas = A.enumerar()
    partes = [B.repartir(todas, f"{i}/3") for i in (1, 2, 3)]
    juntas = pd.concat(partes)["arquitectura"]
    assert len(juntas) == 1000 and juntas.is_unique


def _fase1(semilla=0):
    t = A.enumerar()
    rng = np.random.default_rng(semilla)
    return t.assign(mae_parada=0.28 + rng.random(len(t)) / 100, parametros=t.w1 + t.w2 + t.w3, semilla=0)


def test_finalistas_son_las_mejores_mas_la_referencia():
    f1 = _fase1()
    f = B.finalistas(f1)
    ref = A.identificador(*A.REFERENCIA)
    mejores = set(f1.nsmallest(20, "mae_parada")["arquitectura"])
    assert mejores <= set(f["arquitectura"]) and ref in set(f["arquitectura"])
    assert len(f) == 21 or (len(f) == 20 and ref in mejores)


def test_elegir_aplica_parsimonia_dentro_de_delta():
    f1 = _fase1()
    filas = []
    for k, arq in enumerate(["w256-256-256_b000", "w016-016-016_b000", "w064-064-064_b010"]):
        w = [int(x) for x in arq[1:12].split("-")]
        for s in B.SEMILLAS_FASE2:
            filas.append({"arquitectura": arq, "semilla": s, "mae_parada": 0.280 + 0.001 * k + 0.0001 * s,
                          "parametros": sum(w), "w1": w[0], "w2": w[1], "w3": w[2], "b1": 0, "b2": int(arq[-2]), "b3": 0})
    r = B.elegir(f1, pd.DataFrame(filas))
    assert r["mejor_por_mae"] == "w256-256-256_b000"
    assert r["ganadora"] == "w016-016-016_b000"          # empate técnico: gana la de menos parámetros
    assert r["n_indistinguibles"] == 3 and r["ancho_en_el_borde"]
    r_estricto = B.elegir(f1, pd.DataFrame(filas), delta=0.0005)
    assert r_estricto["ganadora"] == "w256-256-256_b000"


def test_corre_retoma_y_borra_checkpoints(tmp_path, monkeypatch):
    d = {"ventana": 52, "n_canales": 3, "n_covariables": 33, "cardinalidades": [30, 31, 865, 9]}
    falso = SimpleNamespace(entrenamiento=conjunto_sintetico(300, d["cardinalidades"], 1),
                            parada=conjunto_sintetico(100, d["cardinalidades"], 2), dimensiones=d)
    monkeypatch.setattr(datos, "cargar_panel", lambda: None)
    monkeypatch.setattr(correr, "preparar_pliegue", lambda p, k: falso)
    filas = A.enumerar().iloc[:2]
    t = B._correr("mlp", filas, [0], 1e-3, 2, tmp_path, "fase1", "1/1", dispositivo="cpu")
    assert len(t) == 2 and t["mae_parada"].notna().all()
    assert not list((tmp_path / "checkpoints").rglob("*.pt"))
    t2 = B._correr("mlp", A.enumerar().iloc[:3], [0], 1e-3, 2, tmp_path, "fase1", "1/1", dispositivo="cpu")
    assert len(t2) == 3                                   # solo entrenó la que faltaba
    assert len(B._leer(tmp_path, "mlp", "fase1")) == 3
