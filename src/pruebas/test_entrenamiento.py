"""El entrenamiento es repetible, retoma sin diferencias y registra lo que el proyecto necesita."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from entrenamiento import (ConfigEntrenamiento, TensoresVentanas, contar_parametros, entorno, entrenar,
                           fijar_semillas, predecir)
from ventanas import ConjuntoVentanas


class ModeloPrueba(nn.Module):
    """Modelo mínimo de prueba, con dropout para ejercitar el generador aleatorio."""

    def __init__(self, ventana=4, n_canales=3, n_cov=2):
        super().__init__()
        self.abandono = nn.Dropout(0.2)
        self.capa = nn.Linear(ventana * n_canales + n_cov, 1)

    def forward(self, lote):
        plano = torch.cat([lote.x.flatten(1), lote.covariables], dim=1)
        return self.capa(self.abandono(plano)).squeeze(-1)


def _conjunto(n=200, semilla=0):
    rng = np.random.default_rng(semilla)
    x = rng.random((n, 4, 3), dtype=np.float32)
    covariables = rng.random((n, 2), dtype=np.float32)
    y = x.mean(axis=(1, 2)) + 0.1 * covariables[:, 0]
    return ConjuntoVentanas(x, covariables, np.zeros((n, 1), dtype=np.int64), y.astype(np.float64),
                            np.arange(n), np.full(n, np.datetime64("2021-01-04")))


def _cfg(**cambios):
    base = dict(modelo="prueba", semilla=1, pliegue=1, tasa_aprendizaje=0.01, tamano_lote=32,
                max_epocas=6, paciencia=6)
    return ConfigEntrenamiento(**{**base, **cambios})


def _entrenar(cfg, carpeta, **extra):
    fijar_semillas(cfg.semilla)
    modelo = ModeloPrueba()
    return modelo, entrenar(modelo, cfg, _conjunto(semilla=0), _conjunto(n=60, semilla=1), carpeta, "cpu", **extra)


def _iguales(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_misma_semilla_da_los_mismos_pesos(tmp_path):
    a, _ = _entrenar(_cfg(), tmp_path / "a")
    b, _ = _entrenar(_cfg(), tmp_path / "b")
    assert _iguales(a, b)


def test_otra_semilla_da_otros_pesos(tmp_path):
    a, _ = _entrenar(_cfg(), tmp_path / "a")
    b, _ = _entrenar(_cfg(semilla=2), tmp_path / "b")
    assert not _iguales(a, b)


@pytest.mark.parametrize("corte", [1, 3, 5])
def test_retomar_tras_un_corte_da_lo_mismo_que_no_cortar(tmp_path, corte):
    seguido, r_seguido = _entrenar(_cfg(), tmp_path / "seguido")

    class Corte(Exception):
        pass

    def cortar(epoca, fila):
        if epoca == corte:
            raise Corte

    with pytest.raises(Corte):
        _entrenar(_cfg(), tmp_path / "cortado", al_terminar_epoca=cortar)
    # Una sesión nueva: otro estado aleatorio y un modelo recién creado.
    torch.manual_seed(999)
    np.random.seed(999)
    retomado, r_retomado = _entrenar(_cfg(), tmp_path / "cortado")

    assert _iguales(seguido, retomado)
    a = pd.DataFrame(r_seguido.curvas).drop(columns="segundos")
    b = pd.DataFrame(r_retomado.curvas).drop(columns="segundos")
    pd.testing.assert_frame_equal(a, b)
    assert len(r_retomado.sesiones) == 2


def test_retomar_con_otra_configuracion_falla(tmp_path):
    _entrenar(_cfg(), tmp_path)
    with pytest.raises(ValueError):
        _entrenar(_cfg(tasa_aprendizaje=0.5), tmp_path)


def test_corrida_terminada_no_vuelve_a_entrenar(tmp_path):
    _, primero = _entrenar(_cfg(), tmp_path)
    llamadas = []
    _, segundo = _entrenar(_cfg(), tmp_path, al_terminar_epoca=lambda e, f: llamadas.append(e))
    assert llamadas == []
    assert segundo.epocas == primero.epocas


def test_parada_temprana_y_mejores_pesos(tmp_path):
    # Con una tasa enorme la pérdida deja de mejorar pronto.
    modelo, r = _entrenar(_cfg(tasa_aprendizaje=50.0, max_epocas=50, paciencia=2), tmp_path)
    assert r.epocas < 50
    assert r.epocas == r.mejor_epoca + 2
    mejor = min(f["perdida_validacion"] for f in r.curvas)
    assert r.mejor_validacion == mejor
    # El modelo devuelto reproduce la pérdida de su mejor época.
    va = TensoresVentanas(_conjunto(n=60, semilla=1), "cpu")
    pred = predecir(modelo, va)
    assert np.mean(np.abs(pred - va.y.numpy())) == pytest.approx(mejor, rel=1e-5)


@pytest.mark.parametrize("perdida", ["mae", "huber", "mse"])
def test_las_perdidas_admitidas_entrenan(tmp_path, perdida):
    _, r = _entrenar(_cfg(perdida=perdida, max_epocas=2), tmp_path)
    assert r.epocas == 2


def test_perdida_no_finita_detiene_la_corrida(tmp_path):
    class Roto(ModeloPrueba):
        def forward(self, lote):
            return super().forward(lote) * float("nan")

    fijar_semillas(1)
    with pytest.raises(RuntimeError):
        entrenar(Roto(), _cfg(), _conjunto(), _conjunto(n=60, semilla=1), tmp_path, "cpu")


def test_el_lote_toma_las_observaciones_pedidas():
    c = _conjunto()
    lote = TensoresVentanas(c, "cpu").lote(torch.tensor([3, 7]))
    assert np.array_equal(lote.x.numpy(), c.x[[3, 7]])
    assert np.array_equal(lote.covariables.numpy(), c.covariables[[3, 7]])
    assert np.allclose(lote.y.numpy(), c.y[[3, 7]])


def test_predecir_conserva_el_orden():
    c = _conjunto()
    t = TensoresVentanas(c, "cpu")
    fijar_semillas(1)
    m = ModeloPrueba()
    uno_a_uno = np.concatenate([predecir(m, TensoresVentanas(_uno(c, i), "cpu")) for i in range(5)])
    assert np.allclose(predecir(m, t, tamano=64)[:5], uno_a_uno)


def _uno(c, i):
    return ConjuntoVentanas(c.x[[i]], c.covariables[[i]], c.categoricas[[i]], c.y[[i]],
                            c.fila[[i]], c.semana_t1[[i]])


def test_entorno_registra_lo_exigido():
    info = entorno()
    assert {"python", "torch", "gpu", "commit", "sistema"} <= set(info)
    json.dumps(info)


def test_cuenta_parametros():
    assert contar_parametros(nn.Linear(3, 1)) == 4
