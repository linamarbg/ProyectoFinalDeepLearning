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

    def __init__(self, ventana=4, n_din=3, n_est=2):
        super().__init__()
        self.abandono = nn.Dropout(0.2)
        self.capa = nn.Linear(ventana * n_din + n_est, 1)

    def forward(self, lote):
        plano = torch.cat([lote.x.flatten(1), lote.estaticas], dim=1)
        return self.capa(self.abandono(plano)).squeeze(-1)


def _conjunto(n=200, semilla=0, din=None):
    rng = np.random.default_rng(semilla)
    din = rng.random((300, 3), dtype=np.float32) if din is None else din
    indices = rng.integers(-1, 300, size=(n, 4), dtype=np.int32)
    estaticas = rng.random((n, 2), dtype=np.float32)
    y = (din[indices.clip(min=0)].mean(axis=(1, 2)) + 0.1 * estaticas[:, 0]).astype(np.float32)
    return ConjuntoVentanas(din, indices, estaticas, np.zeros((n, 1), dtype=np.int64), y,
                            np.arange(n), np.full(n, np.datetime64("2021-01-04")))


def _cfg(**cambios):
    base = dict(modelo="prueba", semilla=1, pliegue=1, tasa_aprendizaje=0.01, tamano_lote=32,
                max_epocas=6, paciencia=6)
    return ConfigEntrenamiento(**{**base, **cambios})


def _entrenar(cfg, carpeta, **extra):
    fijar_semillas(cfg.semilla)
    modelo = ModeloPrueba()
    tr = _conjunto(semilla=0)
    va = _conjunto(n=60, semilla=1, din=tr.din)
    return modelo, entrenar(modelo, cfg, tr, va, carpeta, "cpu", **extra)


def test_misma_semilla_da_los_mismos_pesos(tmp_path):
    a, _ = _entrenar(_cfg(), tmp_path / "a")
    b, _ = _entrenar(_cfg(), tmp_path / "b")
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_otra_semilla_da_otros_pesos(tmp_path):
    a, _ = _entrenar(_cfg(), tmp_path / "a")
    b, _ = _entrenar(_cfg(semilla=2), tmp_path / "b")
    assert not all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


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

    assert all(torch.equal(x, y) for x, y in zip(seguido.state_dict().values(), retomado.state_dict().values()))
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
    va = TensoresVentanas(_conjunto(n=60, semilla=1, din=_conjunto(semilla=0).din), "cpu")
    pred = predecir(modelo, va)
    assert np.mean(np.abs(pred - va.y.numpy())) == pytest.approx(mejor, rel=1e-5)


def test_perdida_no_finita_detiene_la_corrida(tmp_path):
    class Roto(ModeloPrueba):
        def forward(self, lote):
            return super().forward(lote) * float("nan")

    fijar_semillas(1)
    tr = _conjunto()
    with pytest.raises(RuntimeError):
        entrenar(Roto(), _cfg(), tr, _conjunto(n=60, semilla=1, din=tr.din), tmp_path, "cpu")


def test_el_lote_arma_la_ventana_y_pone_ceros_en_lo_ausente():
    din = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    c = ConjuntoVentanas(din, np.array([[-1, 0, 2]], dtype=np.int32), np.zeros((1, 1), np.float32),
                         np.zeros((1, 1), np.int64), np.zeros(1, np.float32), np.array([0]),
                         np.array([np.datetime64("2021-01-04")]))
    lote = TensoresVentanas(c, "cpu").lote(torch.tensor([0]))
    assert lote.x.squeeze().tolist() == [0.0, 1.0, 3.0]
    assert lote.mascara.squeeze().tolist() == [False, True, True]


def test_predecir_conserva_el_orden():
    c = _conjunto()
    t = TensoresVentanas(c, "cpu")
    fijar_semillas(1)
    m = ModeloPrueba()
    uno_a_uno = np.concatenate([predecir(m, TensoresVentanas(_uno(c, i), "cpu")) for i in range(5)])
    assert np.allclose(predecir(m, t, tamano=64)[:5], uno_a_uno)


def _uno(c, i):
    return ConjuntoVentanas(c.din, c.indices[[i]], c.estaticas[[i]], c.categoricas[[i]], c.y[[i]],
                            c.fila[[i]], c.semana_t1[[i]])


def test_entorno_registra_lo_exigido():
    info = entorno()
    assert {"python", "torch", "gpu", "commit", "sistema"} <= set(info)
    json.dumps(info)


def test_cuenta_parametros():
    assert contar_parametros(nn.Linear(3, 1)) == 4
