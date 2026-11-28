"""El modelo original: forma, mezcla convexa, supervisión de la compuerta, ablaciones y cota de Lipschitz."""
import math

import pytest
import torch

import modelo_original as O
import modelos as M
import original_e3 as E
from entrenamiento import ConfigEntrenamiento, Lote, entrenar, fijar_semillas
from ventanas import ConjuntoVentanas

D = {"ventana": 52, "n_canales": 3, "n_covariables": 33,
     "cardinalidades": [M.CARDINALIDADES_ENTRENAMIENTO[c] for c in ("mercado", "depto_origen", "cod_mpio", "grupo_dom")]}


def _lote(n: int = 6, semilla: int = 0, y=None) -> Lote:
    g = torch.Generator().manual_seed(semilla)
    cat = torch.stack([torch.randint(0, c, (n,), generator=g) for c in D["cardinalidades"]], dim=1)
    y = torch.rand(n, generator=g) if y is None else y
    return Lote(torch.randn(n, 52, 3, generator=g), torch.randn(n, 33, generator=g), cat, y)


def test_salida_una_cifra_por_observacion_y_mismo_cuerpo_que_la_cnn():
    torch.manual_seed(0)
    m = O.construir_original(D).eval()
    assert m(_lote()).shape == (6,)
    cnn = M.construir("cnn", D, 128, 3, 0.1)
    cuerpo = lambda red: sum(p.numel() for p in red.cuerpo.parameters())  # noqa: E731
    assert cuerpo(m) == cuerpo(cnn)


def test_la_salida_queda_entre_los_dos_expertos():
    torch.manual_seed(1)
    m = O.construir_original(D).eval()
    lote = _lote(64)
    _, g, a, b = m.partes(lote)
    y = m(lote)
    assert torch.all((g > 0) & (g < 1))
    assert torch.all(y >= torch.minimum(a, b) - 1e-6) and torch.all(y <= torch.maximum(a, b) + 1e-6)


def test_perdida_auxiliar_es_la_bce_con_el_umbral_de_interrupcion():
    torch.manual_seed(2)
    m = O.construir_original(D, peso_regimen=0.7).train()
    y = torch.tensor([0.1, 0.3, math.log(1.5) - 1e-4, math.log(1.5), 0.9, 1.2])
    lote = _lote(6, y=y)
    m(lote)
    esperado = 0.7 * torch.nn.functional.binary_cross_entropy_with_logits(
        m._logit, torch.tensor([1.0, 1, 1, 0, 0, 0]))
    assert torch.isclose(m.perdida_auxiliar(lote), esperado)


@pytest.mark.parametrize("kw", [{"peso_regimen": 0.0}, {"compuerta_fija": 0.5}])
def test_las_ablaciones_no_suman_perdida(kw):
    m = O.construir_original(D, **kw).train()
    lote = _lote()
    m(lote)
    assert float(m.perdida_auxiliar(lote)) == 0.0


def test_en_evaluacion_no_queda_logit_guardado():
    m = O.construir_original(D).eval()
    m(_lote())
    assert m._logit is None


def test_compuerta_fija_es_el_promedio_de_los_expertos():
    torch.manual_seed(3)
    m = O.construir_original(D, compuerta_fija=0.5).eval()
    lote = _lote()
    _, _, a, b = m.partes(lote)
    assert torch.allclose(m(lote), 0.5 * (a + b))


def test_el_bucle_suma_la_perdida_auxiliar_solo_al_entrenar(tmp_path):
    n = 64
    g = torch.Generator().manual_seed(4)
    conj = ConjuntoVentanas(
        x=torch.randn(n, 52, 3, generator=g).numpy(), covariables=torch.randn(n, 33, generator=g).numpy(),
        categoricas=torch.zeros(n, 4, dtype=torch.long).numpy(), y=torch.rand(n, generator=g).numpy(),
        fila=torch.arange(n).numpy(), semana_t1=torch.arange(n).numpy())
    cfg = ConfigEntrenamiento(modelo="o", semilla=0, pliegue=1, tasa_aprendizaje=1e-3, tamano_lote=32,
                              max_epocas=1, paciencia=1)
    resultados = {}
    for peso in (0.0, 5.0):
        fijar_semillas(0)
        modelo = O.construir_original(D, abandono=0.0, peso_regimen=peso)
        r = entrenar(modelo, cfg, conj, conj, tmp_path / str(peso), "cpu")
        resultados[peso] = r.curvas[0]
        with torch.no_grad():   # la validación es solo el MAE del pronóstico, sin la BCE
            mae = torch.nn.functional.l1_loss(modelo(Lote(*(torch.from_numpy(v) for v in (
                conj.x, conj.covariables, conj.categoricas, conj.y.astype("float32"))))), torch.from_numpy(conj.y).float())
        assert r.mejor_validacion == pytest.approx(float(mae), rel=1e-5)
    assert resultados[5.0]["perdida_entrenamiento"] > resultados[0.0]["perdida_entrenamiento"]


@pytest.mark.parametrize("kw", [{}, {"compuerta_fija": 0.5}])
def test_la_cota_de_lipschitz_acota_el_cociente_empirico(kw):
    torch.manual_seed(5)
    m = O.construir_original(D, unidades=16, capas=2, **kw).eval()
    n = 512
    g = torch.Generator().manual_seed(6)
    centro = _lote(1, semilla=7)
    a = _lote(n, semilla=8)
    a = Lote(centro.x + 0.3 * torch.randn(n, 52, 3, generator=g),
             centro.covariables + 0.3 * torch.randn(n, 33, generator=g), a.categoricas, a.y)
    b = Lote(a.x + 0.05 * torch.randn(n, 52, 3, generator=g),
             a.covariables + 0.05 * torch.randn(n, 33, generator=g), a.categoricas, a.y)
    radio_x = float(torch.cat([(a.x - centro.x).flatten(1), (b.x - centro.x).flatten(1)]).norm(dim=1).max())
    radio_c = float(torch.cat([a.covariables - centro.covariables,
                               b.covariables - centro.covariables]).norm(dim=1).max())
    cota = O.cota_lipschitz(m, centro, radio_x, radio_c)
    empirico = O.cociente_empirico(m, a, b)
    assert 0 < empirico <= cota.total


def test_lema_de_la_convolucion_causal():
    """‖conv(x) − conv(x')‖ ≤ √k‖W‖₂‖x − x'‖ para la convolución con relleno causal."""
    torch.manual_seed(9)
    conv = torch.nn.Sequential(torch.nn.ConstantPad1d((2, 0), 0.0), torch.nn.Conv1d(3, 8, 3))
    cota = math.sqrt(3) * float(torch.linalg.matrix_norm(conv[1].weight.detach().flatten(1), ord=2))
    x, x2 = torch.randn(200, 3, 52), torch.randn(200, 3, 52)
    with torch.no_grad():
        cociente = (conv(x) - conv(x2)).flatten(1).norm(dim=1) / (x - x2).flatten(1).norm(dim=1)
    assert float(cociente.max()) <= cota + 1e-6


def test_cociente_exige_las_mismas_categorias():
    m = O.construir_original(D).eval()
    with pytest.raises(ValueError):
        O.cociente_empirico(m, _lote(semilla=1), _lote(semilla=2))


def test_variantes_y_eleccion_de_tasa():
    assert E.nombre_corrida("original") == "original" and E.nombre_corrida("fija") == "original_fija"
    with pytest.raises(ValueError):
        E.fabrica("otra")
    import pandas as pd
    t = pd.DataFrame({"tasa_aprendizaje": E.TASAS, "mae_parada": [0.30, 0.28, 0.28]})
    assert E.elegir_tasa(t) == 3e-4
    with pytest.raises(ValueError):
        E.elegir_tasa(t.iloc[:2])


def test_el_desarrollo_no_admite_k4():
    with pytest.raises(ValueError):
        E.desarrollo("x", ["original"], pliegues=[4])
