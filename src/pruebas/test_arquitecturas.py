"""El espacio de la sección 14 tiene 1.000 arquitecturas y cada familia lo traduce como dice la tabla 14.2."""
import pytest
import torch
from torch import nn

import arquitecturas as A
from pruebas.test_modelos import D, _lote


def test_espacio_tiene_mil_arquitecturas_distintas():
    t = A.enumerar()
    assert len(t) == 1000 and t["arquitectura"].is_unique
    sin_dropout = (t[["b1", "b2", "b3"]].sum(axis=1) == 0).sum()
    assert sin_dropout == 125
    (w, b) = A.REFERENCIA
    assert A.identificador(w, b) in set(t["arquitectura"])


@pytest.mark.parametrize("familia", A.FAMILIAS)
def test_cada_familia_entrega_una_cifra_por_observacion(familia):
    modelo = A.construir(familia, D, (16, 256, 32), (1, 0, 1)).eval()
    assert modelo(_lote()).shape == (5,)


@pytest.mark.parametrize("familia", A.FAMILIAS)
def test_el_dropout_esta_solo_donde_dice_el_patron(familia):
    for patron in [(0, 0, 0), (1, 0, 1), (1, 1, 1)]:
        modelo = A.construir(familia, D, (32, 32, 32), patron)
        tasas = [m.p for m in modelo.modules() if isinstance(m, nn.Dropout) and m.p > 0]
        assert tasas == [A.TASA_DROPOUT] * sum(patron)   # la cabeza no lleva dropout


@pytest.mark.parametrize("familia", A.FAMILIAS)
def test_los_anchos_cambian_las_capas(familia):
    modelo = A.construir(familia, D, (16, 64, 256), (0, 0, 0))
    if familia == "mlp":
        anchos = [m.out_features for m in modelo.cuerpo if isinstance(m, nn.Linear)]
    elif familia == "cnn":
        anchos = [m.out_channels for m in modelo.cuerpo if isinstance(m, nn.Conv1d)]
    else:
        anchos = [c.hidden_size for c in modelo.capas]
    assert anchos == [16, 64, 256]


def test_rechaza_arquitecturas_fuera_del_espacio():
    with pytest.raises(ValueError):
        A.construir("mlp", D, (16, 48, 64), (0, 0, 0))
    with pytest.raises(ValueError):
        A.construir("mlp", D, (16, 64), (0, 0))


def test_la_cnn_sigue_siendo_causal():
    modelo = A.construir("cnn", D, (16, 16, 16), (0, 0, 0)).eval()
    a, b = _lote(), _lote()
    b.x[:, -1, :] += 10.0      # cambiar la última semana no cambia la salida en semanas anteriores
    with torch.no_grad():
        ma = modelo.cuerpo(a.x.transpose(1, 2))
        mb = modelo.cuerpo(b.x.transpose(1, 2))
    assert torch.allclose(ma[:, :, :-1], mb[:, :, :-1])


@pytest.mark.parametrize("familia", A.FAMILIAS_REFERENCIA)
def test_la_referencia_de_los_modelos_sin_diseno_publicado(familia):
    modelo = A.construir(familia, D, *A.REFERENCIA)
    salida = modelo.eval()(_lote())
    assert salida.shape == (5,) and torch.isfinite(salida).all()
    modelo.train()(_lote()).sum().backward()
    assert all(p.grad is not None for n, p in modelo.named_parameters() if not n.startswith("cabeza"))


def test_la_rnn_simple_usa_celdas_de_elman():
    modelo = A.construir("rnn", D, *A.REFERENCIA)
    assert all(isinstance(c, nn.RNN) and c.nonlinearity == "tanh" for c in modelo.capas)
    assert [c.hidden_size for c in modelo.capas] == [64, 64, 64]


def test_la_tcn_es_causal_y_dilata_por_bloque():
    modelo = A.construir("tcn", D, (16, 32, 64), (0, 0, 0)).eval()
    bloques = [m for m in modelo.cuerpo if isinstance(m, A.BloqueTCN)]
    assert [b.cuerpo[1].dilation[0] for b in bloques] == [1, 2, 4]
    assert [b.cuerpo[4].out_channels for b in bloques] == [16, 32, 64]
    a, b = _lote(), _lote()
    b.x[:, :-29, :] += 10.0       # fuera del campo receptivo de 29 semanas: no cambia la salida
    with torch.no_grad():
        assert torch.allclose(modelo(a), modelo(b), atol=1e-5)
        c = _lote()
        c.x[:, -29, :] += 10.0    # dentro del campo receptivo: sí cambia
        assert not torch.allclose(modelo(a), modelo(c))


def test_el_transformer_tiene_tres_capas_y_dropout_segun_el_patron():
    modelo = A.construir("transformer", D, *A.REFERENCIA)
    assert len(modelo.capas) == 3 and modelo.capas[0].atencion.num_heads == A.CABEZAS_TRANSFORMER
    assert [c.abandono.p for c in modelo.capas] == [0.0, A.TASA_DROPOUT, 0.0]
    assert modelo.capas[0].densa[0].out_features == 256
    with pytest.raises(ValueError, match="iguales"):
        A.construir("transformer", D, (16, 64, 256), (0, 0, 0))
