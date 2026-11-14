"""Los tres modelos tienen la forma, los parámetros y el campo de visión del diseño acordado."""
import numpy as np
import pytest
import torch

import modelos as M
from entrenamiento import Lote

D = {"ventana": 52, "n_canales": 3, "n_covariables": 33,
     "cardinalidades": [M.CARDINALIDADES_ENTRENAMIENTO[c] for c in ("mercado", "depto_origen", "cod_mpio", "grupo_dom")]}
EMBEDDINGS = 15_677   # 33·16 + 31·16 + 913·16 + 9·5

# Parámetros sin embeddings, de la sección 5 del borrador de Camilo (versión 2).
ESPERADOS = [("mlp", 32, 2, 13_761), ("mlp", 64, 2, 23_937), ("mlp", 128, 3, 66_945),
             ("cnn", 32, 2, 13_153), ("cnn", 64, 2, 26_817), ("cnn", 128, 3, 121_857),
             ("lstm", 32, 1, 12_417), ("lstm", 64, 2, 60_673), ("lstm", 128, 2, 214_017)]


def _lote(n: int = 5, semilla: int = 0) -> Lote:
    g = torch.Generator().manual_seed(semilla)
    cat = torch.stack([torch.randint(0, c, (n,), generator=g) for c in D["cardinalidades"]], dim=1)
    return Lote(torch.randn(n, 52, 3, generator=g), torch.randn(n, 33, generator=g), cat, torch.zeros(n))


def test_dimensiones_de_los_embeddings():
    assert M.DIM_EMBEDDING == [16, 16, 16, 5]
    assert M.dimension_embedding(30) == 15   # por eso se fijan con todo el entrenamiento


@pytest.mark.parametrize("nombre,unidades,capas,esperados", ESPERADOS)
def test_parametros_coinciden_con_el_borrador(nombre, unidades, capas, esperados):
    modelo = M.construir(nombre, D, unidades, capas, 0.1)
    assert sum(p.numel() for p in modelo.parameters()) == esperados + EMBEDDINGS


@pytest.mark.parametrize("nombre", ["mlp", "lstm", "cnn"])
def test_salida_tiene_una_cifra_por_observacion(nombre):
    modelo = M.construir(nombre, D, 32, 2, 0.1).eval()
    assert modelo(_lote()).shape == (5,)


@pytest.mark.parametrize("capas,ve", [(2, 5), (3, 7)])
def test_la_cnn_en_la_ultima_semana_ve_solo_el_pasado_reciente(capas, ve):
    modelo = M.construir("cnn", D, 8, capas, 0.0).eval()
    x = torch.randn(1, 52, 3, requires_grad=True)
    modelo.mapas(x)[0, :, -1].sum().backward()
    semanas = np.flatnonzero(x.grad[0].abs().sum(dim=1).numpy() > 0)
    assert semanas.tolist() == list(range(52 - ve, 52))


def test_la_cabeza_usa_el_dropout_del_cuerpo():
    modelo = M.construir("lstm", D, 32, 2, 0.3)
    assert modelo.cuerpo.dropout == 0.3
    assert [m.p for m in modelo.cabeza.modules() if isinstance(m, torch.nn.Dropout)] == [0.3]


def test_una_categoria_nueva_usa_el_cero():
    modelo = M.construir("mlp", D, 32, 2, 0.0).eval()
    lote = _lote()
    nuevo = Lote(lote.x, lote.covariables, torch.zeros_like(lote.categoricas), lote.y)
    assert torch.isfinite(modelo(nuevo)).all()
