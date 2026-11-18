"""Los modelos publicados tienen la forma de sus artículos y la cabeza común del Entregable 1."""
import pytest
import torch

import modelos as M
import modelos_publicados as P
from entrenamiento import Lote

D = {"ventana": 52, "n_canales": 3, "n_covariables": 33,
     "cardinalidades": [M.CARDINALIDADES_ENTRENAMIENTO[c] for c in ("mercado", "depto_origen", "cod_mpio", "grupo_dom")]}
EMBEDDINGS = 15_677


def _cabeza(representacion: int) -> int:
    entrada = representacion + 33 + sum(M.DIM_EMBEDDING)
    return entrada * 64 + 64 + 64 + 1


def _lote(n: int = 5, semilla: int = 0) -> Lote:
    g = torch.Generator().manual_seed(semilla)
    cat = torch.stack([torch.randint(0, c, (n,), generator=g) for c in D["cardinalidades"]], dim=1)
    return Lote(torch.randn(n, 52, 3, generator=g), torch.randn(n, 33, generator=g), cat, torch.zeros(n))


@pytest.mark.parametrize("nombre", sorted(P.PUBLICADOS))
def test_salida_tiene_una_cifra_por_observacion(nombre):
    modelo = P.construir_publicado(nombre, D).eval()
    salida = modelo(_lote())
    assert salida.shape == (5,) and torch.isfinite(salida).all()


def test_parametros_de_dlinear():
    modelo = P.construir_publicado("dlinear", D)
    cuerpo = 2 * (52 + 1)   # dos capas lineales de la ventana al horizonte, compartidas entre canales
    assert sum(p.numel() for p in modelo.parameters()) == cuerpo + _cabeza(3) + EMBEDDINGS


def test_parametros_de_nbeats():
    modelo = P.construir_publicado("nbeats", D)
    entrada = 52 * 3
    bloque = (entrada * 512 + 512) + 3 * (512 * 512 + 512) + (512 * entrada + entrada) + (512 + 1)
    assert len(modelo.bloques) == 30
    assert sum(p.numel() for p in modelo.parameters()) == 30 * bloque + _cabeza(1) + EMBEDDINGS


def test_el_promedio_movil_conserva_el_largo_y_las_constantes():
    x = torch.full((2, 52, 3), 4.0)
    assert torch.allclose(P.PromedioMovil(25)(x), x)
    with pytest.raises(ValueError):
        P.PromedioMovil(24)


def test_dlinear_separa_tendencia_y_estacionalidad():
    modelo = P.construir_publicado("dlinear", D)
    x = torch.randn(4, 52, 3)
    tendencia = modelo.tendencia(x)
    assert tendencia.shape == x.shape
    assert modelo.pronostico(x).shape == (4, 3)


def test_nbeats_resta_el_backcast_entre_bloques():
    """Con un solo bloque de backcast perfecto, el segundo bloque recibe ceros."""
    modelo = P.NBEATS(D, bloques=2, capas=1, unidades=8)
    recibido = []
    modelo.bloques[1].register_forward_hook(lambda m, entrada, salida: recibido.append(entrada[0]))
    x = torch.randn(3, 52, 3)
    original = modelo.bloques[0].forward
    modelo.bloques[0].forward = lambda r: (r, original(r)[1])
    modelo.pronostico(x)
    assert torch.allclose(recibido[0], torch.zeros(3, 156))


@pytest.mark.parametrize("nombre", sorted(P.PUBLICADOS))
def test_el_gradiente_llega_al_cuerpo(nombre):
    modelo = P.construir_publicado(nombre, D)
    modelo(_lote()).sum().backward()
    # El backcast del último bloque de N-BEATS y N-HiTS no alimenta a nadie: es el único sin gradiente.
    ultimo = {"nbeats": P.BLOQUES_NBEATS, "nhits": len(P.POOL_NHITS)}.get(nombre, 0) - 1
    sin_uso = f"bloques.{ultimo}.backcast"
    cuerpo = {n: p for n, p in modelo.named_parameters() if not n.startswith("cabeza")}
    usados = [p for n, p in cuerpo.items() if not n.startswith(sin_uso)]
    assert usados and all(p.grad is not None and p.grad.abs().sum() > 0 for p in usados)
    if nombre in ("nbeats", "nhits"):
        assert all(p.grad is None for n, p in cuerpo.items() if n.startswith(sin_uso))


def test_nombre_desconocido():
    with pytest.raises(ValueError):
        P.construir_publicado("informer", D)


def test_patchtst_corta_seis_parches_de_dieciseis_semanas():
    modelo = P.construir_publicado("patchtst", D)
    x = torch.arange(52.0).reshape(1, 52, 1).repeat(2, 1, 3)
    parches = modelo.parches(x)
    assert parches.shape == (6, 6, 16) and modelo.n_parches == 6
    assert parches[0, 1].tolist() == list(range(8, 24))            # paso de 8 semanas
    assert parches[0, 5].tolist() == list(range(40, 52)) + [51.0] * 4   # relleno con la última semana
    assert len(modelo.capas) == 3 and modelo.capas[0].atencion.num_heads == 16


def test_patchtst_trata_cada_canal_por_separado():
    modelo = P.construir_publicado("patchtst", D).eval()
    x = torch.randn(4, 52, 3)
    otro = x.clone()
    otro[:, :, 2] += 1.0
    a, b = modelo.pronostico(x), modelo.pronostico(otro)
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-6) and not torch.allclose(a[:, 2], b[:, 2])


def test_los_pesos_interpretables_del_tft_suman_uno():
    modelo = P.construir_publicado("tft", D).eval()
    representacion, pesos = modelo.representacion(_lote())
    assert representacion.shape == (5, 160)
    assert pesos["estaticas"].shape == (5, 37) and pesos["canales"].shape == (5, 52, 3)
    assert pesos["atencion"].shape == (5, 52)
    for w in pesos.values():
        assert torch.allclose(w.sum(dim=-1), torch.ones_like(w.sum(dim=-1)), atol=1e-5)


def test_el_estado_inicial_de_la_lstm_del_tft_depende_de_las_estaticas():
    modelo = P.construir_publicado("tft", D).eval()
    lote = _lote()
    otro = Lote(lote.x, lote.covariables + 1.0, lote.categoricas, lote.y)
    assert not torch.allclose(modelo.representacion(lote)[0], modelo.representacion(otro)[0])


def test_la_medicion_de_tiempos_da_una_fila_por_epoca(tmp_path):
    import medir_publicados as MP
    tabla = MP.medir(tmp_path, epocas=2, filas_tr=600, filas_parada=200)
    assert len(tabla) == 2 * len(P.MODELOS_E2)
    assert set(MP.resumir(tabla)["modelo"]) == set(P.MODELOS_E2)
    assert not (tmp_path / "checkpoints" / "tiempos_publicados").exists()


def test_nhits_tiene_tres_bloques_con_pooling_de_ocho_cuatro_y_uno():
    modelo = P.construir_publicado("nhits", D)
    assert [b.pool.kernel_size for b in modelo.bloques] == [8, 4, 1]
    entradas = [b.cuerpo[0].in_features for b in modelo.bloques]
    assert entradas == [3 * 7, 3 * 13, 3 * 52]
    assert all(len([m for m in b.cuerpo if isinstance(m, P.nn.Linear)]) == 2 for b in modelo.bloques)
    assert all(b.cuerpo[0].out_features == 512 for b in modelo.bloques)


def test_nhits_hace_el_pooling_dentro_de_cada_canal():
    """Un pico en un canal no se mezcla con el canal vecino al hacer max pooling."""
    bloque = P.BloqueNHITS(52, 3, 8, 4, 1)
    x = torch.zeros(1, 3, 52)
    x[0, 1, 5] = 9.0
    pooled = bloque.pool(x.flatten(1).view(-1, 3, 52))
    assert pooled[0, 1, 0] == 9.0 and pooled[0, 0].abs().sum() == 0 and pooled[0, 2].abs().sum() == 0


def test_itransformer_usa_un_token_por_canal():
    modelo = P.construir_publicado("itransformer", D).eval()
    assert modelo.embedding.in_features == 52 and modelo.embedding.out_features == 256
    assert len(modelo.capas) == 2 and modelo.capas[0].atencion.num_heads == 8
    assert modelo.pronostico(torch.randn(4, 52, 3)).shape == (4, 3)
    # Sin posición: permutar los canales permuta los pronósticos.
    x = torch.randn(4, 52, 3)
    assert torch.allclose(modelo.pronostico(x)[:, [2, 0, 1]], modelo.pronostico(x[:, :, [2, 0, 1]]), atol=1e-5)


@pytest.mark.parametrize("nombre", P.MODELOS_E2)
def test_construir_e2_cubre_los_diez(nombre):
    salida = P.construir_e2(nombre, D).eval()(_lote())
    assert salida.shape == (5,) and torch.isfinite(salida).all()
    assert len(P.MODELOS_E2) == 10
