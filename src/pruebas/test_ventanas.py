"""Las ventanas solo ven semanas hasta t, y el escalado sale solo del entrenamiento."""
import numpy as np
import pytest

from config import DINAMICAS, DINAMICAS_LOG
from ventanas import Transformador, agregar_rezago, construir_conjunto, indices_temporales

VENTANA = 5


def _conjunto(p, filas, ventana=VENTANA):
    t = Transformador().ajustar(p, np.arange(len(p)))
    return construir_conjunto(p, filas, t, ventana), t


def _posicion(p, mercado, numero):
    return p.index[(p["mercado"] == mercado) & (p["numero"] == numero)][0]


def test_la_ventana_va_de_la_semana_mas_antigua_a_t(panel_sintetico):
    p = agregar_rezago(panel_sintetico)
    fila = _posicion(p, "A", 30)
    c, _ = _conjunto(p, np.array([fila]))
    assert p["numero"].to_numpy()[c.indices[0]].tolist() == [26, 27, 28, 29, 30]
    assert (p["mercado"].to_numpy()[c.indices[0]] == "A").all()


def test_semana_ausente_queda_marcada(panel_sintetico):
    p = agregar_rezago(panel_sintetico)
    fila = _posicion(p, "B", 13)
    c, _ = _conjunto(p, np.array([fila]))
    # Faltan 10, 11 y 12; existen 9 y 13.
    assert c.indices[0].tolist()[1:4] == [-1, -1, -1]
    assert p["numero"].to_numpy()[c.indices[0][[0, 4]]].tolist() == [9, 13]


def test_al_inicio_de_la_serie_la_historia_queda_incompleta(panel_sintetico):
    p = agregar_rezago(panel_sintetico)
    fila = _posicion(p, "A", 1)
    c, _ = _conjunto(p, np.array([fila]))
    assert c.indices[0].tolist()[:3] == [-1, -1, -1]


def test_alterar_el_futuro_no_cambia_la_ventana(panel_sintetico):
    """Prueba central contra la fuga: cambia todo lo posterior a t y el objetivo de la fila t."""
    p = agregar_rezago(panel_sintetico)
    fila = _posicion(p, "A", 40)
    entrenamiento = np.flatnonzero(p["numero"].to_numpy() <= 40)
    t = Transformador().ajustar(p, entrenamiento)
    antes = construir_conjunto(p, np.array([fila]), t, VENTANA)
    x_antes = antes.din[antes.indices[0]].copy()

    alterado = panel_sintetico.copy()
    futuro = alterado["numero"].to_numpy() > 40
    numericas = [c for c in alterado.select_dtypes("number").columns if c not in ("numero", "fila")]
    alterado.loc[futuro, numericas] = alterado.loc[futuro, numericas] * 1000 + 5
    # También cambia el objetivo de la fila t, que habla de t+1.
    alterado.loc[fila, "y_reg"] = 99.0
    alterado.loc[fila, "tasa_t1"] = 99.0
    alterado = agregar_rezago(alterado)
    despues = construir_conjunto(alterado, np.array([fila]), t, VENTANA)
    assert np.array_equal(x_antes, despues.din[despues.indices[0]])


def test_el_rezago_del_objetivo_es_el_de_la_fila_anterior(panel_sintetico):
    p = agregar_rezago(panel_sintetico)
    a = p[p["mercado"] == "A"].sort_values("numero")
    assert np.isnan(a["y_rezago"].iloc[0])
    assert np.allclose(a["y_rezago"].iloc[1:], a["y_reg"].iloc[:-1])
    # Tras una semana ausente no hay rezago: no se toma una fila de más atrás.
    b = p[p["mercado"] == "B"].set_index("numero")
    assert np.isnan(b.loc[13, "y_rezago"])


def test_el_objetivo_de_la_fila_t_no_entra_en_su_ventana(panel_sintetico):
    p = agregar_rezago(panel_sintetico)
    fila = _posicion(p, "A", 40)
    alterado = p.copy()
    alterado.loc[fila, "y_reg"] = 99.0
    t = Transformador().ajustar(p, np.arange(len(p)))
    assert np.array_equal(t.dinamicas(p)[fila], t.dinamicas(alterado)[fila])


def test_el_escalado_sale_solo_del_entrenamiento(panel_sintetico):
    p = agregar_rezago(panel_sintetico)
    filas = np.flatnonzero(p["numero"].to_numpy() < 50)
    original = Transformador().ajustar(p, filas)
    alterado = p.copy()
    fuera = alterado["numero"].to_numpy() >= 50
    alterado.loc[fuera, "activas8"] = 1e6
    alterado.loc[fuera, "grupo_dom"] = "nuevo"
    otro = Transformador().ajustar(alterado, filas)
    assert np.array_equal(original.media_din, otro.media_din, equal_nan=True)
    assert np.array_equal(original.desvio_din, otro.desvio_din, equal_nan=True)
    assert original.vocabulario == otro.vocabulario


def test_categoria_nueva_recibe_el_cero(panel_sintetico):
    p = agregar_rezago(panel_sintetico)
    a = np.flatnonzero(p["mercado"].to_numpy() == "A")
    t = Transformador().ajustar(p, a)
    cod = t.categoricas(p[p["mercado"] == "B"])
    assert (cod[:, 0] == 0).all()
    assert t.cardinalidades()[0] == 2


def test_faltantes_quedan_en_cero_tras_escalar(panel_sintetico):
    p = agregar_rezago(panel_sintetico)
    t = Transformador().ajustar(p, np.arange(len(p)))
    din = t.dinamicas(p)
    assert np.isfinite(din).all()
    col = len(DINAMICAS_LOG) + DINAMICAS.index("y_rezago")
    assert (din[p["y_rezago"].isna().to_numpy(), col] == 0).all()


def test_rechaza_filas_duplicadas(panel_sintetico):
    p = panel_sintetico
    duplicado = p.iloc[[0, 0, 1]].reset_index(drop=True)
    with pytest.raises(ValueError):
        indices_temporales(duplicado)
