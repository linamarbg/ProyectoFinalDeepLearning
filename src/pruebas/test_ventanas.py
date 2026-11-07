"""Las ventanas solo ven semanas hasta t, y las covariables se ajustan solo con el entrenamiento."""
import numpy as np
import pytest

from config import CON_INDICADOR, COVARIABLES, COVARIABLES_LOG
from ventanas import Transformador, canales_ventana, indices_temporales

VENTANA = 5
NIVEL, OBSERVADO, INICIADO = 0, 1, 2


def _posicion(p, mercado, numero):
    return p.index[(p["mercado"] == mercado) & (p["numero"] == numero)][0]


def _tasas_por_numero(p, mercado):
    a = p[p["mercado"] == mercado].set_index("numero")
    return a["tasa_t"].to_dict()


def test_el_ultimo_paso_es_t(panel_sintetico):
    p = panel_sintetico
    x = canales_ventana(p, np.arange(len(p)), VENTANA)
    assert np.allclose(x[:, -1, NIVEL], np.log1p(p["ratio_t"]))
    assert (x[:, -1, OBSERVADO] == 1).all()
    assert (x[:, -1, INICIADO] == 1).all()


def test_el_nivel_va_en_orden_y_usa_la_base_de_la_fila(panel_sintetico):
    p = panel_sintetico
    fila = _posicion(p, "A", 30)
    x = canales_ventana(p, np.array([fila]), VENTANA)[0]
    tasas = _tasas_por_numero(p, "A")
    esperado = [np.log1p(tasas[n] / p.loc[fila, "base8"]) for n in [26, 27, 28, 29, 30]]
    assert np.allclose(x[:, NIVEL], esperado)


def test_semana_sin_fila_se_recupera_con_la_fila_anterior(panel_sintetico):
    """A B le faltan las filas 10 a 12. La fila 9 trae `tasa_t1` de la semana 10; 11 y 12 no tienen dato."""
    p = panel_sintetico
    fila_13, fila_9 = _posicion(p, "B", 13), _posicion(p, "B", 9)
    x = canales_ventana(p, np.array([fila_13]), VENTANA)[0]     # semanas 9 a 13
    assert x[:, OBSERVADO].tolist() == [1, 1, 0, 0, 1]
    assert x[:, INICIADO].tolist() == [1, 1, 1, 1, 1]
    esperado = np.log1p(p.loc[fila_9, "tasa_t1"] / p.loc[fila_13, "base8"])
    assert x[1, NIVEL] == pytest.approx(esperado)
    assert x[2, NIVEL] == 0 and x[3, NIVEL] == 0


def test_semana_antes_de_la_primera_aparicion(panel_sintetico):
    p = panel_sintetico
    fila = _posicion(p, "C", 21)
    x = canales_ventana(p, np.array([fila]), VENTANA)[0]        # semanas 17 a 21
    assert x[:, INICIADO].tolist() == [0, 0, 0, 1, 1]
    assert x[:, OBSERVADO].tolist() == [0, 0, 0, 1, 1]
    assert (x[:3, NIVEL] == 0).all()


def test_semana_antes_del_inicio_del_panel(panel_sintetico):
    p = panel_sintetico
    fila = _posicion(p, "A", 1)
    x = canales_ventana(p, np.array([fila]), VENTANA)[0]        # semanas -3 a 1
    assert x[:, INICIADO].tolist() == [0, 0, 0, 1, 1]
    assert x[:, OBSERVADO].tolist() == [0, 0, 0, 1, 1]


def test_alterar_el_futuro_no_cambia_nada_de_la_fila(panel_sintetico):
    """Prueba central contra la fuga: cambia todo lo posterior a t y el objetivo de la propia fila."""
    p = panel_sintetico
    fila = _posicion(p, "A", 40)
    entrenamiento = np.flatnonzero(p["numero"].to_numpy() <= 40)
    t = Transformador().ajustar(p, entrenamiento)
    x_antes = canales_ventana(p, np.array([fila]), VENTANA)
    cov_antes = t.covariables(p.iloc[[fila]])

    alterado = p.copy()
    futuro = alterado["numero"].to_numpy() > 40
    numericas = [c for c in alterado.select_dtypes("number").columns if c not in ("numero", "fila")]
    alterado.loc[futuro, numericas] = alterado.loc[futuro, numericas] * 1000 + 5
    # El objetivo de la fila t habla de t+1 y no puede entrar.
    alterado.loc[fila, ["tasa_t1", "y_reg"]] = 99.0

    assert np.array_equal(x_antes, canales_ventana(alterado, np.array([fila]), VENTANA))
    assert np.array_equal(cov_antes, t.covariables(alterado.iloc[[fila]]))


def test_quitar_las_filas_futuras_no_cambia_la_ventana(panel_sintetico):
    """Una ventana no puede depender de que existan filas posteriores a t."""
    p = panel_sintetico
    fila = _posicion(p, "B", 40)
    completa = canales_ventana(p, np.array([fila]), VENTANA)
    recortado = p[p["numero"] <= 40].reset_index(drop=True)
    nueva = recortado.index[(recortado["mercado"] == "B") & (recortado["numero"] == 40)][0]
    assert np.array_equal(completa, canales_ventana(recortado, np.array([nueva]), VENTANA))


def test_el_ajuste_sale_solo_del_entrenamiento(panel_sintetico):
    p = panel_sintetico
    filas = np.flatnonzero(p["numero"].to_numpy() < 50)
    original = Transformador().ajustar(p, filas)
    alterado = p.copy()
    fuera = alterado["numero"].to_numpy() >= 50
    alterado.loc[fuera, "activas8"] = 1e6
    alterado.loc[fuera, "grupo_dom"] = "nuevo"
    otro = Transformador().ajustar(alterado, filas)
    assert np.array_equal(original.mediana, otro.mediana)
    assert np.array_equal(original.media, otro.media)
    assert np.array_equal(original.desvio, otro.desvio)
    assert original.vocabulario == otro.vocabulario


def test_faltante_se_imputa_con_la_mediana_y_lleva_indicador(panel_sintetico):
    p = panel_sintetico.copy()
    columna = "frac_caida_mpio_t"
    p.loc[p.index[:30], columna] = np.nan
    t = Transformador().ajustar(p, np.arange(len(p)))
    cov = t.covariables(p)
    assert np.isfinite(cov).all()

    pos = len(COVARIABLES_LOG) + COVARIABLES.index(columna)
    esperado = (np.nanmedian(p[columna]) - t.media[pos]) / t.desvio[pos]
    assert np.allclose(cov[:30, pos], esperado)

    indicador = cov[:, len(COVARIABLES_LOG) + len(COVARIABLES) + CON_INDICADOR.index(columna)]
    assert indicador.tolist() == p[columna].isna().astype(float).tolist()


def test_ninguna_columna_prohibida_es_entrada():
    prohibidas = {"tasa_t1", "ratio_t1", "interrupcion_t1", "y_reg", "fila", "anio_t1", "mes_t1",
                  "antig_sem", "semana", "semana_t1"}
    assert not prohibidas & set(COVARIABLES_LOG + COVARIABLES + CON_INDICADOR)
    assert set(CON_INDICADOR) <= set(COVARIABLES_LOG + COVARIABLES)


def test_categoria_nueva_recibe_el_cero(panel_sintetico):
    p = panel_sintetico
    a = np.flatnonzero(p["mercado"].to_numpy() == "A")
    t = Transformador().ajustar(p, a)
    cod = t.categoricas(p[p["mercado"] == "B"])
    assert (cod[:, 0] == 0).all()
    assert t.cardinalidades()[0] == 2


def test_rechaza_filas_duplicadas(panel_sintetico):
    p = panel_sintetico
    duplicado = p.iloc[[0, 0, 1]].reset_index(drop=True)
    with pytest.raises(ValueError):
        indices_temporales(duplicado)
