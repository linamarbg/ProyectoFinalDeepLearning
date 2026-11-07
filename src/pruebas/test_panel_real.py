"""Pruebas con el panel real. Solo leen hasta el fin del entrenamiento: nunca 2025."""
import numpy as np
import pandas as pd
import pytest

from config import FIN_TRAIN, PANEL, UMBRAL_Y
from correr import preparar_pliegue
from datos import cargar_panel, pliegues_externos, variables_espaciales
from referencias import evaluar_referencias
from ventanas import agregar_rezago

pytestmark = pytest.mark.skipif(not PANEL.exists(), reason="Falta datos/: corre src/descargar_datos.py")

# Filas de cada bloque en el proyecto anterior: (entrenamiento, validación, inicio de validación).
PLIEGUES_ESPERADOS = [
    (233_333, 90_003, "2020-11-02"),
    (323_030, 92_840, "2021-11-01"),
    (416_247, 93_023, "2022-10-31"),
    (508_775, 98_874, "2023-10-30"),
]


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return agregar_rezago(cargar_panel())


def test_no_carga_nada_despues_del_entrenamiento(panel):
    assert len(panel) == 622_244
    assert panel["semana_t1"].max() == FIN_TRAIN


def test_clave_de_corredor_no_se_repite(panel):
    assert not panel.duplicated(["mercado", "cod_mpio", "semana"]).any()
    assert ((panel["semana_t1"] - panel["semana"]).dt.days == 7).all()


def test_fila_identifica_cada_observacion(panel):
    assert np.array_equal(panel["fila"].to_numpy(), np.arange(len(panel)))


def test_la_interrupcion_es_y_menor_que_el_umbral(panel):
    assert ((panel["y_reg"] < UMBRAL_Y).astype(int) == panel["interrupcion_t1"]).all()


def test_pliegues_iguales_al_proyecto_anterior_y_con_hueco(panel):
    pliegues = pliegues_externos(panel)
    assert len(pliegues) == len(PLIEGUES_ESPERADOS)
    for (tr, va), (n_tr, n_va, inicio) in zip(pliegues, PLIEGUES_ESPERADOS):
        assert (len(tr), len(va)) == (n_tr, n_va)
        semanas_tr, semanas_va = panel["semana_t1"].iloc[tr], panel["semana_t1"].iloc[va]
        assert semanas_va.min() == pd.Timestamp(inicio)
        assert semanas_va.nunique() == 52
        # 8 semanas de hueco: la primera de validación está 9 después de la última de entrenamiento.
        assert (semanas_va.min() - semanas_tr.max()).days == 9 * 7


def test_variables_espaciales_no_miran_el_futuro(panel):
    corte = pd.Timestamp("2023-06-05")
    recortado = panel[panel["semana_t1"] <= corte]
    col = ["frac_caida_mpio_t", "frac_caida_vec_t", "tasa_int_vec26", "tasa_int_mpio26"]
    a = variables_espaciales(recortado)
    pd.testing.assert_frame_equal(a[col], panel.loc[recortado.index, col])


def test_conjuntos_del_pliegue_estan_en_orden_y_con_hueco(panel):
    d = preparar_pliegue(panel, pliegue=1, ventana=26)
    tr, pa, va = d.entrenamiento.semana_t1, d.parada.semana_t1, d.validacion.semana_t1
    assert np.timedelta64(pa.min() - tr.max(), "D") == np.timedelta64(9 * 7, "D")
    assert np.timedelta64(va.min() - pa.max(), "D") == np.timedelta64(9 * 7, "D")
    assert len(d.validacion) == 90_003
    assert d.dimensiones["ventana"] == 26
    assert np.isfinite(d.entrenamiento.din).all()


def test_tabla_de_referencias(panel):
    t = evaluar_referencias(panel).set_index(["modelo", "pliegue"])
    tr, va = pliegues_externos(panel)[0]
    y = panel["y_reg"].to_numpy()
    # La mediana sale del entrenamiento del bloque, no de su validación.
    esperado = np.abs(y[va] - np.median(y[tr])).mean()
    assert t.loc[("mediana_entrenamiento", "k1"), "mae"] == pytest.approx(esperado)
    assert t.loc[("persistencia", "todos"), "filas"] == 374_740
    assert t.loc[("persistencia", "todos"), "cobertura"] == 1.0
    assert t.loc[("ingenuo_estacional", "todos"), "filas"] == 374_740
    assert t.loc[("ingenuo_estacional", "todos"), "cobertura"] < 1.0


def test_ninguna_ventana_real_pasa_de_su_semana(panel):
    """Cada posición de la ventana es del mismo corredor y exactamente la semana esperada."""
    d = preparar_pliegue(panel, pliegue=4, ventana=26)
    v = d.validacion
    rng = np.random.default_rng(0)
    muestra = rng.choice(len(v), 5_000, replace=False)
    semana = panel["semana"].to_numpy()
    mercado = panel["mercado"].to_numpy()
    mpio = panel["cod_mpio"].to_numpy()
    filas = v.fila[muestra]
    for i, fila in zip(muestra, filas):
        ind = v.indices[i]
        hay = ind >= 0
        assert ind[-1] == fila                      # la última posición es la propia fila t
        esperadas = semana[fila] - np.arange(25, -1, -1) * np.timedelta64(7, "D")
        assert (semana[ind[hay]] == esperadas[hay]).all()
        assert (mercado[ind[hay]] == mercado[fila]).all()
        assert (mpio[ind[hay]] == mpio[fila]).all()
