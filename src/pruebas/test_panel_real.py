"""Pruebas con el panel real. Solo leen hasta el fin del entrenamiento: nunca 2025."""
import numpy as np
import pandas as pd
import pytest

from config import FIN_TRAIN, PANEL, UMBRAL_Y
from correr import preparar_pliegue
from datos import cargar_panel, pliegues_externos, variables_espaciales
from referencias import evaluar_referencias
from ventanas import canales_ventana, indices_temporales

pytestmark = pytest.mark.skipif(not PANEL.exists(), reason="Falta datos/: corre src/descargar_datos.py")

# Filas de cada bloque en el proyecto anterior: (entrenamiento, validación, inicio de validación).
PLIEGUES_ESPERADOS = [
    (233_333, 90_003, "2020-11-02"),
    (323_030, 92_840, "2021-11-01"),
    (416_247, 93_023, "2022-10-31"),
    (508_775, 98_874, "2023-10-30"),
]
VENTANA = 52


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return cargar_panel()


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
    d = preparar_pliegue(panel, pliegue=1)
    tr, pa, va = d.entrenamiento.semana_t1, d.parada.semana_t1, d.validacion.semana_t1
    assert np.timedelta64(pa.min() - tr.max(), "D") == np.timedelta64(9 * 7, "D")
    assert np.timedelta64(va.min() - pa.max(), "D") == np.timedelta64(9 * 7, "D")
    assert len(d.validacion) == 90_003
    assert d.dimensiones["ventana"] == VENTANA
    assert d.dimensiones["n_canales"] == 3
    assert np.isfinite(d.entrenamiento.x).all()
    assert np.isfinite(d.entrenamiento.covariables).all()


def test_las_dos_fuentes_de_la_tasa_coinciden(panel):
    """Donde existen las filas τ y τ-1, `tasa_t` de τ es igual a `tasa_t1` de τ-1."""
    cid, w, pos = indices_temporales(panel)
    siguiente = np.full(len(panel), -1)
    hay = w + 1 < pos.shape[1]
    siguiente[hay] = pos[cid[hay], w[hay] + 1]
    tiene_siguiente = siguiente >= 0
    t1 = panel["tasa_t1"].to_numpy()[tiene_siguiente]
    t = panel["tasa_t"].to_numpy()[siguiente[tiene_siguiente]]
    assert np.allclose(t1, t)


def test_el_ultimo_paso_de_la_ventana_es_t(panel):
    filas = np.arange(0, len(panel), 7)
    x = canales_ventana(panel, filas, 1)
    assert np.allclose(x[:, -1, 0], np.log1p(panel["ratio_t"].to_numpy()[filas]), atol=1e-5)


def test_composicion_de_la_ventana_coincide_con_el_eda(panel):
    """Compara con `faltantes` de eda/resultados/series_resultados.json, calculado por Camilo."""
    x = canales_ventana(panel, np.arange(len(panel)), VENTANA)
    assert x[..., 1].mean() == pytest.approx(0.794, abs=0.001)    # semanas con dato
    assert 1 - x[..., 2].mean() == pytest.approx(0.103, abs=0.001)  # antes de la primera aparición
    assert (x[..., 1].sum(axis=1) == VENTANA).mean() == pytest.approx(0.532, abs=0.001)
    assert (x[..., 1].sum(axis=1) < 26).mean() == pytest.approx(0.193, abs=0.001)


def test_ventanas_reales_contra_un_calculo_directo(panel):
    """Recalcula con un recorrido fila por fila, sin matrices, y compara cada canal."""
    rng = np.random.default_rng(0)
    filas = rng.choice(len(panel), 200, replace=False)
    x = canales_ventana(panel, filas, VENTANA)
    por_corredor = {c: g.set_index("semana") for c, g in panel.groupby(["mercado", "cod_mpio"])}
    inicio_panel = panel["semana"].min()
    for k, fila in enumerate(filas):
        r = panel.iloc[fila]
        g = por_corredor[(r["mercado"], r["cod_mpio"])]
        primera = g.index.min()
        for j in range(VENTANA):
            tau = r["semana"] - pd.Timedelta(weeks=VENTANA - 1 - j)
            previa = tau - pd.Timedelta(weeks=1)
            if tau < inicio_panel:
                tasa = None
            elif tau in g.index:
                tasa = g.loc[tau, "tasa_t"]
            elif previa in g.index:
                tasa = g.loc[previa, "tasa_t1"]
            else:
                tasa = None
            esperado_obs = float(tasa is not None)
            assert x[k, j, 1] == esperado_obs
            assert x[k, j, 2] == float(tau >= primera and tau >= inicio_panel)
            esperado_nivel = 0.0 if tasa is None else np.log1p(tasa / r["base8"])
            assert x[k, j, 0] == pytest.approx(esperado_nivel, abs=1e-5)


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


def test_referencias_coinciden_con_el_eda(panel):
    """En el último bloque, Camilo calculó por su cuenta estos dos valores (series_resultados.json)."""
    t = evaluar_referencias(panel).set_index(["modelo", "pliegue"])
    assert t.loc[("persistencia", "k4"), "mae"] == pytest.approx(0.3457, abs=5e-5)
    assert t.loc[("mediana_entrenamiento", "k4"), "mae"] == pytest.approx(0.3103, abs=5e-5)
