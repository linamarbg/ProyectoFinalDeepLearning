"""Las referencias y las métricas hacen lo que dicen, sin mirar el futuro."""
import numpy as np
import pandas as pd

from config import UMBRAL_Y
from metricas import auc_interrupcion, evaluar, mae, rmse
from referencias import ingenuo_estacional, persistencia, variabilidad_semanal
from salidas import COLUMNAS_PREDICCION, actualizar_csv, guardar_predicciones


def test_persistencia_repite_la_tasa_de_t(panel_sintetico):
    p = panel_sintetico
    assert np.allclose(persistencia(p), np.log1p(p["ratio_t"]))


def test_ingenuo_estacional_usa_la_fila_de_hace_52_semanas(panel_sintetico):
    p = panel_sintetico
    pred, hay = ingenuo_estacional(p)
    a = p.assign(pred=pred, hay=hay)
    a = a[a["mercado"] == "A"].set_index("numero")
    assert a.loc[60, "pred"] == a.loc[8, "y_reg"]
    assert a.loc[60, "hay"]


def test_ingenuo_estacional_usa_persistencia_si_no_hay_dato(panel_sintetico):
    p = panel_sintetico
    pred, hay = ingenuo_estacional(p)
    pers = persistencia(p)
    sin_dato = p["numero"].to_numpy() < 52
    assert not hay[sin_dato].any()
    assert np.array_equal(pred[sin_dato], pers[sin_dato])
    # Al corredor B le faltan las semanas 10 a 12: la semana 62 no tiene dato de hace 52.
    b = p[(p["mercado"] == "B") & (p["numero"] == 62)].index[0]
    assert not hay[b]
    assert pred[b] == pers[b]


def test_ingenuo_estacional_no_ve_el_futuro(panel_sintetico):
    p = panel_sintetico
    fila = p[(p["mercado"] == "A") & (p["numero"] == 60)].index[0]
    antes = ingenuo_estacional(p)[0][fila]
    alterado = p.copy()
    futuro = alterado["numero"].to_numpy() >= 60
    alterado.loc[futuro, "y_reg"] = 99.0
    assert ingenuo_estacional(alterado)[0][fila] == antes


def test_metricas_con_valores_conocidos():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    pred = np.array([1.0, 1.0, 2.0, 1.0])
    assert mae(y, pred) == 0.75
    assert rmse(y, pred) == np.sqrt(5 / 4)
    assert evaluar(y, pred, escala=0.5)["mase"] == 1.5


def test_auc_trata_el_pronostico_bajo_como_mayor_riesgo():
    y = np.array([0.1, 0.2, 1.0, 2.0])       # los dos primeros son interrupciones
    assert (y < UMBRAL_Y).tolist() == [True, True, False, False]
    assert auc_interrupcion(y, y) == 1.0
    assert auc_interrupcion(y, -y) == 0.0


def test_predicciones_cumplen_el_formato_y_no_duplican(tmp_path):
    fechas = pd.to_datetime(["2021-01-04", "2021-01-11"]).to_numpy()
    ruta = guardar_predicciones("m", 3, np.array([5, 6]), fechas, np.array([1.0, 2.0]),
                                np.array([1.5, 2.5]), tmp_path)
    assert ruta.name == "m_s3.parquet"
    assert pd.read_parquet(ruta).columns.tolist() == COLUMNAS_PREDICCION
    # Otro bloque se agrega, y repetir una fila la reemplaza.
    guardar_predicciones("m", 3, np.array([6, 7]), fechas, np.array([2.0, 3.0]),
                         np.array([9.0, 3.5]), tmp_path)
    t = pd.read_parquet(ruta)
    assert t["fila"].tolist() == [5, 6, 7]
    assert t.loc[t["fila"] == 6, "y_pred"].item() == 9.0


def test_csv_reemplaza_por_clave(tmp_path):
    ruta = tmp_path / "x.csv"
    actualizar_csv(ruta, pd.DataFrame([{"corrida": "a", "mae": 1.0}]), ["corrida"])
    actualizar_csv(ruta, pd.DataFrame([{"corrida": "a", "mae": 2.0}, {"corrida": "b", "mae": 3.0}]), ["corrida"])
    t = pd.read_csv(ruta)
    assert t.set_index("corrida")["mae"].to_dict() == {"a": 2.0, "b": 3.0}


def test_variabilidad_semanal_con_valores_conocidos():
    semanas = np.repeat(pd.date_range("2021-01-04", periods=4, freq="7D").to_numpy(), 2)
    real = np.zeros(8)
    # MAE semanal de a: 1, 2, 3, 4. El de b siempre es 1, así que la diferencia es 0, 1, 2, 3.
    a = pd.DataFrame({"semana_t1": semanas, "y_real": real, "y_pred": np.repeat([1.0, 2.0, 3.0, 4.0], 2)})
    b = pd.DataFrame({"semana_t1": semanas, "y_real": real, "y_pred": np.array([0.5, 1.5] * 4)})
    fila = variabilidad_semanal({"a": a, "b": b}, semanas_prueba=4).iloc[0]
    assert (fila["a"], fila["b"], fila["semanas"]) == ("a", "b", 4)
    assert np.isclose(fila["dif_media"], 1.5)
    assert np.isclose(fila["sigma_semanal"], np.std([0, 1, 2, 3], ddof=1))
    # Con las mismas semanas en prueba y en validación, las dos diferencias detectables coinciden.
    assert np.isclose(fila["mde_semanas_prueba"], fila["mde_semanas_validacion"])
    assert np.isclose(fila["mde_semanas_prueba"], 2.8016 * fila["sigma_semanal"] / 2, rtol=1e-4)


def test_referencias_de_prueba_solo_cubren_la_prueba_y_la_mediana_no_la_mira(panel_sintetico):
    from referencias import predicciones_prueba
    p = panel_sintetico
    fin_train, inicio, fin = pd.Timestamp("2020-12-28"), pd.Timestamp("2021-03-01"), p["semana_t1"].max()
    a = predicciones_prueba(p, fin_train, inicio, fin)
    assert set(a) == {"persistencia", "ingenuo_estacional", "mediana_entrenamiento"}
    for t in a.values():
        assert list(t.columns) == ["fila", "semana_t1", "y_real", "y_pred"]
        assert t["semana_t1"].between(inicio, fin).all() and len(t) == p["semana_t1"].between(inicio, fin).sum()
    q = p.copy()
    q.loc[q["semana_t1"] > fin_train, "y_reg"] += 1000.0   # cambiar el futuro no cambia la mediana
    b = predicciones_prueba(q, fin_train, inicio, fin)
    assert np.allclose(a["mediana_entrenamiento"]["y_pred"], b["mediana_entrenamiento"]["y_pred"])
    assert np.allclose(a["persistencia"]["y_pred"], np.log1p(p.loc[p["semana_t1"].between(inicio, fin), "ratio_t"]))


def test_referencias_de_prueba_exigen_confirmar():
    import pytest
    from referencias import main_prueba
    with pytest.raises(ValueError, match="confirmar"):
        main_prueba(confirmar=False)
