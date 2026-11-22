import numpy as np
import pandas as pd

import replica_electricity as R


def test_q_risk_de_la_ecuacion_26():
    y = np.array([10.0, 20.0])
    assert R.q_risk(y, y, 0.5) == 0.0
    # P50: 2·Σ 0,5·|e| / Σ|y| = Σ|e| / Σ|y|
    assert np.isclose(R.q_risk(y, np.array([12.0, 17.0]), 0.5), 5 / 30)
    # P90 castiga más quedarse corto que pasarse
    assert R.q_risk(y, y - 1, 0.9) > R.q_risk(y, y + 1, 0.9)


def test_preparar_agrega_por_hora_y_corta_en_las_fechas_del_articulo():
    i = pd.date_range("2013-12-31 23:00", "2014-09-08 01:00", freq="15min")
    crudo = pd.DataFrame({"MT_001": np.arange(len(i), dtype=float), "MT_002": 1.0}, index=i)
    datos, inicio_val, inicio_prueba = R.preparar(crudo)
    assert datos["fecha"].min() == pd.Timestamp("2014-01-01")
    assert datos["fecha"].max() == pd.Timestamp("2014-09-07 23:00")
    assert inicio_prueba == int((pd.Timestamp("2014-09-01") - pd.Timestamp("2014-01-01")).total_seconds() // 3600)
    assert inicio_val == int(0.9 * inicio_prueba)
    primera = datos[(datos["cliente"] == "MT_001") & (datos["time_idx"] == 0)]["consumo"].item()
    assert primera == np.mean([4, 5, 6, 7])   # media de los cuatro registros de las 00:00 a las 00:45
    assert set(datos["cliente"]) == {"MT_001", "MT_002"}
