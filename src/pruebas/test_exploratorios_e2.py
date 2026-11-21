import numpy as np
import pandas as pd

import exploratorios_e2 as X


def _corrida(semanas=30, por_semana=200, semilla=0):
    rng = np.random.default_rng(semilla)
    s = np.repeat(pd.date_range("2025-01-06", periods=semanas, freq="W-MON"), por_semana)
    y = rng.normal(size=len(s))
    return pd.DataFrame({"fila": np.arange(len(s)), "semana_t1": s, "y_real": y,
                         "y_pred": y + rng.normal(size=len(s))})


def test_cuantil_conforme_con_correccion_de_muestra_finita():
    r = np.arange(1, 11, dtype=float)
    assert X.cuantil_conforme(r, 0.1) == 10.0
    assert X.cuantil_conforme(r, 0.5) == 6.0


def test_conforme_por_bloques_cubre_lo_nominal_con_errores_intercambiables():
    c = X.conforme_bloques(_corrida(), 0.1)
    assert len(c) == (30 - X.SEMANAS_MINIMAS) * 200
    assert abs(c["cubre"].mean() - 0.9) < 0.02


def test_conforme_solo_calibra_con_semanas_anteriores():
    d = _corrida(semanas=10, por_semana=50)
    tardia = d["semana_t1"] == d["semana_t1"].max()
    d.loc[tardia, "y_pred"] += 100.0
    c = X.conforme_bloques(d, 0.1)
    assert not c.set_index("fila").loc[d.loc[tardia, "fila"], "cubre"].any()


def test_no_dominados():
    score = np.array([1.0, 2.0, 1.5, 1.0])
    costo = np.array([10.0, 1.0, 5.0, 20.0])
    assert X.no_dominados(score, costo).tolist() == [True, True, True, False]


def test_atributos_sigue_el_orden_de_cargar_panel():
    p = pd.DataFrame({"semana_t1": pd.to_datetime(["2025-07-07", "2025-01-06", "2025-01-06"]),
                      "mercado": ["A", "B", "A"], "cod_mpio": ["1", "1", "1"], "antig_sem": [60, 10, 52]})
    a = X.atributos(p, np.array([0, 1, 2]))
    assert a["mercado"].tolist() == ["A", "B", "A"]
    assert a["historia"].tolist() == [">=52", "<52", ">=52"]
    assert a["semestre"].tolist() == ["S1", "S1", "S2"]
