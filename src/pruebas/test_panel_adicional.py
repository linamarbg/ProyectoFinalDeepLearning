import numpy as np
import pandas as pd

import panel_adicional as P


def _panel(monkeypatch, largos, semilla=0):
    rng = np.random.default_rng(semilla)
    s = pd.DataFrame({"serie": [f"T{i}" for i in range(len(largos))], "inicio": None,
                      "valores": [rng.gamma(2.0, 10.0, n) for n in largos]})
    monkeypatch.setattr(P, "series", lambda nombre: s)
    return s, P.construir_panel("dominick")


def test_epiweek_mmwr():
    assert P.epiweek_a_fecha(201040) == pd.Timestamp("2010-10-03")
    assert P.epiweek_a_fecha(201501) == pd.Timestamp("2015-01-04")


def test_series_alineadas_por_el_final(monkeypatch):
    _, p = _panel(monkeypatch, [320, 400])
    assert p.groupby("mercado")["semana_t1"].max().nunique() == 1


def test_sin_fuga_las_variables_de_t_no_cambian_con_el_futuro(monkeypatch):
    s, p = _panel(monkeypatch, [330])
    v = s.loc[0, "valores"].copy()
    v[200:] = v[200:] * 7 + 3
    s.loc[0, "valores"] = v
    q = P.construir_panel("dominick")
    cols = ["tasa_t", "base8", "cv8", "pend8_rel", "activas8", "activas26", "ratio_t", "ratio_t_1"]
    a = p[p["semana"] < p["semana"].min() + pd.Timedelta(weeks=199 - 7)]
    b = q.loc[a.index]
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_particion_prueba_52_semanas_y_hueco(monkeypatch, tmp_path):
    _, p = _panel(monkeypatch, [320, 400])
    fin, inicio = P.limites(p)
    assert p.loc[p["semana_t1"] >= inicio, "semana_t1"].nunique() == P.SEMANAS_PRUEBA
    assert (inicio - fin) == pd.Timedelta(weeks=P.HUECO + 1)
    monkeypatch.setattr(P, "ruta_panel", lambda n: tmp_path / "p.parquet")
    p.to_parquet(tmp_path / "p.parquet", index=False)
    assert P.cargar_panel_adicional("dominick")["semana_t1"].max() == fin


def test_datos_de_validacion_y_prueba(monkeypatch, tmp_path):
    _, p = _panel(monkeypatch, [320, 400, 360])
    monkeypatch.setattr(P, "ruta_panel", lambda n: tmp_path / "p.parquet")
    p.to_parquet(tmp_path / "p.parquet", index=False)
    sin = P.cargar_panel_adicional("dominick")
    v = P.preparar_validacion("dominick", sin, 52)
    assert v.evaluacion.semana_t1.max() <= sin["semana_t1"].max()
    assert v.dimensiones["n_covariables"] == 2 + 5 + 1 and v.dimensiones["cardinalidades"] == [4, 2, 2, 2]
    con = P.cargar_panel_adicional("dominick", incluir_prueba=True)
    d = P.preparar_reentrenamiento("dominick", con, 52)
    assert d.entrenamiento.semana_t1.max() < d.evaluacion.semana_t1.min()
    assert len(np.unique(d.evaluacion.semana_t1)) == 52
