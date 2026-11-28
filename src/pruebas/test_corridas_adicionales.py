import numpy as np
import pandas as pd
import pytest

import corridas_adicionales as C
import panel_adicional as P


@pytest.fixture
def panel_sintetico(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    s = pd.DataFrame({"serie": ["A", "B", "C"], "inicio": None,
                      "valores": [rng.gamma(2.0, 10.0, n) for n in (320, 340, 360)]})
    monkeypatch.setattr(P, "series", lambda nombre: s)
    P.construir_panel("dominick").to_parquet(tmp_path / "p.parquet", index=False)
    monkeypatch.setattr(P, "ruta_panel", lambda n: tmp_path / "p.parquet")
    monkeypatch.setattr(P, "verificar_hash", lambda n: "sintetico")
    f, c, _ = C.familia()
    c = {m: {**v, "max_epocas": 1} for m, v in c.items()}
    return tmp_path, f, c


def test_tasas_y_definitiva_de_punta_a_punta(panel_sintetico):
    salida, f, c = panel_sintetico
    t = C.correr_tasas("dominick", salida, ["lineal"], f, c)
    assert sorted(t["tasa_aprendizaje"]) == C.TASAS
    assert set(C.elegir(t)) == {"lineal"}
    assert C.correr_definitiva("dominick", salida, ["lineal"], f, c, semillas=[1]) == []
    r = pd.read_csv(salida / "dominick" / "resultados" / "metricas_por_corrida.csv")
    assert r["corrida"].tolist() == ["lineal_p0_s1"] and r["conjunto"].tolist() == ["prueba"]
    e = pd.read_csv(salida / "dominick" / "resultados" / "evaluaciones_prueba.csv")
    assert e["hash_prueba"].tolist() == ["sintetico"]
    # volver a correr no repite la evaluación
    assert C.correr_definitiva("dominick", salida, ["lineal"], f, c, semillas=[1]) == []
    assert len(pd.read_csv(salida / "dominick" / "resultados" / "metricas_por_corrida.csv")) == 1


def test_definitiva_exige_las_tres_tasas(panel_sintetico):
    salida, f, c = panel_sintetico
    with pytest.raises(ValueError):
        C.correr_definitiva("dominick", salida, ["lineal"], f, c, semillas=[1])
