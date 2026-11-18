"""El piloto del paper guía entrena TFT, PatchTST y N-BEATS una vez en k4 con su tasa y no toca la prueba."""
import pandas as pd
import pytest

import correr
import piloto_interrupciones as PI
from pruebas.test_definitiva import TASAS


def test_usa_la_tasa_elegida_y_el_entrenamiento_de_la_busqueda():
    c = PI.configuraciones(TASAS)
    assert list(c) == PI.MODELOS_PILOTO
    assert c["tft"]["tasa_aprendizaje"] == 3e-4 and c["nbeats"]["tasa_aprendizaje"] == 1e-3
    assert {(v["tamano_lote"], v["paciencia"]) for v in c.values()} == {(512, 10)}
    with pytest.raises(ValueError, match="tres tasas"):
        PI.configuraciones(TASAS[TASAS["modelo"] != "tft"])


def test_entrena_en_k4_con_semilla_0_y_se_salta_lo_hecho(tmp_path, monkeypatch):
    llamadas = []

    def falsa(fabrica, cfg, p, salida, dispositivo):
        assert cfg.pliegue == 4 and cfg.semilla == 0
        llamadas.append(cfg.modelo)
        ruta = salida / "resultados" / "predicciones" / f"{cfg.modelo}_s0.parquet"
        ruta.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"fila": [1]}).to_parquet(ruta)
        return {"mae": 0.28}

    monkeypatch.setattr(correr, "correr_pliegue", falsa)
    rutas = PI.correr(tmp_path, TASAS, panel=pd.DataFrame())
    assert llamadas == ["piloto_e2_nbeats", "piloto_e2_patchtst", "piloto_e2_tft"]
    assert all(r.exists() for r in rutas)
    PI.correr(tmp_path, TASAS, panel=pd.DataFrame())
    assert len(llamadas) == 3
