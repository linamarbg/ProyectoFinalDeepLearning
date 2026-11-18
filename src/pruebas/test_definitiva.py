"""La corrida definitiva del E2 exige el preregistro v2 etiquetado, usa las tasas elegidas y no repite el E1."""
import subprocess

import pandas as pd
import pytest

import correr
import definitiva as D
from modelos_publicados import MODELOS_E2

TASAS = pd.DataFrame({
    "modelo": [m for m in MODELOS_E2 for _ in range(3)],
    "tasa_aprendizaje": [1e-4, 3e-4, 1e-3] * len(MODELOS_E2),
    "mae_parada": [0.30, 0.29, 0.28] * len(MODELOS_E2),
})
TASAS.loc[TASAS["modelo"] == "tft", "mae_parada"] = [0.27, 0.26, 0.28]
ELEGIDA = pd.DataFrame({"ganadora": ["w032-064-032_b000"]})
TASA_MLP = pd.DataFrame({"tasa_aprendizaje": [1e-4, 3e-4, 1e-3], "mae_parada": [0.2873, 0.28707, 0.28706]})


def _repo(tmp_path, etiquetar=True, preregistro=True):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    tmp_path.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    git("config", "user.email", "prueba@example.com")
    git("config", "user.name", "Prueba")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    if preregistro:
        (tmp_path / "preregistro").mkdir()
        (tmp_path / "preregistro" / "preregistro_e2.md").write_text("# Preregistro\n")
    git("add", ".")
    git("commit", "-q", "-m", "inicio")
    if etiquetar:
        git("tag", D.ETIQUETA)
    return tmp_path


def test_exige_la_etiqueta_del_preregistro_v2(tmp_path):
    with pytest.raises(RuntimeError, match="etiqueta"):
        D.exigir_preregistro_e2(_repo(tmp_path / "a", etiquetar=False))
    with pytest.raises(RuntimeError, match="preregistro del Entregable 2"):
        D.exigir_preregistro_e2(_repo(tmp_path / "b", preregistro=False))
    D.exigir_preregistro_e2(_repo(tmp_path / "c"))


def test_exige_src_sin_cambios(tmp_path):
    raiz = _repo(tmp_path / "a")
    (raiz / "src" / "a.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError, match="sin commit"):
        D.exigir_preregistro_e2(raiz)


def test_son_ocho_semillas_distintas_de_la_busqueda():
    assert D.SEMILLAS_DEFINITIVAS == list(range(1, 9))
    assert 0 not in D.SEMILLAS_DEFINITIVAS


def test_separa_terminadas_pendientes_y_fallidas(tmp_path):
    r = tmp_path / "resultados"
    r.mkdir()
    pd.DataFrame({"corrida": ["tft_p0_s1", "tft_p0_s2"]}).to_csv(r / "evaluaciones_prueba.csv", index=False)
    pd.DataFrame({"corrida": ["tft_p0_s1", "tft_p4_s3"], "conjunto": ["prueba", "validacion"]}).to_csv(
        r / "metricas_por_corrida.csv", index=False)
    pendientes, fallidas = D.corridas_pendientes(tmp_path, ["tft"], [1, 2, 3])
    assert pendientes == [("tft", 3)]     # la s3 de validación no cuenta como prueba
    assert fallidas == [("tft", 2)]       # evaluó sin terminar: no se repite


def test_arma_el_mlp_de_la_busqueda_y_los_diez(tmp_path):
    from pruebas.test_modelos_publicados import D as DIMENSIONES
    fabricas, configuraciones, fuera = D.armar(TASAS, ELEGIDA, TASA_MLP)
    assert fuera == [] and set(fabricas) == {D.MLP_E2, *MODELOS_E2}
    assert set(D.ORDEN) == set(fabricas)
    assert configuraciones[D.MLP_E2]["tasa_aprendizaje"] == 1e-3
    assert configuraciones["tft"]["tasa_aprendizaje"] == 3e-4
    assert configuraciones["gru"]["tasa_aprendizaje"] == 1e-3
    mlp = fabricas[D.MLP_E2](DIMENSIONES)
    assert [m.out_features for m in mlp.cuerpo if hasattr(m, "out_features")] == [32, 64, 32]
    assert {(c["tamano_lote"], c["max_epocas"], c["paciencia"], c["perdida"]) for c in configuraciones.values()} \
        == {(512, 100, 10, "mae")}


def test_un_modelo_sin_sus_tres_tasas_queda_fuera():
    incompleta = TASAS[~((TASAS["modelo"] == "nhits") & (TASAS["tasa_aprendizaje"] == 1e-3))]
    fabricas, _, fuera = D.armar(incompleta, ELEGIDA, TASA_MLP)
    assert fuera == ["nhits"] and "nhits" not in fabricas


def test_corre_en_orden_y_no_repite_el_entregable_1(tmp_path, monkeypatch):
    llamadas = []

    def falsa(fabrica, cfg, salida, dispositivo, confirmar):
        assert confirmar and cfg.pliegue == correr.PLIEGUE_PRUEBA
        llamadas.append(cfg.modelo)
        return {"mae": 0.28}

    monkeypatch.setattr(correr, "correr_prueba", falsa)
    fabricas, configuraciones, _ = D.armar(TASAS, ELEGIDA, TASA_MLP)
    assert D.correr_definitiva(tmp_path, fabricas, configuraciones) == []
    assert llamadas[::8] == D.ORDEN and len(llamadas) == 11 * 8
    llamadas.clear()
    D.correr_definitiva(tmp_path / "otra", fabricas, configuraciones, solo=["tft", D.MLP_E2])
    assert llamadas == [D.MLP_E2] * 8 + ["tft"] * 8
    with pytest.raises(ValueError, match="no se repiten"):
        D.correr_definitiva(tmp_path, fabricas, configuraciones, solo=["cnn"])
    with pytest.raises(ValueError, match="sin configuración"):
        D.correr_definitiva(tmp_path, {}, {}, solo=["tft"])
