"""La corrida definitiva exige el preregistro cerrado, usa las configuraciones elegidas y no repite evaluaciones."""
import pandas as pd
import pytest

import correr
import definitiva as D

ELEGIDAS = pd.DataFrame({
    "modelo": ["cnn", "lineal", "lstm", "mlp"], "configuracion": ["c20", "c02", "c20", "c19"],
    "unidades": [128, None, 128, 128], "capas": [3, None, 2, 3], "abandono": [0.1, 0.0, 0.3, 0.1],
    "tasa_aprendizaje": [1e-4, 3e-4, 3e-4, 3e-4],
})


def _preregistro(tmp_path, fecha, commit):
    ruta = tmp_path / "preregistro.md"
    ruta.write_text(f"# Preregistro\n\n**Fecha de cierre:** {fecha}\n**Commit del código:** {commit}\n")
    return ruta


def test_exige_el_preregistro_cerrado(tmp_path):
    with pytest.raises(RuntimeError, match="Fecha de cierre"):
        D.exigir_preregistro_cerrado(_preregistro(tmp_path, "PENDIENTE", "abc1234"))
    with pytest.raises(RuntimeError, match="Commit"):
        D.exigir_preregistro_cerrado(_preregistro(tmp_path, "2026-11-14", "PENDIENTE"))
    D.exigir_preregistro_cerrado(_preregistro(tmp_path, "2026-11-14", "abc1234"))


def test_son_ocho_semillas_distintas_de_la_busqueda():
    assert D.SEMILLAS_DEFINITIVAS == list(range(1, 9))
    assert 0 not in D.SEMILLAS_DEFINITIVAS


def test_separa_terminadas_pendientes_y_fallidas(tmp_path):
    r = tmp_path / "resultados"
    r.mkdir()
    pd.DataFrame({"corrida": ["mlp_p0_s1", "mlp_p0_s2"]}).to_csv(r / "evaluaciones_prueba.csv", index=False)
    pd.DataFrame({"corrida": ["mlp_p0_s1", "mlp_p4_s3"], "conjunto": ["prueba", "validacion"]}).to_csv(
        r / "metricas_por_corrida.csv", index=False)
    pendientes, fallidas = D.corridas_pendientes(tmp_path, ["mlp"], [1, 2, 3])
    assert pendientes == [("mlp", 3)]     # la s3 del piloto no cuenta como prueba
    assert fallidas == [("mlp", 2)]       # evaluó sin terminar: no se repite


def test_corre_cada_modelo_con_su_configuracion_y_en_orden(tmp_path, monkeypatch):
    llamadas = []

    def falsa(fabrica, cfg, salida, dispositivo, confirmar):
        assert confirmar and cfg.pliegue == correr.PLIEGUE_PRUEBA
        llamadas.append((cfg.modelo, cfg.semilla, cfg.tasa_aprendizaje, cfg.tamano_lote, cfg.max_epocas))
        return {"mae": 0.28}

    monkeypatch.setattr(correr, "correr_prueba", falsa)
    assert D.correr_definitiva(tmp_path, ELEGIDAS) == []
    assert [m for m, *_ in llamadas[::8]] == ["lineal", "mlp", "cnn", "lstm"]
    assert len(llamadas) == 32
    assert {(m, lr) for m, _, lr, *_ in llamadas} == {("lineal", 3e-4), ("mlp", 3e-4), ("cnn", 1e-4), ("lstm", 3e-4)}
    assert {(lote, epocas) for *_, lote, epocas in llamadas} == {(512, 100)}


def test_una_corrida_ya_evaluada_no_detiene_las_demas(tmp_path, monkeypatch):
    def falsa(fabrica, cfg, salida, dispositivo, confirmar):
        if cfg.id == "mlp_p0_s1":
            raise correr.PruebaYaEvaluada("ya evaluada")
        return {"mae": 0.28}

    monkeypatch.setattr(correr, "correr_prueba", falsa)
    fallidas = D.correr_definitiva(tmp_path, ELEGIDAS[ELEGIDAS["modelo"] == "mlp"], semillas=[1, 2])
    assert fallidas == [("mlp", 1)]
