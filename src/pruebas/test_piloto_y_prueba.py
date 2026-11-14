"""El piloto calcula lo que dice, y 2025 solo se puede evaluar una vez por corrida."""
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats
from torch import nn

import correr
from correr import PLIEGUE_PRUEBA, PruebaYaEvaluada, correr_pliegue, correr_prueba, preparar_prueba
from entrenamiento import ConfigEntrenamiento
from piloto import corridas_aproximadas, correr_piloto, diferencia_minima_detectable, resumir_piloto
from ventanas import canales_ventana


class ModeloPrueba(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.capa = nn.Linear(d["ventana"] * d["n_canales"] + d["n_covariables"], 1)

    def forward(self, lote):
        return self.capa(torch.cat([lote.x.flatten(1), lote.covariables], dim=1)).squeeze(-1)


def _cfg(pliegue=PLIEGUE_PRUEBA, modelo="m", semilla=1):
    return ConfigEntrenamiento(modelo=modelo, semilla=semilla, pliegue=pliegue, tasa_aprendizaje=0.01,
                               tamano_lote=16, max_epocas=2, paciencia=2)


# ---------------------------------------------------------------------------------------------
# Piloto
# ---------------------------------------------------------------------------------------------

def _metricas(maes: dict[str, list[float]], pliegue=4):
    filas = [{"modelo": m, "semilla": s, "pliegue": pliegue, "mae": v}
             for m, valores in maes.items() for s, v in enumerate(valores)]
    return pd.DataFrame(filas)


def test_formula_del_enunciado_con_valores_conocidos():
    z = 1.959964 + 0.841621   # z de 0,975 y de 0,80
    assert corridas_aproximadas(0.002, 0.004) == pytest.approx(z ** 2 * 0.25, rel=1e-5)
    assert diferencia_minima_detectable(0.002, 4) == pytest.approx(z * 0.001, rel=1e-5)


def test_resumen_por_modelo_y_por_par():
    a = [0.30, 0.31, 0.29, 0.30, 0.32]
    b = [0.33, 0.33, 0.32, 0.34, 0.33]
    por_modelo, por_par = resumir_piloto(_metricas({"a": a, "b": b}), delta=0.005, pliegue=4, modelos=["a", "b"])
    fila = por_modelo.set_index("modelo").loc["a"]
    assert fila["mae_media"] == pytest.approx(np.mean(a))
    assert fila["mae_de"] == pytest.approx(np.std(a, ddof=1))
    assert fila["mae_cv"] == pytest.approx(np.std(a, ddof=1) / np.mean(a))
    d = np.array(a) - np.array(b)
    par = por_par.iloc[0]
    assert par["sigma_d"] == pytest.approx(np.std(d, ddof=1))
    assert par["dif_media"] == pytest.approx(d.mean())
    assert par["delta_sobre_sigma_d"] == pytest.approx(0.005 / np.std(d, ddof=1))
    assert par["corridas_requeridas"] == max(math.ceil(par["corridas_aproximadas"]), 8)
    assert par["shapiro_p"] == pytest.approx(stats.shapiro(d).pvalue)


def test_el_par_se_empareja_por_semilla():
    a = pd.DataFrame({"modelo": "a", "semilla": [1, 2, 3, 4, 5], "pliegue": 4, "mae": [1.0, 2.0, 3.0, 4.0, 5.0]})
    # Las mismas semillas en otro orden: las diferencias deben ser exactamente 0,5.
    b = pd.DataFrame({"modelo": "b", "semilla": [5, 4, 3, 2, 1], "pliegue": 4, "mae": [4.5, 3.5, 2.5, 1.5, 0.5]})
    _, por_par = resumir_piloto(pd.concat([a, b]), delta=0.1, pliegue=4, modelos=["a", "b"])
    assert por_par.iloc[0]["dif_media"] == pytest.approx(0.5)
    assert por_par.iloc[0]["sigma_d"] == pytest.approx(0.0, abs=1e-12)


def test_nunca_pide_menos_de_ocho_corridas():
    a, b = [0.3, 0.3001, 0.3, 0.3001, 0.3], [0.4, 0.4, 0.4001, 0.4, 0.4001]
    _, por_par = resumir_piloto(_metricas({"a": a, "b": b}), delta=0.05, pliegue=4, modelos=["a", "b"])
    assert por_par.iloc[0]["corridas_aproximadas"] < 1
    assert por_par.iloc[0]["corridas_requeridas"] == 8


def test_con_ocho_semillas_holm_puede_bajar_de_005():
    """El menor p del Wilcoxon exacto bilateral, ajustado por Holm sobre 3 pares, solo baja de 0,05 desde n = 7."""
    def menor_p_ajustado(n):
        return 3 * stats.wilcoxon(np.arange(1, n + 1), method="exact").pvalue
    assert menor_p_ajustado(6) > 0.05
    assert menor_p_ajustado(8) < 0.05


def test_mde_mayor_que_delta_queda_marcada():
    a, b = [0.30, 0.40, 0.25, 0.35, 0.45], [0.31, 0.30, 0.45, 0.20, 0.40]
    _, por_par = resumir_piloto(_metricas({"a": a, "b": b}), delta=0.001, pliegue=4, modelos=["a", "b"])
    assert bool(por_par.iloc[0]["mde_supera_delta"])


def test_rechaza_piloto_con_menos_de_cinco_semillas():
    with pytest.raises(ValueError, match="semillas"):
        resumir_piloto(_metricas({"a": [0.3] * 4, "b": [0.3] * 5}), 0.01, 4, ["a", "b"])


def test_rechaza_delta_no_positivo():
    with pytest.raises(ValueError):
        resumir_piloto(_metricas({"a": [0.3] * 5, "b": [0.3] * 5}), 0.0, 4, ["a", "b"])


def test_solo_usa_el_bloque_pedido():
    m = pd.concat([_metricas({"a": [0.3] * 5, "b": [0.4] * 5}, pliegue=4),
                   _metricas({"a": [9.0] * 5, "b": [9.0] * 5}, pliegue=1)])
    por_modelo, _ = resumir_piloto(m, 0.01, 4, ["a", "b"])
    assert por_modelo.set_index("modelo").loc["a", "mae_media"] == pytest.approx(0.3)


# ---------------------------------------------------------------------------------------------
# Evaluación única de 2025. Usa un panel sintético: ninguna prueba lee 2025.
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def panel_con_prueba(panel_sintetico, monkeypatch):
    """Panel sintético con la partición movida a sus fechas, y con el hash del conjunto simulado."""
    p = panel_sintetico
    # Entrena hasta la semana objetivo número 60, hueco de 8, y evalúa las últimas 10.
    primera = p["semana_t1"].min()
    monkeypatch.setattr(correr, "FIN_TRAIN", primera + pd.Timedelta(weeks=60))
    monkeypatch.setattr(correr, "INICIO_TEST", primera + pd.Timedelta(weeks=69))
    monkeypatch.setattr(correr, "FIN_TEST", primera + pd.Timedelta(weeks=79))
    monkeypatch.setattr(correr, "verificar_hash", lambda: "hash-simulado")
    llamadas = []

    def cargar(incluir_prueba=False):
        llamadas.append(incluir_prueba)
        return p

    monkeypatch.setattr(correr, "cargar_panel", cargar)
    p.attrs["llamadas"] = llamadas
    return p


def test_prueba_exige_confirmar(tmp_path, panel_con_prueba):
    with pytest.raises(ValueError, match="confirmar"):
        correr_prueba(ModeloPrueba, _cfg(), ventana=5, salida=tmp_path, dispositivo="cpu")
    assert panel_con_prueba.attrs["llamadas"] == []


def test_prueba_exige_el_pliegue_final(tmp_path, panel_con_prueba):
    with pytest.raises(ValueError, match="pliegue"):
        correr_prueba(ModeloPrueba, _cfg(pliegue=4), ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)


def test_no_se_puede_evaluar_dos_veces(tmp_path, panel_con_prueba):
    metricas = correr_prueba(ModeloPrueba, _cfg(), ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)
    assert set(metricas) == {"mae", "rmse", "mase", "auc"}
    registro = pd.read_csv(tmp_path / "resultados" / "evaluaciones_prueba.csv")
    assert registro["corrida"].tolist() == ["m_p0_s1"]
    assert registro["hash_prueba"].tolist() == ["hash-simulado"]
    with pytest.raises(PruebaYaEvaluada):
        correr_prueba(ModeloPrueba, _cfg(), ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)
    # Otra semilla es otra corrida, y sí puede evaluar.
    correr_prueba(ModeloPrueba, _cfg(semilla=2), ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)


def test_hash_incorrecto_impide_evaluar(tmp_path, panel_con_prueba, monkeypatch):
    def falla():
        raise RuntimeError("El conjunto de prueba cambió.")

    monkeypatch.setattr(correr, "verificar_hash", falla)
    with pytest.raises(RuntimeError, match="cambió"):
        correr_prueba(ModeloPrueba, _cfg(), ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)
    assert not (tmp_path / "resultados" / "evaluaciones_prueba.csv").exists()
    assert panel_con_prueba.attrs["llamadas"] == []


def test_corte_en_el_entrenamiento_no_gasta_la_evaluacion(tmp_path, panel_con_prueba, monkeypatch):
    def cortar(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(correr, "entrenar", cortar)
    with pytest.raises(KeyboardInterrupt):
        correr_prueba(ModeloPrueba, _cfg(), ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)
    assert not (tmp_path / "resultados" / "evaluaciones_prueba.csv").exists()


def test_falla_al_evaluar_si_gasta_la_evaluacion(tmp_path, panel_con_prueba, monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("falla al predecir")

    monkeypatch.setattr(correr, "predecir", falla)
    with pytest.raises(RuntimeError, match="predecir"):
        correr_prueba(ModeloPrueba, _cfg(), ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)
    # El registro ya quedó: no se puede volver a intentar sin borrarlo a mano.
    assert (tmp_path / "resultados" / "evaluaciones_prueba.csv").exists()


def test_las_predicciones_de_prueba_van_aparte(tmp_path, panel_con_prueba):
    correr_prueba(ModeloPrueba, _cfg(), ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)
    assert (tmp_path / "resultados" / "predicciones" / "prueba" / "m_s1.parquet").exists()
    assert not (tmp_path / "resultados" / "predicciones" / "m_s1.parquet").exists()
    registro = json.loads((tmp_path / "resultados" / "corridas" / "m_p0_s1.json").read_text("utf-8"))
    assert registro["conjunto_evaluado"] == "prueba"


def test_la_prueba_no_ajusta_nada_con_filas_de_evaluacion(panel_con_prueba):
    """Alterar las filas evaluadas no cambia el conjunto de entrenamiento ni la escala."""
    p = panel_con_prueba
    a = preparar_prueba(p, ventana=5)
    alterado = p.copy()
    futuro = alterado["semana_t1"] >= correr.INICIO_TEST
    columnas = ["activas8", "cv8", "tasa_t", "tasa_t1", "y_reg", "ratio_t"]
    alterado.loc[futuro, columnas] = alterado.loc[futuro, columnas] * 100 + 3
    b = preparar_prueba(alterado, ventana=5)
    assert np.array_equal(a.entrenamiento.x, b.entrenamiento.x)
    assert np.array_equal(a.entrenamiento.covariables, b.entrenamiento.covariables)
    assert a.escala_mase == b.escala_mase


def test_la_ventana_de_prueba_puede_usar_el_hueco_pero_no_el_futuro(panel_con_prueba):
    p = panel_con_prueba
    d = preparar_prueba(p, ventana=12)
    fila = d.evaluacion.fila[0]
    assert np.array_equal(d.evaluacion.x[0], canales_ventana(p, np.array([fila]), 12)[0])
    assert (d.evaluacion.semana_t1 >= np.datetime64(correr.INICIO_TEST)).all()
    assert (d.entrenamiento.semana_t1 <= np.datetime64(correr.FIN_TRAIN)).all()
    assert (d.parada.semana_t1 <= np.datetime64(correr.FIN_TRAIN)).all()


def test_correr_pliegue_y_piloto_no_usan_la_prueba(tmp_path, panel_sintetico, monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("El piloto no debe tocar la prueba.")

    monkeypatch.setattr(correr, "verificar_hash", prohibido)
    monkeypatch.setattr(correr, "preparar_prueba", prohibido)
    kwargs = dict(tasa_aprendizaje=0.01, tamano_lote=16, max_epocas=1, paciencia=1)

    # Con 80 semanas, los bloques por defecto de 52 semanas no caben: se usa un panel más largo.
    p = _panel_largo(panel_sintetico)
    correr_piloto({"m": ModeloPrueba}, {"m": kwargs}, semillas=[1, 2, 3, 4, 5], pliegue=4, p=p, salida=tmp_path)
    metricas = pd.read_csv(tmp_path / "resultados" / "metricas_por_corrida.csv")
    assert sorted(metricas["semilla"]) == [1, 2, 3, 4, 5]
    assert set(metricas["conjunto"]) == {"validacion"}
    # Repetir no vuelve a entrenar, y resumir funciona con la misma tabla.
    correr_pliegue(ModeloPrueba, ConfigEntrenamiento(modelo="m", semilla=1, pliegue=4, **kwargs), p, salida=tmp_path)
    assert len(pd.read_csv(tmp_path / "resultados" / "metricas_por_corrida.csv")) == 5


def _panel_largo(p: pd.DataFrame, repeticiones: int = 4) -> pd.DataFrame:
    """Repite el panel sintético hacia adelante para que quepan cuatro bloques de 52 semanas."""
    partes = []
    for i in range(repeticiones):
        parte = p.copy()
        desplazamiento = pd.Timedelta(weeks=80 * i)
        parte["semana"] += desplazamiento
        parte["semana_t1"] += desplazamiento
        parte["numero"] += 80 * i
        partes.append(parte)
    largo = pd.concat(partes).sort_values(["semana_t1", "mercado", "cod_mpio"]).reset_index(drop=True)
    largo["fila"] = np.arange(len(largo))
    return largo


def test_el_reentrenamiento_usa_todo_el_entrenamiento_y_nada_de_2025(panel_con_prueba):
    p = panel_con_prueba
    hasta_fin = int((p["semana_t1"] <= correr.FIN_TRAIN).sum())
    d = correr.preparar_reentrenamiento(p, ventana=5)
    assert len(d.entrenamiento) == hasta_fin
    assert sorted(d.entrenamiento.fila) == sorted(p.loc[p["semana_t1"] <= correr.FIN_TRAIN, "fila"])
    assert (d.entrenamiento.semana_t1 <= np.datetime64(correr.FIN_TRAIN)).all()
    assert d.parada is None
    # La primera etapa deja fuera el bloque de parada; la segunda no.
    assert len(preparar_prueba(p, ventana=5).entrenamiento) < hasta_fin


def test_el_reentrenamiento_no_lee_2025(panel_con_prueba):
    p = panel_con_prueba
    a = correr.preparar_reentrenamiento(p, ventana=5)
    alterado = p.copy()
    futuro = alterado["semana_t1"] >= correr.INICIO_TEST
    columnas = ["activas8", "cv8", "tasa_t", "tasa_t1", "y_reg", "ratio_t"]
    alterado.loc[futuro, columnas] = alterado.loc[futuro, columnas] * 100 + 3
    b = correr.preparar_reentrenamiento(alterado, ventana=5)
    assert np.array_equal(a.entrenamiento.x, b.entrenamiento.x)
    assert np.array_equal(a.entrenamiento.covariables, b.entrenamiento.covariables)
    assert np.array_equal(a.entrenamiento.y, b.entrenamiento.y)


def test_la_segunda_etapa_entrena_las_epocas_de_la_primera(tmp_path, panel_con_prueba, monkeypatch):
    llamadas = []
    original = correr.entrenar

    def espia(modelo, cfg, entrenamiento, validacion, *args, **kwargs):
        r = original(modelo, cfg, entrenamiento, validacion, *args, **kwargs)
        llamadas.append({"filas": len(entrenamiento), "maximo": entrenamiento.semana_t1.max(),
                         "con_parada": validacion is not None, "max_epocas": cfg.max_epocas,
                         "epocas": r.epocas, "mejor_epoca": r.mejor_epoca})
        return r

    monkeypatch.setattr(correr, "entrenar", espia)
    cfg = ConfigEntrenamiento(modelo="m", semilla=1, pliegue=PLIEGUE_PRUEBA, tasa_aprendizaje=0.01,
                              tamano_lote=16, max_epocas=6, paciencia=2)
    correr_prueba(ModeloPrueba, cfg, ventana=5, salida=tmp_path, dispositivo="cpu", confirmar=True)

    primera, segunda = llamadas
    assert primera["con_parada"] and not segunda["con_parada"]
    assert segunda["max_epocas"] == segunda["epocas"] == primera["mejor_epoca"]
    assert segunda["filas"] == int((panel_con_prueba["semana_t1"] <= correr.FIN_TRAIN).sum())
    assert segunda["maximo"] <= np.datetime64(correr.FIN_TRAIN)

    registro = json.loads((tmp_path / "resultados" / "corridas" / "m_p0_s1.json").read_text("utf-8"))
    assert registro["etapa_1"]["mejor_epoca"] == primera["mejor_epoca"] == registro["epocas"]
    assert registro["etapa_1"]["filas"]["entrenamiento"] == primera["filas"]
    assert registro["filas"] == {"entrenamiento": segunda["filas"], "parada": 0,
                                 "evaluacion": registro["filas"]["evaluacion"]}
    assert (tmp_path / "resultados" / "corridas" / "m_p0_s1_curvas_etapa_1.csv").exists()
