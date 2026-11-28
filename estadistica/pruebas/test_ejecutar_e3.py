"""Pruebas de estadistica/ejecutar_e3.py con predicciones sintéticas."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ejecutar_e3 as E3  # noqa: E402

NB = {"n_ajuste": 600_000, "n_eval": 3_000}


def _familia(carpeta: Path, mejora_original: float, semillas=range(1, 13), semilla_datos: int = 0) -> None:
    """Escribe corridas de 2025: los 15 rivales parecidos y el original con `mejora_original` menos de error."""
    rng = np.random.default_rng(semilla_datos)
    semanas = np.repeat(pd.date_range("2025-01-06", periods=52, freq="W-MON"), 60)
    base = {"fila": np.arange(len(semanas)), "semana_t1": semanas}
    y = rng.gamma(4, 0.15, len(semanas))
    sesgo_semana = np.repeat(rng.normal(0, 0.05, 52), 60)          # error común a todos los modelos
    pd.DataFrame({**base, "y_real": y, "y_pred": np.full(len(y), np.median(y))}).to_parquet(
        carpeta / "mediana_entrenamiento_s0.parquet")
    for i, m in enumerate(E3.RIVALES + ["original"]):
        escala = 0.30 - (mejora_original if m == "original" else 0.0)
        for s in semillas:
            r = np.random.default_rng(1000 * s + i)
            yp = y + sesgo_semana + r.normal(0, escala, len(y))
            pd.DataFrame({**base, "y_real": y, "y_pred": yp}).to_parquet(carpeta / f"{m}_s{s}.parquet")


def test_bootstrap_p_bloques_detecta_y_no_detecta():
    rng = np.random.default_rng(1)
    assert E3.bootstrap_p_bloques(rng.normal(-1.0, 0.5, 52), B=2000)["p"] < 0.01
    r = E3.bootstrap_p_bloques(rng.normal(0.0, 0.5, 52), B=2000)
    assert r["p"] > 0.05 and r["ic95"][0] < 0 < r["ic95"][1]


def test_mde_baja_con_mas_semillas():
    assert E3.mde(0.002, 12, 15) < E3.mde(0.002, 10, 15) < E3.mde(0.002, 6, 15)


def test_original_claramente_mejor_cumple_r3_principal(tmp_path):
    _familia(tmp_path, mejora_original=0.05)
    r = E3.ejecutar(tmp_path, tmp_path / "salida", delta=0.0032, **NB)
    v = r["veredicto"]
    assert v["contrastes"] == 15 and v["contrastes_superados"] == 15
    assert v["r3_principal"] and r["original_en_mcs"]
    t = pd.read_csv(tmp_path / "salida" / "familia_principal.csv")
    assert (t["p_max_holm"] >= t[["p_t_holm", "p_dm_holm", "p_bootstrap_holm"]].max(axis=1) - 1e-12).all()
    assert (tmp_path / "salida" / "resumen.md").exists()
    json.loads((tmp_path / "salida" / "global.json").read_text())


def test_original_igual_no_supera(tmp_path):
    _familia(tmp_path, mejora_original=0.0)
    r = E3.ejecutar(tmp_path, tmp_path / "salida", delta=0.0032, **NB)
    assert not r["veredicto"]["r3_principal"]
    assert r["veredicto"]["contrastes_superados"] < 15


def test_familia_sin_exclusiones(tmp_path):
    _familia(tmp_path, mejora_original=0.05, semillas=range(1, 4))
    (tmp_path / "tft_s1.parquet").unlink()
    (tmp_path / "tft_s2.parquet").unlink()
    (tmp_path / "tft_s3.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        E3.ejecutar(tmp_path, tmp_path / "salida", **NB)


def test_bayes_rangos_con_signo():
    r = E3.rangos_con_signo_bayes(np.array([-0.05, -0.04, -0.06, -0.05]), rope=0.01, n_muestras=5000)
    assert r["p_original_mejor"] > 0.5
    r = E3.rangos_con_signo_bayes(np.array([0.001, -0.001, 0.0005, -0.0005]), rope=0.01, n_muestras=5000)
    assert r["p_equivalente"] > 0.5
    assert abs(sum(r.values()) - 1) < 1e-9


def test_entre_conjuntos():
    tabla = pd.DataFrame({"original": [0.90, 0.80, 0.85, 0.70], "tft": [0.95, 0.86, 0.90, 0.76],
                          "cnn": [0.96, 0.85, 0.91, 0.77]}, index=["sipsa", "m4", "dominick", "ilinet"])
    r = E3.entre_conjuntos(tabla, "original")
    assert set(r["pares"]["rival"]) == {"tft", "cnn"}
    assert (r["pares"]["mejor_en"] == 4).all()
    assert "F" in r["friedman_iman_davenport"]


def test_semillas_distintas_o_insuficientes_fallan(tmp_path):
    _familia(tmp_path, mejora_original=0.05)
    (tmp_path / "tft_s12.parquet").unlink()
    with pytest.raises(ValueError, match="mismas semillas"):
        E3.ejecutar(tmp_path, tmp_path / "salida", **NB)
    otra = tmp_path / "diez"
    otra.mkdir()
    _familia(otra, mejora_original=0.05, semillas=range(1, 11))
    with pytest.raises(ValueError, match="exige 12"):
        E3.ejecutar(otra, otra / "salida", **NB)
    assert E3.ejecutar(otra, otra / "salida", semillas_minimas=10, **NB)["semillas"] == list(range(1, 11))


def test_sin_nadeau_bengio_no_corre_y_veredicto_no_evaluado(tmp_path):
    _familia(tmp_path, mejora_original=0.05)
    with pytest.raises(ValueError, match="Nadeau"):
        E3.ejecutar(tmp_path, tmp_path / "salida")
    t = pd.DataFrame({"rival": ["a"], "supera": [True], "supera_con_wilcoxon": [True],
                      "supera_con_semillas_1_8": [True], "potencia_delta": [0.95]})
    mae = pd.DataFrame({"original": [0.1, 0.1], "a": [0.2, 0.2]})
    v = E3.veredicto(t, mae, "original")
    assert v["condicion_6_robusta"] == "no evaluada" and not v["r3_principal"]


def test_bootstrap_p_nunca_es_cero():
    r = E3.bootstrap_p_bloques(np.full(52, -1.0) + np.linspace(0, 0.01, 52), B=999)
    assert r["p"] == pytest.approx(2 / 1000)


def test_potencia_tost_rope_y_nemenyi_en_la_salida(tmp_path):
    _familia(tmp_path, mejora_original=0.0)
    r = E3.ejecutar(tmp_path, tmp_path / "salida", **NB)
    t = pd.read_csv(tmp_path / "salida" / "familia_principal.csv")
    for c in ["potencia_delta", "p_tost", "rope_p_equivalente", "p_nadeau_bengio"]:
        assert t[c].notna().all()
    assert 0 <= r["veredicto"]["potencia_conjunta_delta"] <= 1
    assert "nemenyi_dc" in r["friedman_iman_davenport"]
    assert "Nemenyi" in (tmp_path / "salida" / "resumen.md").read_text()


def test_condicion_4_dentro_de_cada_conjunto():
    rng = np.random.default_rng(3)
    semillas = range(1, 11)

    def tabla(dif_tft):
        base = rng.normal(0.80, 0.002, (10, 3))
        t = pd.DataFrame(base, index=semillas, columns=["original", "tft", "cnn"])
        t["tft"] = t["original"] - dif_tft
        t["cnn"] = t["original"] + 0.02
        return t

    # El original pierde con el TFT por 0,01 en todas las semillas: es peor de forma significativa.
    r = E3.consistencia_por_conjunto({"m4": tabla(0.01 + rng.normal(0, 0.001, 10)),
                                      "ilinet": tabla(-0.01 + rng.normal(0, 0.001, 10))}, "original", 2)
    assert r["mejor_mae_medio"] == {"m4": False, "ilinet": True}
    assert r["significativamente_peor"]["m4"] and not r["condicion_4"]
    r = E3.consistencia_por_conjunto({"m4": tabla(-0.01 + rng.normal(0, 0.001, 10)),
                                      "ilinet": tabla(-0.01 + rng.normal(0, 0.001, 10))}, "original", 2)
    assert r["condicion_4"]
    hueco = tabla(-0.01)
    hueco.loc[3, "tft"] = np.nan
    with pytest.raises(ValueError):
        E3.consistencia_por_conjunto({"m4": hueco}, "original", 1)
