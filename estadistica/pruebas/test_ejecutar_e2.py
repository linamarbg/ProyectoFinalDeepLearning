"""Prueba de punta a punta de estadistica/ejecutar_e2.py con predicciones sintéticas."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ejecutar_e2 as E  # noqa: E402


def _escribir(carpeta, modelo, semilla, base, y, ruido, sesgo, rng):
    yp = y + sesgo + rng.normal(0, ruido, len(y))
    pd.DataFrame({**base, "y_real": y, "y_pred": yp}).to_parquet(carpeta / f"{modelo}_s{semilla}.parquet")


def test_punta_a_punta(tmp_path):
    rng = np.random.default_rng(0)
    semanas = np.repeat(pd.date_range("2025-01-06", periods=52, freq="W-MON"), 40)
    base = {"fila": np.arange(len(semanas)), "semana_t1": semanas}
    y = rng.gamma(4, 0.15, len(semanas))
    _escribir(tmp_path, "mediana_entrenamiento", 0, base, y, 0.0, 0.0, rng)
    # La mediana: predicción constante
    pd.DataFrame({**base, "y_real": y, "y_pred": np.full(len(y), np.median(y))}).to_parquet(
        tmp_path / "mediana_entrenamiento_s0.parquet")
    ruido = {"cnn": 0.30, "mlp": 0.30, "lstm": 0.30, "lineal": 0.32, "mlp_e2": 0.30,
             "tft": 0.20, "patchtst": 0.30, "itransformer": 0.30, "dlinear": 0.31, "nbeats": 0.30,
             "nhits": 0.30, "transformer": 0.30, "tcn": 0.30, "gru": 0.30}
    for m, r in ruido.items():
        for s in range(1, 9):
            _escribir(tmp_path, m, s, base, y, r, 0.0, rng)
    for s in range(1, 5):   # rnn con solo 4 corridas: queda excluido
        _escribir(tmp_path, "rnn", s, base, y, 0.30, 0.0, rng)

    r = E.ejecutar(tmp_path, tmp_path / "salida", escala=None)
    assert r["excluidos_por_semillas"] == {"rnn": 4}
    assert r["decisiones_f1"]["tft"] == "supera"
    assert r["decisiones_f1"]["patchtst"] in ("equivalente", "no concluyente")
    assert "tft" in r["mcs"]["conjunto"]
    f1 = pd.read_csv(tmp_path / "salida" / "familia_f1_frente_cnn.csv")
    assert len(f1) == 9 and (f1["p_holm_dm"] >= f1["p_dm"] - 1e-12).all()
    assert (tmp_path / "salida" / "adecuacion.csv").exists()


def test_lectura_a3():
    base = {"dif_media": -0.001, "ic95_bloques": (-0.0015, -0.0005), "p_holm_dm": 0.001, "equivalente_tost": True}
    assert E.lectura_a3(pd.Series(base), 0.0032) == "significativa sin relevancia (mejor)"
    assert E.lectura_a3(pd.Series({**base, "ic95_bloques": (-0.006, -0.004), "dif_media": -0.005,
                                   "equivalente_tost": False}), 0.0032) == "significativa y relevante (mejor)"
    assert E.lectura_a3(pd.Series({**base, "p_holm_dm": 0.3}), 0.0032) == "equivalente"
