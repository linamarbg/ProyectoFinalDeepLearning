"""Pruebas de estadistica/complementos_e2.py con datos sintéticos."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import complementos_e2 as C  # noqa: E402


def _corridas(tmp: Path, modelo: str, brecha: float) -> None:
    for s in range(1, 9):
        (tmp / f"{modelo}_p0_s{s}.json").write_text(json.dumps({"etapa_1": {"mejor_epoca": 3, "epocas": 5}, "sesiones": [{}]}))
        pd.DataFrame({"epoca": [1, 2, 3, 4, 5], "perdida_entrenamiento": [0.3, 0.29, 0.28, 0.27, 0.26],
                      "perdida_validacion": [0.31, 0.30, 0.28 + brecha + 0.0001 * s, 0.30, 0.31]}
                     ).to_csv(tmp / f"{modelo}_p0_s{s}_curvas_etapa_1.csv", index=False)


def test_brecha_cumple_y_no_cumple(tmp_path):
    _corridas(tmp_path, "cnn", 0.001)
    _corridas(tmp_path, "tft", 0.05)
    c = C.leer_corridas([tmp_path])
    assert len(c) == 16
    t = C.brecha_sobreajuste(c).set_index("modelo")
    assert bool(t.loc["cnn", "cumple"]) and not bool(t.loc["tft", "cumple"])
    assert abs(t.loc["cnn", "p_wilcoxon"] - 1 / 256) < 1e-9


def test_registro_corridas(tmp_path):
    _corridas(tmp_path, "gru", 0.0)
    r = C.registro_corridas([tmp_path])
    assert len(r) == 8 and (r.sesiones == 1).all()


def test_efectos_mixtos_recupera_diferencia():
    rng = np.random.default_rng(0)
    semanas = pd.date_range("2025-01-06", periods=20, freq="7D")
    filas = []
    for m, ef in (("cnn", 0.0), ("tft", -0.01), ("mlp", 0.0)):
        for s in range(1, 5):
            for i, w in enumerate(semanas):
                base = 0.3 + 0.05 * np.sin(i)
                for k in range(5):
                    y = rng.normal()
                    filas.append({"fila": i * 5 + k, "semana_t1": w, "y_real": y,
                                  "y_pred": y - (base + ef + rng.normal(0, 0.002)), "modelo": m, "semilla": s})
    df = pd.DataFrame(filas)
    r = C.efectos_mixtos(df, ["cnn", "tft", "mlp"])
    con = r["contrastes"].set_index("modelo")
    assert abs(con.loc["tft", "diferencia"] + 0.01) < 0.003
    v = r["varianza"].set_index("componente").proporcion
    assert v["semana"] > v["semilla"]


def test_reproduccion_independiente(tmp_path):
    y = np.array([1.0, 2.0, 3.0])
    pd.DataFrame({"fila": [0, 1, 2], "semana_t1": pd.Timestamp("2025-01-06"), "y_real": y,
                  "y_pred": np.float32(y + 0.5)}).to_parquet(tmp_path / "cnn_s1.parquet")
    tabla = pd.DataFrame({"mae_media": [0.5]}, index=pd.Index(["cnn"], name="modelo"))
    met = pd.DataFrame({"modelo": ["cnn"], "semilla": [1], "mae": [0.5]})
    r = C.reproduccion_independiente(tmp_path, tabla, met)
    assert r["corridas"] == 1 and r["max_dif_tabla"] < 1e-9
