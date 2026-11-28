"""Pruebas de experiments/tabla_maestra.py."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tabla_maestra as T  # noqa: E402


def test_cuenta_lo_que_hay_y_marca_lo_que_falta(tmp_path):
    (tmp_path / "r").mkdir()
    pd.DataFrame({"modelo": ["a", "a", "b"], "semilla": [1, 2, 1], "gpu": ["T4"] * 3,
                  "commit": ["x", "x", "y"]}).to_csv(tmp_path / "r" / "m.csv", index=False)
    hecho = T.resumir(T.Experimento("X", "E3", "p", "r/m.csv"), tmp_path)
    assert (hecho["estado"], hecho["filas"], hecho["modelos"], hecho["semillas"]) == ("hecho", 3, 2, 2)
    assert hecho["gpu"] == "T4" and hecho["commits"] == "x, y"
    assert T.resumir(T.Experimento("Y", "E3", "p", "r/no.csv"), tmp_path)["estado"] == "pendiente"


def test_los_ids_no_se_repiten_y_la_tabla_del_repo_se_arma():
    ids = [e.id for e in T.EXPERIMENTOS]
    assert len(ids) == len(set(ids))
    md = T.a_markdown(T.tabla())
    assert md.count("\n| E") == len(ids)
