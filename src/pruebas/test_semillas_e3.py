import pytest

import semillas_e3 as S


def test_familia_completa_con_las_configuraciones_de_las_definitivas():
    f, c = S.fabricas_y_configuraciones()
    top10 = {"patchtst", "tft", "itransformer", "dlinear", "nbeats", "nhits", "transformer", "tcn", "gru", "rnn"}
    assert set(f) == top10 | {"mlp_e2", "lineal", "mlp", "cnn", "lstm"}
    assert set(c) == set(f)
    assert all(c[m]["tasa_aprendizaje"] > 0 for m in c)


def test_no_repite_semillas_ya_evaluadas(tmp_path):
    f, c = S.fabricas_y_configuraciones()
    with pytest.raises(ValueError):
        S.correr(tmp_path, f, c, ["cnn"], semillas=[8, 9])


def test_orden_empieza_por_las_rapidas():
    o = S.orden(["tft", "cnn", "dlinear", "lineal"])
    assert o == ["lineal", "cnn", "dlinear", "tft"]
