import numpy as np
import pytest

import config
import sensibilidad_sin_nacional as S
import ventanas
from ventanas import Transformador


def test_quita_una_columna_y_la_devuelve_al_salir(panel_sintetico):
    p = panel_sintetico
    filas = np.arange(len(p))
    completas = Transformador().ajustar(p, filas).covariables(p).shape[1]
    with S.sin_covariable() as reducida:
        assert S.VARIABLE not in reducida and S.VARIABLE not in ventanas.COVARIABLES
        assert len(reducida) == len(config.COVARIABLES) and len(reducida) == 23
        sin = Transformador().ajustar(p, filas).covariables(p).shape[1]
    assert sin == completas - 1
    assert S.VARIABLE in config.COVARIABLES and ventanas.COVARIABLES is config.COVARIABLES


def test_restaura_la_lista_aunque_falle():
    with pytest.raises(RuntimeError):
        with S.sin_covariable():
            raise RuntimeError("corte")
    assert S.VARIABLE in config.COVARIABLES and S.VARIABLE in ventanas.COVARIABLES


def test_rechaza_columnas_que_no_estan_o_llevan_indicador():
    with pytest.raises(ValueError):
        with S.sin_covariable("no_existe"):
            pass
    with pytest.raises(ValueError):
        with S.sin_covariable("frac_caida_mpio_t"):
            pass


def test_no_escribe_en_la_carpeta_de_la_definitiva(tmp_path):
    with pytest.raises(ValueError):
        S.exigir_salida_propia(tmp_path / "definitiva_e2_a")
    S.exigir_salida_propia(tmp_path / "sensibilidad_sin_nacional")


def test_corre_los_tres_mejores_con_menos_semillas():
    assert S.MODELOS == ["tft", "transformer", "patchtst"]
    assert S.SEMILLAS == [1, 2, 3]
