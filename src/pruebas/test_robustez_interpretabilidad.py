import numpy as np
import pandas as pd
import pytest

import robustez_interpretabilidad as R
from config import CANALES, CATEGORICAS
from ventanas import ConjuntoVentanas


def _conjunto(n=200, semilla=0):
    rng = np.random.default_rng(semilla)
    k = len(R.nombres_covariables())
    return ConjuntoVentanas(x=rng.random((n, 4, len(CANALES))).astype(np.float32),
                            covariables=rng.standard_normal((n, k)).astype(np.float32),
                            categoricas=rng.integers(1, 5, (n, len(CATEGORICAS))),
                            y=rng.random(n), fila=np.arange(n),
                            semana_t1=np.repeat(np.datetime64("2024-01-01"), n))


def test_permutar_solo_cambia_la_entrada_pedida_y_conserva_sus_valores():
    c = _conjunto()
    p = R.permutar(c, [("covariables", 3)], np.random.default_rng(1))
    assert not np.array_equal(p.covariables[:, 3], c.covariables[:, 3])
    assert np.array_equal(np.sort(p.covariables[:, 3]), np.sort(c.covariables[:, 3]))
    otras = [j for j in range(c.covariables.shape[1]) if j != 3]
    assert np.array_equal(p.covariables[:, otras], c.covariables[:, otras])
    assert np.array_equal(p.x, c.x) and np.array_equal(p.categoricas, c.categoricas)
    assert np.array_equal(p.y, c.y)


def test_perturbar_no_toca_indicadores_ni_el_original():
    c = _conjunto()
    original = c.covariables.copy()
    for tipo in R.SEVERIDADES:
        p = R.perturbar(c, tipo, 0.5, np.random.default_rng(2))
        n_esc = p.covariables.shape[1] - 4
        assert np.array_equal(p.covariables[:, n_esc:], c.covariables[:, n_esc:])
        assert not np.array_equal(p.covariables[:, :n_esc], c.covariables[:, :n_esc])
    assert np.array_equal(c.covariables, original)
    f = R.perturbar(c, "faltantes", 0.25, np.random.default_rng(3))
    assert 0.2 < (f.covariables[:, :-4] == 0).mean() < 0.3


def test_analizar_con_un_modelo_que_solo_usa_una_covariable():
    c = _conjunto()
    c.y = c.covariables[:, 0].astype(np.float64)

    def mae(conj):
        return float(np.abs(conj.y - conj.covariables[:, 0]).mean())

    r = pd.DataFrame(R.analizar(mae, c, "tft", 1, np.random.default_rng(0)))
    imp = r[r["analisis"] == "importancia"].set_index("variable")["delta"]
    assert imp.idxmax() == R.nombres_covariables()[0]
    assert (imp.drop(R.nombres_covariables()[0]) == 0).all()
    assert set(r.loc[r["analisis"] == "ablacion", "variable"]) == {"ventana", "covariables", "categoricas"}


def test_buscar_checkpoint_exige_uno_solo_de_etapa_1(tmp_path):
    for r in ("e1", "e2"):
        (tmp_path / r / "checkpoints" / "reentrenamiento").mkdir(parents=True)
    (tmp_path / "e1" / "checkpoints" / "reentrenamiento" / "cnn_p0_s1.pt").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        R.buscar_checkpoint([tmp_path / "e1", tmp_path / "e2"], "cnn_p0_s1")
    (tmp_path / "e1" / "checkpoints" / "cnn_p0_s1.pt").write_bytes(b"")
    assert R.buscar_checkpoint([tmp_path / "e1", tmp_path / "e2"], "cnn_p0_s1").parent.name == "checkpoints"
