import numpy as np
import pandas as pd

import conjuntos_adicionales as C


def _series(largos, negativa=None):
    v = [np.ones(n) for n in largos]
    if negativa is not None:
        v[negativa][3] = -1.0
    return pd.DataFrame({"serie": [f"T{i}" for i in range(len(v))], "inicio": None, "valores": v})


def test_reglas_de_largo_y_negativos():
    r = C.seleccionar("m4_semanal", _series([C.MIN_SEMANAS - 1, C.MIN_SEMANAS, 500], negativa=2))
    assert r["incluida"].tolist() == [False, True, False]
    assert r["motivo"].tolist()[2] == "valores negativos"


def test_muestra_de_dominick_fija_y_del_tamano_preregistrado():
    s = _series([C.MIN_SEMANAS] * (C.N_DOMINICK + 50))
    a, b = C.seleccionar("dominick", s), C.seleccionar("dominick", s)
    assert a["incluida"].sum() == C.N_DOMINICK
    assert a["incluida"].equals(b["incluida"])


def test_tsf_lee_inicio_y_faltantes(tmp_path):
    f = tmp_path / "x.tsf"
    f.write_text("# x\n@relation X\n@data\nT1:2000-01-01 00-00-00:1,2,?\nT2:3,4\n")
    d = C.leer_tsf(f)
    assert d["inicio"].tolist() == ["2000-01-01 00-00-00", None]
    assert np.isnan(d["valores"][0][2]) and d["largo"].tolist() == [3, 2]
