"""Pruebas de la regla para fijar λ."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bitacora_desarrollo as B  # noqa: E402


def _t(dif_fija, dif_sin):
    filas = []
    for k in (1, 2, 3):
        for s in range(1, 6):
            base = 0.29 - 0.004 * k
            filas += [{"variante": "original", "pliegue": k, "semilla": s, "mae": base},
                      {"variante": "fija", "pliegue": k, "semilla": s, "mae": base - dif_fija[k - 1]},
                      {"variante": "sin_regimen", "pliegue": k, "semilla": s, "mae": base - dif_sin[k - 1]}]
    return pd.DataFrame(filas)


def test_mantiene_lambda_si_el_original_gana_en_promedio_y_en_dos_bloques():
    assert B.decidir(_t([-1e-3, -1e-3, 2e-4], [-5e-4, -5e-4, -5e-4]))["mantiene_lambda"]


def test_no_mantiene_si_pierde_frente_a_una_ablacion():
    assert not B.decidir(_t([-1e-3, -1e-3, -1e-3], [1e-4, 1e-4, -1e-5]))["mantiene_lambda"]


def test_no_decide_con_el_desarrollo_incompleto():
    t = _t([-1e-3] * 3, [-1e-3] * 3)
    r = B.decidir(t[t["semilla"] < 5])
    assert not r["completo"] and not r["mantiene_lambda"]
