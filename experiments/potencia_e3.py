"""Análisis de potencia del Entregable 3 (sección 8.7.2 del enunciado), con los datos del Entregable 2.

Mientras no exista el piloto del modelo original, la desviación de las diferencias pareadas por semilla
(σd) se toma de los 105 pares de modelos del E2 (`estadistica/resultados_e2/metricas_por_corrida.csv`,
8 semillas por modelo). Se informa con la mediana y con el máximo; el protocolo usa el máximo, que es
el caso conservador. Cuando el piloto del modelo original (al menos 5 semillas en la partición de
desarrollo) dé su σd frente a cada rival, se vuelve a correr con `--sd` antes de congelar el protocolo.

Potencia exacta de la t pareada bilateral (t no central) con nivel ajustado α' = α/m (Bonferroni, el
peor caso de Holm) para detectar una diferencia igual a δ. La potencia conjunta supone contrastes
independientes (producto de las potencias), como la cifra de referencia de la sección 8.5.

Uso:
    python experiments/potencia_e3.py [--m 15] [--sd 0.0021]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
DELTA = 0.0032
ALFA = 0.05
POTENCIA = 0.90


def sd_pares_e2() -> pd.Series:
    m = pd.read_csv(RAIZ / "estadistica" / "resultados_e2" / "metricas_por_corrida.csv")
    w = m.pivot(index="semilla", columns="modelo", values="mae")
    redes = [c for c in w.columns if w[c].notna().sum() >= 6]
    sd = {f"{a}-{b}": float((w[a] - w[b]).std(ddof=1)) for i, a in enumerate(redes) for b in redes[i + 1:]}
    return pd.Series(sd).sort_values()


def potencia(r: int, sd: float, m: int, delta: float = DELTA, alfa: float = ALFA) -> float:
    gl = r - 1
    t = stats.t.ppf(1 - alfa / m / 2, gl)
    ncp = delta * np.sqrt(r) / sd
    v = stats.nct.sf(t, gl, ncp) + stats.nct.cdf(-t, gl, ncp)
    if not np.isfinite(v):  # t no central inestable con ncp muy grande: la potencia es prácticamente 1
        v = stats.norm.sf(t - ncp)
    return float(min(1.0, v))


def semillas_necesarias(sd: float, m: int, objetivo: float = POTENCIA) -> int:
    r = 3
    while potencia(r, sd, m) < objetivo:
        r += 1
    return r


def mde(r: int, sd: float, m: int, objetivo: float = POTENCIA) -> float:
    """Diferencia mínima detectable con potencia `objetivo`."""
    lo, hi = 1e-6, 0.05
    for _ in range(80):
        mid = (lo + hi) / 2
        if potencia(r, sd, m, delta=mid) >= objetivo:
            hi = mid
        else:
            lo = mid
    return hi


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--m", type=int, default=15, help="contrastes de la familia confirmatoria")
    a.add_argument("--sd", type=float, help="σd del piloto del modelo original (si ya existe)")
    a.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "potencia_e3.json")
    x = a.parse_args()
    sds = sd_pares_e2()
    casos = {"mediana_e2": float(sds.median()), "maximo_e2": float(sds.max())}
    if x.sd:
        casos["piloto"] = x.sd
    res = {"delta": DELTA, "alfa": ALFA, "m": x.m, "alfa_ajustado": ALFA / x.m, "potencia_objetivo": POTENCIA,
           "pares_e2": int(sds.size), "par_sd_maximo": sds.index[-1], "casos": {}}
    for k, sd in casos.items():
        r = semillas_necesarias(sd, x.m)
        p10 = potencia(10, sd, x.m)
        res["casos"][k] = {"sd": sd, "semillas_para_090": r, "potencia_con_10": p10,
                           "potencia_conjunta_con_10": p10 ** x.m,
                           "potencia_con_r": potencia(max(r, 10), sd, x.m),
                           "potencia_conjunta_con_r": potencia(max(r, 10), sd, x.m) ** x.m,
                           "mde_con_10": mde(10, sd, x.m), "mde_con_r": mde(max(r, 10), sd, x.m)}
    x.salida.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
