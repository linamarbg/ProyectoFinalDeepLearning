"""Estudio piloto: variabilidad de la métrica primaria y número de ejecuciones necesario.

Uso, cuando ya existan las corridas del piloto en resultados/metricas_por_corrida.csv:
    python3 src/piloto.py --delta <δ> --pliegue 4 --modelos a,b,c

Escribe `resultados/piloto_por_modelo.csv` y `resultados/piloto_por_par.csv`.

El número de ejecuciones usa la aproximación normal que pide el enunciado:
R ≈ (z_{1-α/2} + z_{1-β})² σ_d² / δ². Con pocas semillas se queda algo corta frente a la t exacta
de estadistica/comparacion.py, y por eso `corridas_requeridas` nunca baja de 6: con 5, el Wilcoxon
bilateral no puede llegar a p < 0,05.
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from config import SALIDA

MIN_SEMILLAS_PILOTO = 5
MIN_CORRIDAS = 6
ALFA = 0.05
POTENCIA = 0.80


def _z_total(alfa: float = ALFA, potencia: float = POTENCIA) -> float:
    return float(stats.norm.ppf(1 - alfa / 2) + stats.norm.ppf(potencia))


def corridas_aproximadas(sigma_d: float, delta: float, alfa: float = ALFA, potencia: float = POTENCIA) -> float:
    """Calcula R para detectar δ con la potencia dada, con la aproximación normal."""
    return (_z_total(alfa, potencia) * sigma_d / delta) ** 2


def diferencia_minima_detectable(sigma_d: float, n: int, alfa: float = ALFA, potencia: float = POTENCIA) -> float:
    """Calcula la menor diferencia que `n` ejecuciones pareadas detectan con la potencia dada."""
    return _z_total(alfa, potencia) * sigma_d / math.sqrt(n)


def resumir_piloto(metricas: pd.DataFrame, delta: float, pliegue: int,
                   modelos: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resume el piloto por modelo y por par de modelos, con el MAE como métrica primaria.

    Parameters
    ----------
    metricas : tabla de `resultados/metricas_por_corrida.csv`.
    delta : margen de relevancia práctica, ya declarado.
    pliegue : bloque de validación del piloto.
    modelos : los tres modelos base.

    Returns
    -------
    (resumen por modelo, resumen por par). Los pares se emparejan por semilla.

    Raises
    ------
    ValueError
        Si algún modelo tiene menos de 5 semillas, o si `delta` no es positivo.
    """
    if delta <= 0:
        raise ValueError("delta debe ser positivo.")
    t = metricas[(metricas["pliegue"] == pliegue) & metricas["modelo"].isin(modelos)]
    tabla = t.pivot(index="semilla", columns="modelo", values="mae")

    por_modelo = []
    for m in modelos:
        mae = tabla[m].dropna() if m in tabla else pd.Series(dtype=float)
        if len(mae) < MIN_SEMILLAS_PILOTO:
            raise ValueError(f"{m} tiene {len(mae)} semillas; el piloto exige al menos {MIN_SEMILLAS_PILOTO}.")
        media, desvio = float(mae.mean()), float(mae.std(ddof=1))
        por_modelo.append({"modelo": m, "semillas": len(mae), "mae_media": media, "mae_de": desvio,
                           "mae_cv": desvio / media})

    por_par = []
    for a, b in itertools.combinations(modelos, 2):
        d = (tabla[a] - tabla[b]).dropna()
        sigma_d = float(d.std(ddof=1))
        r = corridas_aproximadas(sigma_d, delta)
        mde = diferencia_minima_detectable(sigma_d, len(d))
        # Shapiro no está definido si las diferencias son idénticas.
        varia = sigma_d > 1e-12
        shapiro_p = float(stats.shapiro(d).pvalue) if len(d) >= 3 and varia else float("nan")
        por_par.append({
            "a": a, "b": b, "semillas_pareadas": len(d), "dif_media": float(d.mean()), "sigma_d": sigma_d,
            "delta": delta, "delta_sobre_sigma_d": delta / sigma_d if varia else float("inf"),
            "corridas_aproximadas": r, "corridas_requeridas": max(math.ceil(r), MIN_CORRIDAS),
            "mde_con_piloto": mde, "mde_supera_delta": mde > delta, "shapiro_p": shapiro_p,
        })
    return pd.DataFrame(por_modelo), pd.DataFrame(por_par)


def correr_piloto(fabricas: dict[str, Callable], configuraciones: dict[str, dict], semillas: list[int],
                  pliegue: int, p: pd.DataFrame, salida: Path = SALIDA) -> None:
    """Corre cada modelo con cada semilla en un bloque de validación.

    Una corrida ya terminada no se repite y una cortada se retoma, así que basta volver a llamarla.

    Parameters
    ----------
    fabricas : modelo -> función que recibe las dimensiones y devuelve el `nn.Module`.
    configuraciones : modelo -> argumentos de `ConfigEntrenamiento`, sin modelo, semilla ni pliegue.
    semillas : al menos 5, las mismas para todos los modelos.
    pliegue : bloque de validación, de 1 a 4.
    p : panel de `cargar_panel`.
    salida : carpeta base; en Colab, la de Drive.
    """
    if len(semillas) < MIN_SEMILLAS_PILOTO:
        raise ValueError(f"El piloto exige al menos {MIN_SEMILLAS_PILOTO} semillas.")
    from correr import correr_pliegue
    from entrenamiento import ConfigEntrenamiento

    for modelo, semilla in itertools.product(fabricas, semillas):
        cfg = ConfigEntrenamiento(modelo=modelo, semilla=semilla, pliegue=pliegue, **configuraciones[modelo])
        correr_pliegue(fabricas[modelo], cfg, p, salida=salida)


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--delta", type=float, required=True)
    args.add_argument("--pliegue", type=int, required=True)
    args.add_argument("--modelos", required=True, help="separados por comas")
    a = args.parse_args()

    carpeta = Path(SALIDA) / "resultados"
    metricas = pd.read_csv(carpeta / "metricas_por_corrida.csv")
    por_modelo, por_par = resumir_piloto(metricas, a.delta, a.pliegue, a.modelos.split(","))
    por_modelo.to_csv(carpeta / "piloto_por_modelo.csv", index=False)
    por_par.to_csv(carpeta / "piloto_por_par.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(por_modelo.round(5).to_string(index=False))
        print(por_par.round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
