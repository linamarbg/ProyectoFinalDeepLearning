"""Mide el costo de la búsqueda de arquitectura de la sección 14 antes de lanzarla.

Uso, en Colab con GPU:
    python src/medir_fase1.py --salida "$DIR_SALIDA" --epocas 3

Entrena 9 arquitecturas del espacio por familia (MLP, LSTM, GRU y CNN) durante unas pocas épocas,
con datos sintéticos del tamaño del bloque de búsqueda de k4 (los de `medir_tiempo.py`) y lote de
512. Con esos tiempos ajusta, por familia, una regresión de los segundos por época sobre la suma de
los anchos, la suma de sus cuadrados y los productos entre capas vecinas, y la usa para estimar el
costo de las 1.000 arquitecturas.

Escribe en la carpeta de salida:
* `resultados/tiempos_fase1.csv`: una fila por arquitectura medida y época.
* `resultados/costo_busqueda_arquitectura.csv`: por familia, las horas de la fase 1 si cada
  arquitectura llegara al tope de épocas de la fase 1, y las de la fase 2 si cada finalista llegara
  al tope de épocas completo. Son cotas superiores: la parada temprana las reduce.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from arquitecturas import FAMILIAS, construir, enumerar, identificador
from config import CANALES, SALIDA, VENTANA
from entrenamiento import ConfigEntrenamiento, contar_parametros, elegir_dispositivo, entorno, entrenar, fijar_semillas
from medir_tiempo import (CARDINALIDADES_K4, FILAS_ENTRENAMIENTO, FILAS_PARADA, N_COVARIABLES, TAMANO_LOTE,
                          conjunto_sintetico)

PATRON_MEDIDO = (0, 1, 0)   # el dropout casi no cambia el tiempo
ANCHOS_MEDIDOS = [(16, 16, 16), (32, 32, 32), (64, 64, 64), (128, 128, 128), (256, 256, 256),
                  (16, 64, 256), (256, 64, 16), (256, 16, 256), (16, 256, 16)]
EPOCAS_FASE1 = 25          # 25 % del tope de 100, con la misma paciencia
EPOCAS_FASE2 = 100
FINALISTAS = 20            # k; más la arquitectura de referencia
SEMILLAS_FASE2 = 5


def rasgos(anchos: pd.DataFrame) -> np.ndarray:
    """Variables de la regresión del tiempo: constante, Σw, Σw² y productos de capas vecinas."""
    w = anchos[["w1", "w2", "w3"]].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(w)), w.sum(1), (w ** 2).sum(1), w[:, 0] * w[:, 1] + w[:, 1] * w[:, 2]])


def medir(salida: Path, epocas: int, familias=FAMILIAS) -> pd.DataFrame:
    dispositivo = elegir_dispositivo()
    gpu = entorno()["gpu"]
    d = {"ventana": VENTANA, "n_canales": len(CANALES), "n_covariables": N_COVARIABLES,
         "cardinalidades": CARDINALIDADES_K4}
    tr = conjunto_sintetico(FILAS_ENTRENAMIENTO, CARDINALIDADES_K4, 1)
    pa = conjunto_sintetico(FILAS_PARADA, CARDINALIDADES_K4, 2)
    checkpoints = salida / "checkpoints" / "tiempos_fase1"
    shutil.rmtree(checkpoints, ignore_errors=True)
    filas = []
    for familia in familias:
        for anchos in ANCHOS_MEDIDOS:
            fijar_semillas(0)
            modelo = construir(familia, d, anchos, PATRON_MEDIDO)
            nombre = identificador(anchos, PATRON_MEDIDO)
            cfg = ConfigEntrenamiento(modelo=f"t1_{familia}_{nombre}", semilla=0, pliegue=4, tasa_aprendizaje=1e-3,
                                      tamano_lote=TAMANO_LOTE, max_epocas=epocas, paciencia=epocas + 1)
            marcas = [time.perf_counter()]
            r = entrenar(modelo, cfg, tr, pa, checkpoints, dispositivo,
                         al_terminar_epoca=lambda e, f: marcas.append(time.perf_counter()))
            for curva, antes, despues in zip(r.curvas, marcas, marcas[1:]):
                filas.append({"familia": familia, "arquitectura": nombre, "w1": anchos[0], "w2": anchos[1],
                              "w3": anchos[2], "parametros": contar_parametros(modelo), "epoca": curva["epoca"],
                              "segundos": curva["segundos"], "segundos_con_checkpoint": despues - antes, "gpu": gpu})
            print(f"{familia} {nombre}: {[round(c['segundos'], 1) for c in r.curvas]} s por época", flush=True)
    return pd.DataFrame(filas)


def estimar(tabla: pd.DataFrame, epocas_fase1: int = EPOCAS_FASE1, epocas_fase2: int = EPOCAS_FASE2,
            k: int = FINALISTAS, semillas: int = SEMILLAS_FASE2) -> pd.DataFrame:
    """Cota superior de horas por familia, con la regresión ajustada a las arquitecturas medidas."""
    sin_primera = tabla[tabla["epoca"] > 1] if (tabla["epoca"] > 1).any() else tabla
    medidas = sin_primera.groupby(["familia", "arquitectura", "w1", "w2", "w3"], as_index=False)[
        "segundos_con_checkpoint"].median()
    espacio = enumerar()
    filas = []
    for familia, g in medidas.groupby("familia", sort=False):
        coef, *_ = np.linalg.lstsq(rasgos(g), g["segundos_con_checkpoint"].to_numpy(), rcond=None)
        por_epoca = np.clip(rasgos(espacio) @ coef, g["segundos_con_checkpoint"].min(), None)
        media = float(por_epoca.mean())
        filas.append({"familia": familia, "segundos_epoca_medio": media,
                      "segundos_epoca_min": float(por_epoca.min()), "segundos_epoca_max": float(por_epoca.max()),
                      "horas_fase1_tope": len(espacio) * epocas_fase1 * media / 3600,
                      "horas_fase2_tope": (k + 1) * semillas * epocas_fase2 * media / 3600,
                      "epocas_fase1": epocas_fase1, "epocas_fase2": epocas_fase2, "finalistas": k,
                      "semillas_fase2": semillas, "arquitecturas_medidas": len(g)})
    return pd.DataFrame(filas)


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--epocas", type=int, default=3)
    args.add_argument("--familias", default=",".join(FAMILIAS))
    a = args.parse_args()
    resultados = a.salida / "resultados"
    resultados.mkdir(parents=True, exist_ok=True)
    tabla = medir(a.salida, a.epocas, a.familias.split(","))
    tabla.to_csv(resultados / "tiempos_fase1.csv", index=False)
    costo = estimar(tabla)
    costo.to_csv(resultados / "costo_busqueda_arquitectura.csv", index=False)
    with pd.option_context("display.width", 200):
        print(costo.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
