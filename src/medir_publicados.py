"""Mide cuántos segundos tarda una época de los diez modelos del Top 10 del Entregable 2.

Uso, en Colab con GPU:
    python src/medir_publicados.py --salida "$DIR_SALIDA" --epocas 3

Igual que `medir_tiempo.py`: datos sintéticos con el tamaño del pliegue k4 (364.214 ventanas de
entrenamiento y 129.922 de parada), lote de 512 y el bucle de `entrenamiento.py` con sus
checkpoints. Sirve para saber si las corridas definitivas caben en la GPU disponible.

Escribe `resultados/tiempos_publicados.csv` en la carpeta de salida. La primera época incluye el
calentamiento de la GPU; el resumen usa la mediana de las demás.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

from config import CANALES, SALIDA, VENTANA
from salidas import actualizar_csv
from entrenamiento import ConfigEntrenamiento, contar_parametros, elegir_dispositivo, entorno, entrenar, fijar_semillas
from medir_tiempo import (CARDINALIDADES_K4, FILAS_ENTRENAMIENTO, FILAS_PARADA, N_COVARIABLES, TAMANO_LOTE,
                          conjunto_sintetico)
from modelos_publicados import MODELOS_E2, construir_e2


def medir(salida: Path, epocas: int, modelos=tuple(MODELOS_E2), filas_tr: int = FILAS_ENTRENAMIENTO,
          filas_parada: int = FILAS_PARADA) -> pd.DataFrame:
    """Entrena cada modelo `epocas` épocas y devuelve una fila por época."""
    dispositivo = elegir_dispositivo()
    gpu = entorno()["gpu"]
    dimensiones = {"ventana": VENTANA, "n_canales": len(CANALES), "n_covariables": N_COVARIABLES,
                   "cardinalidades": CARDINALIDADES_K4}
    tr = conjunto_sintetico(filas_tr, CARDINALIDADES_K4, 1)
    pa = conjunto_sintetico(filas_parada, CARDINALIDADES_K4, 2)
    checkpoints = Path(salida) / "checkpoints" / "tiempos_publicados"
    shutil.rmtree(checkpoints, ignore_errors=True)   # solo la subcarpeta de esta medición

    filas = []
    for nombre in modelos:
        fijar_semillas(0)
        modelo = construir_e2(nombre, dimensiones, 0.1)
        cfg = ConfigEntrenamiento(modelo=f"tiempo_{nombre}", semilla=0, pliegue=4, tasa_aprendizaje=1e-3,
                                  tamano_lote=TAMANO_LOTE, max_epocas=epocas, paciencia=epocas + 1)
        marcas = [time.perf_counter()]
        resultado = entrenar(modelo, cfg, tr, pa, checkpoints, dispositivo,
                             al_terminar_epoca=lambda epoca, fila: marcas.append(time.perf_counter()))
        for curva, antes, despues in zip(resultado.curvas, marcas, marcas[1:]):
            filas.append({"modelo": nombre, "parametros": contar_parametros(modelo), "epoca": curva["epoca"],
                          "segundos": curva["segundos"], "segundos_con_checkpoint": despues - antes,
                          "filas_entrenamiento": filas_tr, "filas_parada": filas_parada,
                          "tamano_lote": TAMANO_LOTE, "dispositivo": str(dispositivo), "gpu": gpu})
        print(f"{nombre}: {[round(c['segundos'], 1) for c in resultado.curvas]} s por época", flush=True)
    shutil.rmtree(checkpoints, ignore_errors=True)   # los de N-BEATS pesan cientos de MB
    return pd.DataFrame(filas)


def resumir(tabla: pd.DataFrame) -> pd.DataFrame:
    """Mediana de los segundos por época sin la primera, por modelo."""
    sin_primera = tabla[tabla["epoca"] > 1] if (tabla["epoca"] > 1).any() else tabla
    return (sin_primera.groupby(["modelo", "parametros"], sort=False)
            [["segundos", "segundos_con_checkpoint"]].median().reset_index())


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--epocas", type=int, default=3)
    args.add_argument("--modelos", nargs="+", default=MODELOS_E2, choices=MODELOS_E2)
    a = args.parse_args()
    print("Entorno:", entorno())
    tabla = medir(a.salida, a.epocas, a.modelos)
    destino = a.salida / "resultados" / "tiempos_publicados.csv"
    actualizar_csv(destino, tabla, clave=["modelo", "epoca"])   # conserva los modelos ya medidos
    with pd.option_context("display.width", 160):
        print(resumir(tabla).round(2).to_string(index=False))
    print("Escrito", destino)
    return 0


if __name__ == "__main__":
    sys.exit(main())
