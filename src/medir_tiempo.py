"""Mide cuántos segundos tarda una época de cada modelo, para fijar el presupuesto de la búsqueda.

Uso, en Colab con GPU:
    python src/medir_tiempo.py --salida "$DIR_SALIDA" --epocas 3

Usa datos sintéticos con el tamaño del pliegue k4, que es donde se hace la búsqueda: 364.214
ventanas de entrenamiento y 129.922 de parada temprana, con la forma real de cada entrada. El tiempo
de una época no depende de los valores, así que no hace falta el panel. Corre cada modelo con su
configuración más pequeña, la intermedia (64 unidades y 2 capas) y la más grande del espacio de
búsqueda, con lote de 512, el bucle de `entrenamiento.py` y sus checkpoints.

Escribe `resultados/tiempos_por_epoca.csv` en la carpeta de salida. La primera época incluye el
calentamiento de la GPU; el resumen usa la mediana de las demás.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import CANALES, SALIDA, VENTANA
from entrenamiento import ConfigEntrenamiento, contar_parametros, elegir_dispositivo, entorno, entrenar, fijar_semillas
from modelos import CARDINALIDADES_ENTRENAMIENTO, construir
from ventanas import ConjuntoVentanas

FILAS_ENTRENAMIENTO = 364_214   # pliegue k4, sin el bloque interno de parada
FILAS_PARADA = 129_922
N_COVARIABLES = 33
CARDINALIDADES_K4 = [30, 31, 865, 9]   # mercado, depto_origen, cod_mpio, grupo_dom
TAMANO_LOTE = 512

# (modelo, unidades, capas): mínimo, intermedio y máximo del espacio de búsqueda.
CONFIGURACIONES = [("mlp", 32, 2), ("mlp", 64, 2), ("mlp", 128, 3),
                   ("cnn", 32, 2), ("cnn", 64, 2), ("cnn", 128, 3),
                   ("lstm", 32, 1), ("lstm", 64, 2), ("lstm", 128, 2)]


def conjunto_sintetico(n: int, cardinalidades: list[int], semilla: int) -> ConjuntoVentanas:
    """Arma un conjunto con la forma y los tipos de `ventanas.construir_conjunto`."""
    rng = np.random.default_rng(semilla)
    return ConjuntoVentanas(
        x=rng.standard_normal((n, VENTANA, len(CANALES)), dtype=np.float32),
        covariables=rng.standard_normal((n, N_COVARIABLES), dtype=np.float32),
        categoricas=np.stack([rng.integers(0, c, n) for c in cardinalidades], axis=1).astype(np.int64),
        y=rng.standard_normal(n),
        fila=np.arange(n),
        semana_t1=np.zeros(n, dtype="datetime64[ns]"),
    )


def medir(salida: Path, epocas: int, configuraciones=CONFIGURACIONES, filas_tr: int = FILAS_ENTRENAMIENTO,
          filas_parada: int = FILAS_PARADA) -> pd.DataFrame:
    """Entrena cada configuración `epocas` épocas y devuelve una fila por época."""
    dispositivo = elegir_dispositivo()
    gpu = entorno()["gpu"]
    dimensiones = {"ventana": VENTANA, "n_canales": len(CANALES), "n_covariables": N_COVARIABLES,
                   "cardinalidades": CARDINALIDADES_K4}
    tr = conjunto_sintetico(filas_tr, CARDINALIDADES_K4, 1)
    pa = conjunto_sintetico(filas_parada, CARDINALIDADES_K4, 2)
    checkpoints = salida / "checkpoints" / "tiempos"
    shutil.rmtree(checkpoints, ignore_errors=True)   # solo la subcarpeta de esta medición

    filas = []
    for nombre, unidades, capas in configuraciones:
        fijar_semillas(0)
        modelo = construir(nombre, dimensiones, unidades, capas, 0.1)
        cfg = ConfigEntrenamiento(modelo=f"tiempo_{nombre}_{unidades}x{capas}", semilla=0, pliegue=4,
                                  tasa_aprendizaje=1e-3, tamano_lote=TAMANO_LOTE, max_epocas=epocas,
                                  paciencia=epocas + 1)
        marcas = [time.perf_counter()]
        resultado = entrenar(modelo, cfg, tr, pa, checkpoints, dispositivo,
                             al_terminar_epoca=lambda epoca, fila: marcas.append(time.perf_counter()))
        for curva, antes, despues in zip(resultado.curvas, marcas, marcas[1:]):
            filas.append({"modelo": nombre, "unidades": unidades, "capas": capas,
                          "parametros": contar_parametros(modelo), "epoca": curva["epoca"],
                          "segundos": curva["segundos"], "segundos_con_checkpoint": despues - antes,
                          "filas_entrenamiento": filas_tr, "filas_parada": filas_parada,
                          "tamano_lote": TAMANO_LOTE, "dispositivo": str(dispositivo), "gpu": gpu})
        print(f"{nombre} {unidades}x{capas}: {[round(c['segundos'], 1) for c in resultado.curvas]} s por época")
    return pd.DataFrame(filas)


def resumir(tabla: pd.DataFrame) -> pd.DataFrame:
    """Mediana de los segundos por época sin la primera, por configuración."""
    sin_primera = tabla[tabla["epoca"] > 1] if (tabla["epoca"] > 1).any() else tabla
    return (sin_primera.groupby(["modelo", "unidades", "capas", "parametros"], sort=False)
            [["segundos", "segundos_con_checkpoint"]].median().reset_index())


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--salida", type=Path, default=Path(SALIDA))
    args.add_argument("--epocas", type=int, default=3)
    a = args.parse_args()
    tabla = medir(a.salida, a.epocas)
    destino = a.salida / "resultados" / "tiempos_por_epoca.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(destino, index=False)
    with pd.option_context("display.width", 160):
        print(resumir(tabla).round(2).to_string(index=False))
    print("Escrito", destino)
    return 0


if __name__ == "__main__":
    sys.exit(main())
