"""Corre un modelo en un bloque de validación, de los datos al registro.

Pasos de cada corrida:

1. Dentro del entrenamiento del bloque, separa el último bloque interno para la parada temprana.
2. Ajusta escalado y vocabularios solo con las filas que entrenan los pesos.
3. Entrena, o retoma el checkpoint.
4. Evalúa una vez en el bloque externo y guarda predicciones, curvas, tiempos y métricas.

Nunca toca 2025: el panel de `cargar_panel()` no lo contiene.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from torch import nn

from config import SALIDA, VENTANA_PROVISIONAL
from datos import pliegues_externos, pliegues_internos
from entrenamiento import (ConfigEntrenamiento, ResultadoEntrenamiento, TensoresVentanas, elegir_dispositivo,
                           entorno, entrenar, fijar_semillas, predecir)
from metricas import escala_mase, evaluar
from salidas import actualizar_csv, guardar_predicciones
from ventanas import ConjuntoVentanas, Transformador, construir_conjunto


@dataclass
class DatosPliegue:
    """Los tres conjuntos de un bloque de validación."""

    entrenamiento: ConjuntoVentanas  # entrena los pesos
    parada: ConjuntoVentanas         # decide la parada temprana
    validacion: ConjuntoVentanas     # bloque externo: se evalúa una vez, al final
    escala_mase: float
    dimensiones: dict                # lo que necesita un modelo para construirse


def preparar_pliegue(p: pd.DataFrame, pliegue: int, ventana: int = VENTANA_PROVISIONAL) -> DatosPliegue:
    """Prepara un bloque de validación.

    Parameters
    ----------
    p : panel con `y_rezago`.
    pliegue : bloque externo, de 1 a 4.
    ventana : semanas de historia, incluida t.
    """
    externo_tr, externo_va = pliegues_externos(p)[pliegue - 1]
    interno_tr, interno_va = pliegues_internos(p["semana_t1"].iloc[externo_tr])[-1]
    filas_tr, filas_parada = externo_tr[interno_tr], externo_tr[interno_va]

    transformador = Transformador().ajustar(p, filas_tr)
    din = transformador.dinamicas(p)
    return DatosPliegue(
        entrenamiento=construir_conjunto(p, filas_tr, transformador, ventana, din),
        parada=construir_conjunto(p, filas_parada, transformador, ventana, din),
        validacion=construir_conjunto(p, externo_va, transformador, ventana, din),
        escala_mase=escala_mase(p, filas_tr),
        dimensiones={"ventana": ventana, "n_dinamicas": din.shape[1],
                     "n_estaticas": len(transformador.media_est),
                     "cardinalidades": transformador.cardinalidades()},
    )


def registrar_corrida(cfg: ConfigEntrenamiento, resultado: ResultadoEntrenamiento, metricas: dict,
                      segundos_inferencia: float, datos: DatosPliegue, salida: Path) -> None:
    """Guarda el registro completo de la corrida y actualiza la tabla de métricas."""
    carpeta = Path(salida) / "resultados" / "corridas"
    carpeta.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(resultado.curvas).to_csv(carpeta / f"{cfg.id}_curvas.csv", index=False)
    (carpeta / f"{cfg.id}.json").write_text(json.dumps({
        "config": asdict(cfg),
        "dimensiones": datos.dimensiones,
        "filas": {"entrenamiento": len(datos.entrenamiento), "parada": len(datos.parada),
                  "validacion": len(datos.validacion)},
        "metricas_validacion": metricas,
        "parametros": resultado.parametros,
        "epocas": resultado.epocas,
        "mejor_epoca": resultado.mejor_epoca,
        "mejor_perdida_parada": resultado.mejor_validacion,
        "segundos_entrenamiento": resultado.segundos,
        "segundos_inferencia": segundos_inferencia,
        "sesiones": resultado.sesiones,
        "entorno_evaluacion": entorno(),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ultima = resultado.sesiones[-1]
    actualizar_csv(Path(salida) / "resultados" / "metricas_por_corrida.csv", pd.DataFrame([{
        "corrida": cfg.id, "modelo": cfg.modelo, "pliegue": cfg.pliegue, "semilla": cfg.semilla,
        **metricas, "parametros": resultado.parametros, "epocas": resultado.epocas,
        "mejor_epoca": resultado.mejor_epoca, "segundos_entrenamiento": resultado.segundos,
        "segundos_inferencia": segundos_inferencia, "gpu": ultima["gpu"], "commit": ultima["commit"],
    }]), clave=["corrida"])


def correr_pliegue(fabrica: Callable[[dict], nn.Module], cfg: ConfigEntrenamiento, p: pd.DataFrame,
                   ventana: int = VENTANA_PROVISIONAL, salida: Path = SALIDA,
                   dispositivo=None) -> dict:
    """Entrena un modelo en un bloque, lo evalúa y registra todo.

    Parameters
    ----------
    fabrica : recibe las dimensiones de `DatosPliegue` y devuelve el modelo.
    cfg : configuración de la corrida; `cfg.pliegue` dice qué bloque usar.
    p : panel con `y_rezago`.
    ventana : semanas de historia.
    salida : carpeta base; en Colab, la de Drive.

    Returns
    -------
    Las métricas de validación de la corrida.
    """
    dispositivo = dispositivo if dispositivo is not None else elegir_dispositivo()
    datos = preparar_pliegue(p, cfg.pliegue, ventana)
    fijar_semillas(cfg.semilla, cfg.determinismo_estricto)
    modelo = fabrica(datos.dimensiones)
    resultado = entrenar(modelo, cfg, datos.entrenamiento, datos.parada,
                         Path(salida) / "checkpoints", dispositivo)

    tensores = TensoresVentanas(datos.validacion, dispositivo)
    inicio = time.perf_counter()
    pred = predecir(modelo, tensores, cfg.tamano_lote_evaluacion)
    segundos_inferencia = time.perf_counter() - inicio

    v = datos.validacion
    metricas = evaluar(v.y, pred.astype(np.float64), datos.escala_mase)
    guardar_predicciones(cfg.modelo, cfg.semilla, v.fila, v.semana_t1, v.y, pred, salida)
    registrar_corrida(cfg, resultado, metricas, segundos_inferencia, datos, salida)
    return metricas
