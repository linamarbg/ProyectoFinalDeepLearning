"""Corre un modelo de los datos al registro: en un bloque de validación o en la prueba final.

Pasos de cada corrida:

1. Dentro del entrenamiento, separa el último bloque interno para la parada temprana.
2. Ajusta escalado y vocabularios solo con las filas que entrenan los pesos.
3. Entrena, o retoma el checkpoint.
4. Evalúa una vez y guarda predicciones, curvas, tiempos y métricas.

`correr_pliegue` nunca toca 2025: el panel de `cargar_panel()` no lo contiene. `correr_prueba` es la
única ruta que lo evalúa: verifica el hash y se niega a evaluar dos veces la misma corrida.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from torch import nn

from config import CANALES, FIN_TEST, FIN_TRAIN, INICIO_TEST, SALIDA, VENTANA
from congelar_prueba import verificar_hash
from datos import cargar_panel, pliegues_externos, pliegues_internos
from entrenamiento import (ConfigEntrenamiento, ResultadoEntrenamiento, TensoresVentanas, elegir_dispositivo,
                           entorno, entrenar, fijar_semillas, predecir)
from metricas import escala_mase, evaluar
from salidas import actualizar_csv, guardar_predicciones
from ventanas import ConjuntoVentanas, Transformador, construir_conjunto

PLIEGUE_PRUEBA = 0   # valor de `cfg.pliegue` en la corrida final


class PruebaYaEvaluada(RuntimeError):
    """Esta corrida ya evaluó el conjunto de prueba."""


@dataclass
class DatosPliegue:
    """Los tres conjuntos de una corrida."""

    entrenamiento: ConjuntoVentanas  # entrena los pesos
    parada: ConjuntoVentanas         # decide la parada temprana
    evaluacion: ConjuntoVentanas     # bloque externo o prueba: se evalúa una vez, al final
    escala_mase: float
    dimensiones: dict                # lo que necesita un modelo para construirse


def _armar(p: pd.DataFrame, filas_tr: np.ndarray, filas_parada: np.ndarray, filas_eval: np.ndarray,
           ventana: int, escala: float) -> DatosPliegue:
    """Ajusta el transformador con las filas de entrenamiento y arma los tres conjuntos."""
    transformador = Transformador().ajustar(p, filas_tr)
    entrenamiento = construir_conjunto(p, filas_tr, transformador, ventana)
    return DatosPliegue(
        entrenamiento=entrenamiento,
        parada=construir_conjunto(p, filas_parada, transformador, ventana),
        evaluacion=construir_conjunto(p, filas_eval, transformador, ventana),
        escala_mase=escala,
        dimensiones={"ventana": ventana, "n_canales": len(CANALES),
                     "n_covariables": entrenamiento.covariables.shape[1],
                     "cardinalidades": transformador.cardinalidades()},
    )


def preparar_pliegue(p: pd.DataFrame, pliegue: int, ventana: int = VENTANA) -> DatosPliegue:
    """Prepara un bloque de validación.

    Parameters
    ----------
    p : panel de `cargar_panel`.
    pliegue : bloque externo, de 1 a 4.
    ventana : semanas de historia, incluida t.
    """
    externo_tr, externo_va = pliegues_externos(p)[pliegue - 1]
    interno_tr, interno_va = pliegues_internos(p["semana_t1"].iloc[externo_tr])[-1]
    filas_tr, filas_parada = externo_tr[interno_tr], externo_tr[interno_va]
    return _armar(p, filas_tr, filas_parada, externo_va, ventana, escala_mase(p, filas_tr))


def preparar_prueba(p: pd.DataFrame, ventana: int = VENTANA) -> DatosPliegue:
    """Prepara la corrida final: entrena hasta el fin del entrenamiento y evalúa en 2025.

    Las filas del hueco no entrenan ni se evalúan, pero sí sirven de historia para las ventanas. La
    escala del MASE usa todo el entrenamiento, igual que estadistica/ejecutar_comparacion.py.
    """
    semana = p["semana_t1"]
    todo_tr = np.flatnonzero(semana <= FIN_TRAIN)
    prueba = np.flatnonzero((semana >= INICIO_TEST) & (semana <= FIN_TEST))
    interno_tr, interno_va = pliegues_internos(semana.iloc[todo_tr])[-1]
    return _armar(p, todo_tr[interno_tr], todo_tr[interno_va], prueba, ventana, escala_mase(p, todo_tr))


def registrar_corrida(cfg: ConfigEntrenamiento, resultado: ResultadoEntrenamiento, metricas: dict,
                      segundos_inferencia: float, datos: DatosPliegue, conjunto: str, salida: Path) -> None:
    """Guarda el registro completo de la corrida y actualiza la tabla de métricas."""
    carpeta = Path(salida) / "resultados" / "corridas"
    carpeta.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(resultado.curvas).to_csv(carpeta / f"{cfg.id}_curvas.csv", index=False)
    (carpeta / f"{cfg.id}.json").write_text(json.dumps({
        "config": asdict(cfg),
        "dimensiones": datos.dimensiones,
        "conjunto_evaluado": conjunto,
        "filas": {"entrenamiento": len(datos.entrenamiento), "parada": len(datos.parada),
                  "evaluacion": len(datos.evaluacion)},
        "metricas": metricas,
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
        "conjunto": conjunto, **metricas, "parametros": resultado.parametros,
        "epocas": resultado.epocas, "mejor_epoca": resultado.mejor_epoca,
        "segundos_entrenamiento": resultado.segundos, "segundos_inferencia": segundos_inferencia,
        "gpu": ultima["gpu"], "commit": ultima["commit"],
    }]), clave=["corrida"])


def _entrenar_y_evaluar(fabrica: Callable[[dict], nn.Module], cfg: ConfigEntrenamiento, datos: DatosPliegue,
                        conjunto: str, salida: Path, dispositivo,
                        antes_de_evaluar: Callable[[], None] | None = None) -> dict:
    """Entrena, evalúa una vez y registra."""
    dispositivo = dispositivo if dispositivo is not None else elegir_dispositivo()
    fijar_semillas(cfg.semilla, cfg.determinismo_estricto)
    modelo = fabrica(datos.dimensiones)
    resultado = entrenar(modelo, cfg, datos.entrenamiento, datos.parada,
                         Path(salida) / "checkpoints", dispositivo)
    if antes_de_evaluar is not None:
        antes_de_evaluar()

    tensores = TensoresVentanas(datos.evaluacion, dispositivo)
    inicio = time.perf_counter()
    pred = predecir(modelo, tensores, cfg.tamano_lote_evaluacion)
    segundos_inferencia = time.perf_counter() - inicio

    v = datos.evaluacion
    metricas = evaluar(v.y, pred.astype(np.float64), datos.escala_mase)
    guardar_predicciones(cfg.modelo, cfg.semilla, v.fila, v.semana_t1, v.y, pred, salida,
                         subcarpeta="prueba" if conjunto == "prueba" else "")
    registrar_corrida(cfg, resultado, metricas, segundos_inferencia, datos, conjunto, salida)
    return metricas


def correr_pliegue(fabrica: Callable[[dict], nn.Module], cfg: ConfigEntrenamiento, p: pd.DataFrame,
                   ventana: int = VENTANA, salida: Path = SALIDA,
                   dispositivo=None) -> dict:
    """Entrena un modelo en un bloque de validación, lo evalúa y registra todo.

    Parameters
    ----------
    fabrica : recibe las dimensiones de `DatosPliegue` y devuelve el modelo.
    cfg : configuración de la corrida; `cfg.pliegue` dice qué bloque usar.
    p : panel de `cargar_panel`.
    ventana : semanas de historia.
    salida : carpeta base; en Colab, la de Drive.

    Returns
    -------
    Las métricas de validación de la corrida.
    """
    datos = preparar_pliegue(p, cfg.pliegue, ventana)
    return _entrenar_y_evaluar(fabrica, cfg, datos, "validacion", salida, dispositivo)


def correr_prueba(fabrica: Callable[[dict], nn.Module], cfg: ConfigEntrenamiento, ventana: int = VENTANA,
                  salida: Path = SALIDA, dispositivo=None, confirmar: bool = False) -> dict:
    """Corrida definitiva: entrena con la configuración ya fijada y evalúa 2025 una sola vez.

    Antes de evaluar deja constancia en `resultados/evaluaciones_prueba.csv`. Por eso una falla
    durante la evaluación también consume el intento: repetirla exige borrar esa fila a mano y
    declararlo. Si la sesión se corta durante el entrenamiento, se puede retomar.

    Parameters
    ----------
    fabrica : recibe las dimensiones de `DatosPliegue` y devuelve el modelo.
    cfg : configuración preregistrada, con `pliegue=PLIEGUE_PRUEBA`.
    confirmar : debe ser True. Evita gastar la evaluación por accidente.

    Raises
    ------
    PruebaYaEvaluada
        Si esta corrida ya evaluó la prueba.
    RuntimeError
        Si el hash del conjunto de prueba no coincide.
    """
    if not confirmar:
        raise ValueError("Esta llamada evalúa 2025 y solo se puede hacer una vez por corrida: usa confirmar=True.")
    if cfg.pliegue != PLIEGUE_PRUEBA:
        raise ValueError(f"La corrida final usa pliegue={PLIEGUE_PRUEBA}.")
    registro = Path(salida) / "resultados" / "evaluaciones_prueba.csv"
    if registro.exists() and cfg.id in set(pd.read_csv(registro)["corrida"]):
        raise PruebaYaEvaluada(f"La corrida {cfg.id} ya evaluó la prueba: mira {registro}.")

    huella = verificar_hash()
    datos = preparar_prueba(cargar_panel(incluir_prueba=True), ventana)

    def dejar_constancia() -> None:
        actualizar_csv(registro, pd.DataFrame([{
            "corrida": cfg.id, "fecha": str(date.today()), "hash_prueba": huella,
            "commit": entorno()["commit"],
        }]), clave=["corrida"])

    return _entrenar_y_evaluar(fabrica, cfg, datos, "prueba", salida, dispositivo, dejar_constancia)
