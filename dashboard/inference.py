"""Carga de artefactos ONNX e inferencia en CPU. No importa PyTorch ni el código de entrenamiento.

Cada artefacto es una carpeta `artifacts/<modelo>_s1/` con `modelo.onnx` (o `modelo_int8.onnx` cuando la
versión de 32 bits no cabe), `transformador.json` y `metadata.json`. Las entradas de la muestra ya vienen
transformadas (`dashboard/preparar_datos.py`), así que aquí solo se verifica el hash y se pronostica.

Las sesiones se cargan bajo demanda y se guardan como máximo `MAX_SESIONES` a la vez, para no pasar la
memoria del plan gratuito de Render.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
ARTEFACTOS = Path(os.environ.get("DIR_ARTEFACTOS", RAIZ / "artifacts"))
MAX_SESIONES = int(os.environ.get("MAX_SESIONES", "2"))
UMBRAL_Y = math.log(1.5)
_SESIONES: "OrderedDict[str, object]" = OrderedDict()


def carpeta(modelo: str, semilla: int = 1) -> Path:
    return ARTEFACTOS / f"{modelo}_s{semilla}"


def metadata(modelo: str) -> dict | None:
    ruta = carpeta(modelo) / "metadata.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def archivo_onnx(modelo: str) -> Path | None:
    """El ONNX que se sirve: el de 32 bits si está; si no, el INT8 que pasó el TOST."""
    m = metadata(modelo)
    if m is None or "onnx" not in m:
        return None
    c = carpeta(modelo)
    if (c / m["onnx"]["archivo"]).exists():
        return c / m["onnx"]["archivo"]
    q = m.get("int8") or {}
    if q.get("archivo") and (c / q["archivo"]).exists():
        return c / q["archivo"]
    return None


def disponible(modelo: str) -> bool:
    return archivo_onnx(modelo) is not None


def _hash_esperado(modelo: str, ruta: Path) -> str:
    m = metadata(modelo)
    return m["onnx"]["sha256"] if ruta.name == m["onnx"]["archivo"] else m["int8"]["sha256"]


def sesion(modelo: str):
    """Sesión de ONNX Runtime del modelo, verificada con su hash; carga bajo demanda."""
    import onnxruntime as ort

    if modelo in _SESIONES:
        _SESIONES.move_to_end(modelo)
        return _SESIONES[modelo]
    ruta = archivo_onnx(modelo)
    if ruta is None:
        raise FileNotFoundError(f"No hay ONNX de {modelo}.")
    if hashlib.sha256(ruta.read_bytes()).hexdigest() != _hash_esperado(modelo, ruta):
        raise ValueError(f"{ruta} no coincide con el hash de su metadata.json.")
    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = 1
    _SESIONES[modelo] = ort.InferenceSession(str(ruta), opciones, providers=["CPUExecutionProvider"])
    while len(_SESIONES) > MAX_SESIONES:
        _SESIONES.popitem(last=False)
    return _SESIONES[modelo]


def predecir(modelo: str, x: np.ndarray, covariables: np.ndarray, categoricas: np.ndarray) -> np.ndarray:
    """y_reg pronosticado para cada fila."""
    s = sesion(modelo)
    return s.run(None, {"x": x.astype(np.float32), "covariables": covariables.astype(np.float32),
                        "categoricas": categoricas.astype(np.int64)})[0].astype(np.float64)


def razon(y: np.ndarray) -> np.ndarray:
    """De y_reg = log1p(tasa_t1 / base8) a la razón tasa_t1 / base8."""
    return np.expm1(y)


def es_interrupcion(y: np.ndarray) -> np.ndarray:
    return np.asarray(y) < UMBRAL_Y
