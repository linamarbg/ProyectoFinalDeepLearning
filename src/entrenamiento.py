"""Bucle de entrenamiento en PyTorch, para Colab con GPU. No define ninguna arquitectura.

Los tres modelos saldrán de literatura/modelos_seleccionados.md. Aquí solo se fija cómo se entrenan:
con el mismo código, las mismas semillas y el mismo registro. Un modelo es cualquier `nn.Module` que
reciba un `Lote` y devuelva un tensor (lote,) con el pronóstico de y_reg.

El checkpoint guarda pesos, optimizador, planificador y generadores aleatorios al final de cada
época. Si Colab corta la sesión, volver a llamar a `entrenar` con la misma configuración continúa
donde iba. En el mismo hardware, el resultado es igual al de una corrida sin cortes.
"""
from __future__ import annotations

import os
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import RAIZ
from ventanas import ConjuntoVentanas


class Lote(NamedTuple):
    """Lote de observaciones en el dispositivo de entrenamiento."""

    x: torch.Tensor            # (lote, ventana, 3): nivel, observado, iniciado; la última semana es t
    covariables: torch.Tensor  # (lote, n_covariables)
    categoricas: torch.Tensor  # (lote, n_categoricas), enteros; 0 es una categoría nueva
    y: torch.Tensor            # (lote,)


class TensoresVentanas:
    """Conjunto de ventanas en el dispositivo."""

    def __init__(self, conjunto: ConjuntoVentanas, dispositivo: torch.device | str) -> None:
        self.x = torch.from_numpy(conjunto.x).to(dispositivo)
        self.covariables = torch.from_numpy(conjunto.covariables).to(dispositivo)
        self.categoricas = torch.from_numpy(conjunto.categoricas).to(dispositivo)
        self.y = torch.from_numpy(conjunto.y.astype(np.float32)).to(dispositivo)

    def __len__(self) -> int:
        return len(self.y)

    def lote(self, posiciones: torch.Tensor) -> Lote:
        """Arma el lote de esas observaciones."""
        return Lote(self.x[posiciones], self.covariables[posiciones], self.categoricas[posiciones],
                    self.y[posiciones])

    def lotes(self, tamano: int, generador: torch.Generator | None = None) -> Iterator[Lote]:
        """Recorre el conjunto: en orden sin generador; barajado con él."""
        n = len(self)
        orden = torch.arange(n) if generador is None else torch.randperm(n, generator=generador)
        orden = orden.to(self.y.device)
        for i in range(0, n, tamano):
            yield self.lote(orden[i:i + tamano])


@dataclass
class ConfigEntrenamiento:
    """Configuración de una corrida. Se guarda completa en su registro.

    No trae valores por defecto para lo que debe salir del preregistro.
    """

    modelo: str
    semilla: int
    pliegue: int
    tasa_aprendizaje: float
    tamano_lote: int
    max_epocas: int
    paciencia: int                      # épocas sin mejorar antes de parar
    decaimiento_pesos: float = 0.0
    perdida: str = "mae"                # "mae", "huber" o "mse"; la métrica primaria es MAE
    factor_plateau: float | None = None  # si se da, reduce la tasa al estancarse la validación
    paciencia_plateau: int = 0
    recorte_gradiente: float | None = None
    tamano_lote_evaluacion: int = 8192
    determinismo_estricto: bool = True

    @property
    def id(self) -> str:
        return f"{self.modelo}_p{self.pliegue}_s{self.semilla}"


@dataclass
class ResultadoEntrenamiento:
    """Lo que deja una corrida. El modelo queda con los pesos de su mejor época."""

    curvas: list[dict]
    mejor_epoca: int
    mejor_validacion: float
    epocas: int
    segundos: float       # solo tiempo de cómputo: no cuenta el tiempo entre sesiones
    parametros: int
    sesiones: list[dict]  # hardware de cada sesión: Colab puede cambiar la GPU al retomar


def elegir_dispositivo() -> torch.device:
    """Usa la GPU si la hay. No usa MPS del Mac, porque sus operaciones no son reproducibles."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fijar_semillas(semilla: int, estricto: bool = True) -> None:
    """Fija los generadores de Python, NumPy y PyTorch, incluida la GPU.

    Con `estricto`, PyTorch usa algoritmos deterministas y avisa si una operación no tiene versión
    determinista. El aviso no detiene la corrida.
    """
    os.environ["PYTHONHASHSEED"] = str(semilla)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # lo exigen las RNN deterministas en GPU
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.use_deterministic_algorithms(estricto, warn_only=True)
    torch.backends.cudnn.benchmark = False


def entorno() -> dict:
    """Describe el hardware, las versiones y el commit de la corrida."""
    commit, modificado = None, None
    try:
        comun = {"cwd": RAIZ, "capture_output": True, "text": True}
        salida = subprocess.run(["git", "rev-parse", "--short", "HEAD"], **comun)
        if salida.returncode == 0:
            commit = salida.stdout.strip()
            modificado = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"],
                                             **comun).stdout.strip())
    except FileNotFoundError:
        pass
    return {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "commit": commit,
        "codigo_modificado": modificado,
    }


def contar_parametros(modelo: nn.Module) -> int:
    """Cuenta los parámetros entrenables."""
    return sum(q.numel() for q in modelo.parameters() if q.requires_grad)


def _estado_aleatorio() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restaurar_aleatorio(estado: dict) -> None:
    random.setstate(estado["python"])
    np.random.set_state(estado["numpy"])
    torch.set_rng_state(estado["torch"].cpu())
    if torch.cuda.is_available() and len(estado["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([s.cpu() for s in estado["cuda"]])


def _guardar_atomico(objeto: dict, ruta: Path) -> None:
    """Escribe en un temporal y reemplaza: un corte a mitad de escritura no daña el checkpoint."""
    temporal = ruta.with_name(ruta.name + ".tmp")
    torch.save(objeto, temporal)
    os.replace(temporal, ruta)


def _perdida_validacion(modelo: nn.Module, datos: TensoresVentanas, tamano: int,
                        criterio: Callable) -> float:
    total = 0.0
    modelo.eval()
    with torch.no_grad():
        for lote in datos.lotes(tamano):
            total += criterio(modelo(lote), lote.y).item() * len(lote.y)
    return total / len(datos)


def predecir(modelo: nn.Module, datos: TensoresVentanas, tamano: int = 8192) -> np.ndarray:
    """Pronostica todo el conjunto, en su orden."""
    salidas = []
    modelo.eval()
    with torch.no_grad():
        for lote in datos.lotes(tamano):
            salidas.append(modelo(lote).detach().cpu())
    return torch.cat(salidas).numpy()


def entrenar(modelo: nn.Module, cfg: ConfigEntrenamiento, entrenamiento: ConjuntoVentanas,
             validacion: ConjuntoVentanas | None, dir_checkpoints: Path,
             dispositivo: torch.device | str | None = None,
             al_terminar_epoca: Callable[[int, dict], None] | None = None) -> ResultadoEntrenamiento:
    """Entrena con parada temprana y retoma el checkpoint de esta corrida si existe.

    Con `validacion=None` no hay parada temprana: entrena exactamente `cfg.max_epocas` épocas y el
    modelo queda con los pesos de la última. Es la segunda etapa de la corrida definitiva.

    Parameters
    ----------
    modelo : módulo recién creado. Llama antes a `fijar_semillas`.
    cfg : configuración; debe ser idéntica a la del checkpoint para poder retomarlo.
    entrenamiento, validacion : `validacion` es el bloque de parada, no el bloque externo que se
        evalúa al final. Si es None, no hay parada temprana.
    dir_checkpoints : en Colab, una carpeta de Drive.
    al_terminar_epoca : se llama con (época, fila de la curva) después de guardar el checkpoint.

    Raises
    ------
    ValueError
        Si el checkpoint existente tiene otra configuración.
    RuntimeError
        Si la pérdida de entrenamiento deja de ser finita.
    """
    dispositivo = torch.device(dispositivo) if dispositivo is not None else elegir_dispositivo()
    dir_checkpoints = Path(dir_checkpoints)
    dir_checkpoints.mkdir(parents=True, exist_ok=True)
    ruta = dir_checkpoints / f"{cfg.id}.pt"

    modelo.to(dispositivo)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=cfg.tasa_aprendizaje,
                                   weight_decay=cfg.decaimiento_pesos)
    planificador = None
    if validacion is None and cfg.factor_plateau is not None:
        raise ValueError("Sin bloque de parada no hay con qué reducir la tasa al estancarse.")
    if cfg.factor_plateau is not None:
        planificador = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizador, factor=cfg.factor_plateau, patience=cfg.paciencia_plateau)
    criterio = {"mae": nn.functional.l1_loss, "huber": nn.functional.huber_loss,
                "mse": nn.functional.mse_loss}[cfg.perdida]
    generador = torch.Generator().manual_seed(cfg.semilla)
    # Un modelo puede sumar una pérdida propia al entrenar (no en validación). Los del E1 y el E2 no la
    # tienen, así que para ellos el bucle es idéntico.
    auxiliar = getattr(modelo, "perdida_auxiliar", None)

    estado = {"epoca": 0, "mejor_validacion": float("inf"), "mejor_epoca": 0, "mejor_pesos": None,
              "sin_mejora": 0, "curvas": [], "segundos": 0.0, "sesiones": [], "terminado": False}
    if ruta.exists():
        guardado = torch.load(ruta, map_location="cpu", weights_only=False)
        if guardado["config"] != asdict(cfg):
            raise ValueError(f"{ruta} tiene otra configuración. Bórralo o cambia el nombre del modelo.")
        modelo.load_state_dict(guardado["modelo"])
        optimizador.load_state_dict(guardado["optimizador"])
        if planificador is not None:
            planificador.load_state_dict(guardado["planificador"])
        generador.set_state(guardado["generador"])
        _restaurar_aleatorio(guardado["aleatorio"])
        estado = guardado["estado"]
    estado["sesiones"].append(entorno())

    datos_tr = TensoresVentanas(entrenamiento, dispositivo)
    datos_va = TensoresVentanas(validacion, dispositivo) if validacion is not None else None

    while not estado["terminado"]:
        inicio = time.perf_counter()
        modelo.train()
        suma = 0.0
        for lote in datos_tr.lotes(cfg.tamano_lote, generador):
            optimizador.zero_grad(set_to_none=True)
            perdida = criterio(modelo(lote), lote.y)
            if auxiliar is not None:   # solo el modelo original del E3: supervisión de la compuerta
                perdida = perdida + auxiliar(lote)
            if not torch.isfinite(perdida):
                raise RuntimeError(f"Pérdida no finita en la época {estado['epoca'] + 1}.")
            perdida.backward()
            if cfg.recorte_gradiente is not None:
                nn.utils.clip_grad_norm_(modelo.parameters(), cfg.recorte_gradiente)
            optimizador.step()
            suma += perdida.item() * len(lote.y)

        en_validacion = (_perdida_validacion(modelo, datos_va, cfg.tamano_lote_evaluacion, criterio)
                         if datos_va is not None else float("nan"))
        if planificador is not None:
            planificador.step(en_validacion)

        estado["epoca"] += 1
        segundos = time.perf_counter() - inicio
        estado["segundos"] += segundos
        fila = {"epoca": estado["epoca"], "perdida_entrenamiento": suma / len(datos_tr),
                "perdida_validacion": en_validacion,
                "tasa_aprendizaje": optimizador.param_groups[0]["lr"], "segundos": segundos}
        estado["curvas"].append(fila)

        if datos_va is None or en_validacion < estado["mejor_validacion"]:
            estado["mejor_validacion"] = en_validacion
            estado["mejor_epoca"] = estado["epoca"]
            estado["mejor_pesos"] = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            estado["sin_mejora"] = 0
        else:
            estado["sin_mejora"] += 1
        estado["terminado"] = ((datos_va is not None and estado["sin_mejora"] >= cfg.paciencia)
                               or estado["epoca"] >= cfg.max_epocas)

        _guardar_atomico({
            "config": asdict(cfg),
            "modelo": modelo.state_dict(),
            "optimizador": optimizador.state_dict(),
            "planificador": planificador.state_dict() if planificador is not None else None,
            "generador": generador.get_state(),
            "aleatorio": _estado_aleatorio(),
            "estado": estado,
        }, ruta)
        if al_terminar_epoca is not None:
            al_terminar_epoca(estado["epoca"], fila)

    if estado["mejor_pesos"] is None:
        raise RuntimeError("La pérdida de validación nunca fue finita.")
    modelo.load_state_dict(estado["mejor_pesos"])
    modelo.eval()
    return ResultadoEntrenamiento(
        curvas=estado["curvas"], mejor_epoca=estado["mejor_epoca"],
        mejor_validacion=estado["mejor_validacion"], epocas=estado["epoca"],
        segundos=estado["segundos"], parametros=contar_parametros(modelo),
        sesiones=estado["sesiones"])
