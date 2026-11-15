"""Espacio de arquitecturas de la sección 14 del enunciado del Entregable 2 y modelos que lo recorren.

Para los modelos cuyo paper no define la arquitectura, el espacio es fijo y se declara antes de
entrenar: 3 capas ocultas, cada una con un ancho de {16, 32, 64, 128, 256}, y *dropout* de 0,2
después de cada capa, sí o no. Son 5³ × 2³ = 1.000 arquitecturas por modelo.

Traducción a cada familia (tabla 14.2 del enunciado):

* **MLP:** w_i son las neuronas de la capa densa i; el *dropout* va tras la activación de la capa i.
* **LSTM y GRU:** w_i son las unidades de la capa recurrente i, tres capas apiladas; el *dropout* va
  sobre la secuencia de salida de la capa i hacia la i + 1 y, en la capa 3, sobre el último estado
  antes de la cabeza. No es variacional: la máscara cambia en cada paso.
* **CNN:** w_i son los filtros del bloque convolucional i (*kernel* 3, relleno causal, ReLU); el
  *dropout* va tras el bloque i. La representación es la del Entregable 1: promedio global más la
  salida de la última semana.

La cabeza común (`modelos.Cabeza`: covariables, *embeddings* y una capa oculta de 64) queda fija
para las 1.000 y sin *dropout*, para que las diferencias se deban solo a (w, b).
"""
from __future__ import annotations

import itertools

import pandas as pd
import torch
from torch import nn

from modelos import KERNEL_CNN, Cabeza

ANCHOS = [16, 32, 64, 128, 256]
PROFUNDIDAD = 3
TASA_DROPOUT = 0.2
REFERENCIA = ((64, 64, 64), (0, 1, 0))   # arquitectura de control de la sección 14.3
FAMILIAS = ["mlp", "lstm", "gru", "cnn"]


def identificador(anchos, patron) -> str:
    """Nombre estable de una arquitectura, por ejemplo `w064-128-016_b010`."""
    return "w" + "-".join(f"{w:03d}" for w in anchos) + "_b" + "".join(str(b) for b in patron)


def enumerar() -> pd.DataFrame:
    """Las 1.000 arquitecturas, en un orden fijo: producto cartesiano de anchos y patrones."""
    filas = []
    for anchos in itertools.product(ANCHOS, repeat=PROFUNDIDAD):
        for patron in itertools.product([0, 1], repeat=PROFUNDIDAD):
            filas.append({"arquitectura": identificador(anchos, patron),
                          **{f"w{i + 1}": w for i, w in enumerate(anchos)},
                          **{f"b{i + 1}": b for i, b in enumerate(patron)}})
    return pd.DataFrame(filas)


def _dropout(b: int) -> nn.Module:
    return nn.Dropout(TASA_DROPOUT) if b else nn.Identity()


def _cabeza(representacion: int, d: dict) -> Cabeza:
    return Cabeza(representacion, d["n_covariables"], d["cardinalidades"], 0.0)


class MLP3(nn.Module):
    def __init__(self, d: dict, anchos, patron) -> None:
        super().__init__()
        bloques, entrada = [], d["ventana"] * d["n_canales"]
        for w, b in zip(anchos, patron):
            bloques += [nn.Linear(entrada, w), nn.ReLU(), _dropout(b)]
            entrada = w
        self.cuerpo = nn.Sequential(*bloques)
        self.cabeza = _cabeza(entrada, d)

    def forward(self, lote) -> torch.Tensor:
        return self.cabeza(self.cuerpo(lote.x.flatten(1)), lote)


class Recurrente3(nn.Module):
    """Tres capas LSTM o GRU apiladas, cada una con su ancho y su *dropout*."""

    def __init__(self, d: dict, anchos, patron, celda: str = "lstm") -> None:
        super().__init__()
        clase = {"lstm": nn.LSTM, "gru": nn.GRU}[celda]
        capas, entrada = [], d["n_canales"]
        for w in anchos:
            capas.append(clase(entrada, w, batch_first=True))
            entrada = w
        self.capas = nn.ModuleList(capas)
        self.dropouts = nn.ModuleList(_dropout(b) for b in patron)
        self.cabeza = _cabeza(entrada, d)

    def forward(self, lote) -> torch.Tensor:
        h = lote.x
        for capa, drop in zip(self.capas, self.dropouts):
            h, _ = capa(h)
            h = drop(h)
        return self.cabeza(h[:, -1, :], lote)


class CNN3(nn.Module):
    def __init__(self, d: dict, anchos, patron) -> None:
        super().__init__()
        bloques, entrada = [], d["n_canales"]
        for w, b in zip(anchos, patron):
            bloques += [nn.ConstantPad1d((KERNEL_CNN - 1, 0), 0.0), nn.Conv1d(entrada, w, KERNEL_CNN),
                        nn.ReLU(), _dropout(b)]
            entrada = w
        self.cuerpo = nn.Sequential(*bloques)
        self.cabeza = _cabeza(2 * entrada, d)

    def forward(self, lote) -> torch.Tensor:
        m = self.cuerpo(lote.x.transpose(1, 2))
        return self.cabeza(torch.cat([m.mean(dim=2), m[:, :, -1]], dim=1), lote)


def construir(familia: str, dimensiones: dict, anchos, patron) -> nn.Module:
    """Crea el modelo de una familia con la arquitectura (anchos, patrón de *dropout*)."""
    anchos, patron = tuple(int(w) for w in anchos), tuple(int(b) for b in patron)
    if len(anchos) != PROFUNDIDAD or len(patron) != PROFUNDIDAD:
        raise ValueError(f"Se esperan {PROFUNDIDAD} anchos y {PROFUNDIDAD} posiciones de dropout.")
    if not set(anchos) <= set(ANCHOS) or not set(patron) <= {0, 1}:
        raise ValueError(f"Arquitectura fuera del espacio: {anchos}, {patron}.")
    if familia == "mlp":
        return MLP3(dimensiones, anchos, patron)
    if familia in ("lstm", "gru"):
        return Recurrente3(dimensiones, anchos, patron, familia)
    if familia == "cnn":
        return CNN3(dimensiones, anchos, patron)
    raise ValueError(f"Familia desconocida: {familia}.")
