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
* **RNN simple (Elman):** como la LSTM y la GRU, con `nn.RNN` y tangente hiperbólica.
* **TCN** (Bai et al., 2018): tres bloques residuales; el bloque i tiene dos convoluciones causales
  dilatadas con *kernel* 3, dilatación 2^(i−1), normalización de pesos y ReLU, y un atajo 1×1
  cuando cambia el ancho. El *dropout* va tras el bloque i. La representación es la salida de la
  última semana; el campo receptivo es de 29 semanas.
* **Transformer (codificador):** cada semana se proyecta a w_1 dimensiones y se le suma una posición
  aprendida; siguen tres capas de codificador (4 cabezas, capa densa de 4·w con ReLU, normalización
  de capa después del residuo, como en Vaswani et al., 2017). La capa i usa *dropout* 0,2 si b_i = 1.
  Los tres anchos deben ser iguales por los residuos. La representación es la salida de la última
  semana.

Los cuatro modelos sin diseño publicado del Top 10 (GRU, RNN simple, TCN y Transformer) usan la
arquitectura de referencia de la sección 14.3, `REFERENCIA`, sin búsqueda (desvío declarado en el
preregistro del Entregable 2).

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
FAMILIAS = ["mlp", "lstm", "gru", "cnn"]                  # las que recorren las 1.000
FAMILIAS_REFERENCIA = ["gru", "rnn", "tcn", "transformer"]   # Top 10 sin diseño publicado: solo REFERENCIA
CABEZAS_TRANSFORMER = 4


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
        clase = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[celda]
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


class BloqueTCN(nn.Module):
    """Dos convoluciones causales dilatadas con normalización de pesos, ReLU y atajo residual."""

    def __init__(self, entrada: int, salida: int, dilatacion: int) -> None:
        super().__init__()
        from torch.nn.utils.parametrizations import weight_norm
        relleno = (KERNEL_CNN - 1) * dilatacion
        self.cuerpo = nn.Sequential(
            nn.ConstantPad1d((relleno, 0), 0.0), weight_norm(nn.Conv1d(entrada, salida, KERNEL_CNN, dilation=dilatacion)),
            nn.ReLU(),
            nn.ConstantPad1d((relleno, 0), 0.0), weight_norm(nn.Conv1d(salida, salida, KERNEL_CNN, dilation=dilatacion)),
            nn.ReLU())
        self.atajo = nn.Conv1d(entrada, salida, 1) if entrada != salida else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.cuerpo(x) + self.atajo(x))


class TCN3(nn.Module):
    def __init__(self, d: dict, anchos, patron) -> None:
        super().__init__()
        bloques, entrada = [], d["n_canales"]
        for i, (w, b) in enumerate(zip(anchos, patron)):
            bloques += [BloqueTCN(entrada, w, 2 ** i), _dropout(b)]
            entrada = w
        self.cuerpo = nn.Sequential(*bloques)
        self.cabeza = _cabeza(entrada, d)

    def forward(self, lote) -> torch.Tensor:
        return self.cabeza(self.cuerpo(lote.x.transpose(1, 2))[:, :, -1], lote)


class CapaTransformer(nn.Module):
    """Capa de codificador con normalización después del residuo (Vaswani et al., 2017).

    Se escribe a mano, y no con `nn.TransformerEncoderLayer`, para llamar la atención con
    `need_weights=True`: la ruta rápida tiene un retroceso no determinista en GPU.
    """

    def __init__(self, d: int, cabezas: int, abandono: float) -> None:
        super().__init__()
        self.atencion = nn.MultiheadAttention(d, cabezas, dropout=abandono, batch_first=True)
        self.densa = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Dropout(abandono), nn.Linear(4 * d, d))
        self.norma1, self.norma2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.abandono = nn.Dropout(abandono)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.norma1(h + self.abandono(self.atencion(h, h, h, need_weights=True)[0]))
        return self.norma2(h + self.abandono(self.densa(h)))


class Transformer3(nn.Module):
    def __init__(self, d: dict, anchos, patron, cabezas: int = CABEZAS_TRANSFORMER) -> None:
        super().__init__()
        if len(set(anchos)) != 1:
            raise ValueError(f"El Transformer necesita los tres anchos iguales: {anchos}.")
        w = anchos[0]
        self.proyeccion = nn.Linear(d["n_canales"], w)
        self.posicion = nn.Parameter(torch.zeros(1, d["ventana"], w))
        nn.init.normal_(self.posicion, std=0.02)
        self.capas = nn.ModuleList(CapaTransformer(w, cabezas, TASA_DROPOUT if b else 0.0) for b in patron)
        self.cabeza = _cabeza(w, d)

    def forward(self, lote) -> torch.Tensor:
        h = self.proyeccion(lote.x) + self.posicion
        for capa in self.capas:
            h = capa(h)
        return self.cabeza(h[:, -1, :], lote)


def construir(familia: str, dimensiones: dict, anchos, patron) -> nn.Module:
    """Crea el modelo de una familia con la arquitectura (anchos, patrón de *dropout*)."""
    anchos, patron = tuple(int(w) for w in anchos), tuple(int(b) for b in patron)
    if len(anchos) != PROFUNDIDAD or len(patron) != PROFUNDIDAD:
        raise ValueError(f"Se esperan {PROFUNDIDAD} anchos y {PROFUNDIDAD} posiciones de dropout.")
    if not set(anchos) <= set(ANCHOS) or not set(patron) <= {0, 1}:
        raise ValueError(f"Arquitectura fuera del espacio: {anchos}, {patron}.")
    if familia == "mlp":
        return MLP3(dimensiones, anchos, patron)
    if familia in ("lstm", "gru", "rnn"):
        return Recurrente3(dimensiones, anchos, patron, familia)
    if familia == "cnn":
        return CNN3(dimensiones, anchos, patron)
    if familia == "tcn":
        return TCN3(dimensiones, anchos, patron)
    if familia == "transformer":
        return Transformer3(dimensiones, anchos, patron)
    raise ValueError(f"Familia desconocida: {familia}.")
