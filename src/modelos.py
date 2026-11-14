"""Los tres modelos base: MLP, LSTM y CNN 1D, con la misma entrada y la misma cabeza.

Diseño del borrador de Camilo (versión 2, commit 621dec5) con las dos precisiones de Lina del
2026-11-11. Es provisional hasta que quede en `literatura/modelos_seleccionados.md`.

Cada red lee la ventana (lote, 52, 3) a su manera y entrega una representación. La cabeza común la
concatena con las covariables y los *embeddings*, y aplica una capa oculta de 64 unidades con ReLU
y *dropout* antes de la salida. El *dropout* de la cabeza es el mismo del cuerpo.

* **MLP:** aplana la ventana y aplica 2 o 3 capas densas con ReLU y *dropout*.
* **LSTM:** 1 o 2 capas; la representación es el último estado oculto de la última capa.
* **CNN:** 2 o 3 bloques de convolución con *kernel* 3 y relleno causal, solo hacia el pasado, así
  que la salida en la última semana ve las últimas 5 o 7. La representación concatena el promedio
  global con esa salida.

`Lineal` es la referencia lineal de contexto, no un cuarto modelo base: una sola capa densa sobre la
ventana aplanada, las covariables y los *embeddings*, sin capas ocultas ni *dropout*. Es la versión
lineal de los tres modelos, con la pérdida de la SVR lineal con ε = 0.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from config import CATEGORICAS

UNIDADES_CABEZA = 64
KERNEL_CNN = 3
TOPE_EMBEDDING = 16
# Cardinalidades con todo el entrenamiento (semana objetivo hasta el 2024-10-21), contando el 0 de
# las categorías nuevas. Fijan el tamaño de los embeddings en todos los pliegues.
CARDINALIDADES_ENTRENAMIENTO = {"mercado": 33, "depto_origen": 31, "cod_mpio": 913, "grupo_dom": 9}


def dimension_embedding(cardinalidad: int, tope: int = TOPE_EMBEDDING) -> int:
    """La mitad de la cardinalidad, redondeada hacia arriba, con un tope."""
    return min(tope, math.ceil(cardinalidad / 2))


DIM_EMBEDDING = [dimension_embedding(CARDINALIDADES_ENTRENAMIENTO[c]) for c in CATEGORICAS]


class Cabeza(nn.Module):
    """Concatena la representación del cuerpo con covariables y embeddings, y pronostica y_reg."""

    def __init__(self, representacion: int, n_covariables: int, cardinalidades: list[int], abandono: float) -> None:
        super().__init__()
        if len(cardinalidades) != len(DIM_EMBEDDING):
            raise ValueError(f"Se esperaban {len(DIM_EMBEDDING)} categóricas.")
        self.embeddings = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(cardinalidades, DIM_EMBEDDING))
        entrada = representacion + n_covariables + sum(DIM_EMBEDDING)
        self.oculta = nn.Sequential(nn.Linear(entrada, UNIDADES_CABEZA), nn.ReLU(), nn.Dropout(abandono))
        self.salida = nn.Linear(UNIDADES_CABEZA, 1)

    def forward(self, representacion: torch.Tensor, lote) -> torch.Tensor:
        emb = [e(lote.categoricas[:, i]) for i, e in enumerate(self.embeddings)]
        z = torch.cat([representacion, lote.covariables, *emb], dim=1)
        return self.salida(self.oculta(z)).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, d: dict, unidades: int, capas: int, abandono: float) -> None:
        super().__init__()
        bloques, entrada = [], d["ventana"] * d["n_canales"]
        for _ in range(capas):
            bloques += [nn.Linear(entrada, unidades), nn.ReLU(), nn.Dropout(abandono)]
            entrada = unidades
        self.cuerpo = nn.Sequential(*bloques)
        self.cabeza = Cabeza(unidades, d["n_covariables"], d["cardinalidades"], abandono)

    def forward(self, lote) -> torch.Tensor:
        return self.cabeza(self.cuerpo(lote.x.flatten(1)), lote)


class LSTM(nn.Module):
    def __init__(self, d: dict, unidades: int, capas: int, abandono: float) -> None:
        super().__init__()
        self.cuerpo = nn.LSTM(d["n_canales"], unidades, num_layers=capas, batch_first=True,
                              dropout=abandono if capas > 1 else 0.0)
        self.cabeza = Cabeza(unidades, d["n_covariables"], d["cardinalidades"], abandono)

    def forward(self, lote) -> torch.Tensor:
        _, (h, _) = self.cuerpo(lote.x)
        return self.cabeza(h[-1], lote)


class CNN(nn.Module):
    def __init__(self, d: dict, unidades: int, capas: int, abandono: float) -> None:
        super().__init__()
        bloques, entrada = [], d["n_canales"]
        for _ in range(capas):
            bloques += [nn.ConstantPad1d((KERNEL_CNN - 1, 0), 0.0), nn.Conv1d(entrada, unidades, KERNEL_CNN),
                        nn.ReLU(), nn.Dropout(abandono)]
            entrada = unidades
        self.cuerpo = nn.Sequential(*bloques)
        self.cabeza = Cabeza(2 * unidades, d["n_covariables"], d["cardinalidades"], abandono)

    def mapas(self, x: torch.Tensor) -> torch.Tensor:
        """Salida de los bloques, (lote, unidades, ventana), a partir de x (lote, ventana, canales)."""
        return self.cuerpo(x.transpose(1, 2))

    def forward(self, lote) -> torch.Tensor:
        m = self.mapas(lote.x)
        return self.cabeza(torch.cat([m.mean(dim=2), m[:, :, -1]], dim=1), lote)


class Lineal(nn.Module):
    """Referencia lineal de contexto: una capa densa sobre ventana, covariables y embeddings."""

    def __init__(self, d: dict) -> None:
        super().__init__()
        if len(d["cardinalidades"]) != len(DIM_EMBEDDING):
            raise ValueError(f"Se esperaban {len(DIM_EMBEDDING)} categóricas.")
        self.embeddings = nn.ModuleList(nn.Embedding(n, e) for n, e in zip(d["cardinalidades"], DIM_EMBEDDING))
        entrada = d["ventana"] * d["n_canales"] + d["n_covariables"] + sum(DIM_EMBEDDING)
        self.salida = nn.Linear(entrada, 1)

    def forward(self, lote) -> torch.Tensor:
        emb = [e(lote.categoricas[:, i]) for i, e in enumerate(self.embeddings)]
        z = torch.cat([lote.x.flatten(1), lote.covariables, *emb], dim=1)
        return self.salida(z).squeeze(-1)


MODELOS = {"mlp": MLP, "lstm": LSTM, "cnn": CNN}
REFERENCIA_LINEAL = "lineal"


def construir(nombre: str, dimensiones: dict, unidades: int | None = None, capas: int | None = None,
              abandono: float = 0.0) -> nn.Module:
    """Crea un modelo con las dimensiones de `DatosPliegue.dimensiones`.

    Para `lineal` se ignoran unidades, capas y abandono.
    """
    if nombre == REFERENCIA_LINEAL:
        return Lineal(dimensiones)
    return MODELOS[nombre](dimensiones, unidades, capas, abandono)
