"""Modelos con arquitectura publicada para el Entregable 2: DLinear y N-BEATS.

No entran en la búsqueda de 1.000 arquitecturas: sus hiperparámetros de arquitectura son los de los
artículos originales y quedan fijos. Se adaptan al problema en dos puntos, iguales para los dos y
declarados como desvío:

1. **Horizonte 1.** Los artículos pronostican H pasos; aquí H = 1 (la semana t + 1).
2. **Cabeza común.** El pronóstico del cuerpo no es la salida final: entra como representación a la
   misma `Cabeza` de los modelos del Entregable 1, que lo concatena con las covariables y los
   *embeddings*. Así los modelos nuevos ven la misma información que el MLP, la LSTM y la CNN, y la
   comparación aísla el cuerpo.

* **DLinear** (Zeng et al., 2023): descompone cada canal en tendencia, con un promedio móvil de
  kernel 25 y relleno replicado en los dos extremos, y estacionalidad, el resto. Una capa lineal
  compartida entre canales pronostica cada parte; la suma da un pronóstico por canal. La
  representación son esos `n_canales` pronósticos.
* **N-BEATS genérico** (Oreshkin et al., 2020): 30 bloques en serie, cada uno con 4 capas densas de
  512 unidades y ReLU, y dos salidas lineales: una reconstruye la entrada (*backcast*), que se resta
  antes del bloque siguiente, y otra aporta al pronóstico, que se suma entre bloques. El artículo es
  univariado; aquí la entrada es la ventana aplanada con sus tres canales, y el *backcast*
  reconstruye esa ventana completa. La representación es el pronóstico sumado.
"""
from __future__ import annotations

import torch
from torch import nn

from modelos import Cabeza

KERNEL_DLINEAR = 25
HORIZONTE = 1
BLOQUES_NBEATS, CAPAS_NBEATS, UNIDADES_NBEATS = 30, 4, 512


class PromedioMovil(nn.Module):
    """Promedio móvil sobre el tiempo con relleno replicado; conserva el largo de la ventana."""

    def __init__(self, kernel: int) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("El kernel del promedio móvil debe ser impar.")
        self.kernel = kernel
        self.promedio = nn.AvgPool1d(kernel, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (lote, ventana, canales) -> (lote, ventana, canales)."""
        m = (self.kernel - 1) // 2
        relleno = torch.cat([x[:, :1].expand(-1, m, -1), x, x[:, -1:].expand(-1, m, -1)], dim=1)
        return self.promedio(relleno.transpose(1, 2)).transpose(1, 2)


class DLinear(nn.Module):
    def __init__(self, d: dict, abandono: float = 0.0, kernel: int = KERNEL_DLINEAR) -> None:
        super().__init__()
        self.tendencia = PromedioMovil(kernel)
        self.lineal_tendencia = nn.Linear(d["ventana"], HORIZONTE)
        self.lineal_estacional = nn.Linear(d["ventana"], HORIZONTE)
        self.cabeza = Cabeza(d["n_canales"] * HORIZONTE, d["n_covariables"], d["cardinalidades"], abandono)

    def pronostico(self, x: torch.Tensor) -> torch.Tensor:
        """Pronóstico por canal, (lote, n_canales · horizonte), a partir de x (lote, ventana, canales)."""
        tendencia = self.tendencia(x)
        estacional = x - tendencia
        p = self.lineal_tendencia(tendencia.transpose(1, 2)) + self.lineal_estacional(estacional.transpose(1, 2))
        return p.flatten(1)

    def forward(self, lote) -> torch.Tensor:
        return self.cabeza(self.pronostico(lote.x), lote)


class BloqueNBEATS(nn.Module):
    def __init__(self, entrada: int, unidades: int, capas: int) -> None:
        super().__init__()
        bloques, ancho = [], entrada
        for _ in range(capas):
            bloques += [nn.Linear(ancho, unidades), nn.ReLU()]
            ancho = unidades
        self.cuerpo = nn.Sequential(*bloques)
        self.backcast = nn.Linear(unidades, entrada)
        self.forecast = nn.Linear(unidades, HORIZONTE)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.cuerpo(x)
        return self.backcast(h), self.forecast(h)


class NBEATS(nn.Module):
    def __init__(self, d: dict, abandono: float = 0.0, bloques: int = BLOQUES_NBEATS,
                 capas: int = CAPAS_NBEATS, unidades: int = UNIDADES_NBEATS) -> None:
        super().__init__()
        entrada = d["ventana"] * d["n_canales"]
        self.bloques = nn.ModuleList(BloqueNBEATS(entrada, unidades, capas) for _ in range(bloques))
        self.cabeza = Cabeza(HORIZONTE, d["n_covariables"], d["cardinalidades"], abandono)

    def pronostico(self, x: torch.Tensor) -> torch.Tensor:
        """Pronóstico sumado de los bloques, (lote, horizonte), a partir de x (lote, ventana, canales)."""
        residuo = x.flatten(1)
        total = None
        for bloque in self.bloques:
            backcast, forecast = bloque(residuo)
            residuo = residuo - backcast
            total = forecast if total is None else total + forecast
        return total

    def forward(self, lote) -> torch.Tensor:
        return self.cabeza(self.pronostico(lote.x), lote)


PUBLICADOS = {"dlinear": DLinear, "nbeats": NBEATS}


def construir_publicado(nombre: str, dimensiones: dict, abandono: float = 0.0) -> nn.Module:
    """Crea un modelo publicado con su arquitectura del artículo; solo el abandono de la cabeza varía."""
    if nombre not in PUBLICADOS:
        raise ValueError(f"Modelo publicado desconocido: {nombre}. Opciones: {sorted(PUBLICADOS)}.")
    return PUBLICADOS[nombre](dimensiones, abandono)
