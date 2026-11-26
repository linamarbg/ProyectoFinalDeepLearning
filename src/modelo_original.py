"""Modelo original del Entregable 3: CNN del E1 con cabeza de mezcla por régimen.

Sección 3 de `experiments/protocolo.md`. El cuerpo es el de la CNN del E1 (`modelos.CNN`), con la
configuración elegida en la búsqueda (`resultados/busqueda_elegidas.csv`: 128 unidades, 3 bloques,
*dropout* 0,1). Sobre la misma entrada de la cabeza, z = [representación, covariables, embeddings],
hay tres piezas:

* **Compuerta:** g(z) = σ(uᵀz + c), la probabilidad de que la semana objetivo sea de interrupción.
* **Dos expertos** con la forma de la cabeza común (una capa oculta de 64 unidades con ReLU y
  *dropout*): h_int para el régimen de interrupción y h_norm para el resto.
* **Salida:** ŷ = g(z)·h_int(z) + (1 − g(z))·h_norm(z).

La fuente es la mezcla de expertos con compuerta de Jacobs, Jordan, Nowlan y Hinton (1991). La
modificación principal es que la compuerta recibe supervisión del régimen observado: durante el
entrenamiento se suma a la pérdida de pronóstico λ·BCE(g, 1[y < ln 1,5]). La semana de interrupción
es la que tiene razón tasa_t1/base8 menor que 0,5, y como y_reg = log1p(razón), eso es y_reg < ln 1,5.
La validación, la parada temprana y la métrica siguen siendo solo el MAE del pronóstico.

Ablaciones de la sección 7 del protocolo:
* `compuerta_fija=0.5`: la compuerta no mira la entrada (sin régimen).
* `peso_regimen=0.0`: mezcla sin supervisión del régimen (la de Jacobs et al. tal cual).

`cota_lipschitz` calcula la cota demostrada en `experiments/lipschitz.md` a partir de los pesos, y
`cociente_empirico` la verifica numéricamente.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from modelos import DIM_EMBEDDING, KERNEL_CNN, UNIDADES_CABEZA

UMBRAL_INTERRUPCION = math.log(1.5)   # y_reg < ln 1,5  ⇔  tasa_t1/base8 < 0,5
PESO_REGIMEN = 0.5                    # λ provisional; se fija en experiments/design_log.md con k1 a k3
NOMBRE = "original"


def _experto(entrada: int, abandono: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(entrada, UNIDADES_CABEZA), nn.ReLU(), nn.Dropout(abandono),
                         nn.Linear(UNIDADES_CABEZA, 1))


class CNNMezcla(nn.Module):
    """CNN del E1 con compuerta supervisada y dos expertos. Recibe un `Lote` y devuelve (lote,)."""

    def __init__(self, d: dict, unidades: int = 128, capas: int = 3, abandono: float = 0.1,
                 peso_regimen: float = PESO_REGIMEN, compuerta_fija: float | None = None) -> None:
        super().__init__()
        if len(d["cardinalidades"]) != len(DIM_EMBEDDING):
            raise ValueError(f"Se esperaban {len(DIM_EMBEDDING)} categóricas.")
        if compuerta_fija is not None and not 0.0 <= compuerta_fija <= 1.0:
            raise ValueError("La compuerta fija debe estar en [0, 1].")
        bloques, entrada = [], d["n_canales"]
        for _ in range(capas):
            bloques += [nn.ConstantPad1d((KERNEL_CNN - 1, 0), 0.0), nn.Conv1d(entrada, unidades, KERNEL_CNN),
                        nn.ReLU(), nn.Dropout(abandono)]
            entrada = unidades
        self.cuerpo = nn.Sequential(*bloques)
        self.ventana = d["ventana"]
        self.embeddings = nn.ModuleList(nn.Embedding(n, e) for n, e in zip(d["cardinalidades"], DIM_EMBEDDING))
        dim_z = 2 * unidades + d["n_covariables"] + sum(DIM_EMBEDDING)
        self.compuerta = nn.Linear(dim_z, 1)
        self.h_int = _experto(dim_z, abandono)
        self.h_norm = _experto(dim_z, abandono)
        self.peso_regimen = float(peso_regimen)
        self.compuerta_fija = compuerta_fija
        self._logit: torch.Tensor | None = None

    def mapas(self, x: torch.Tensor) -> torch.Tensor:
        """Salida de los bloques, (lote, unidades, ventana), a partir de x (lote, ventana, canales)."""
        return self.cuerpo(x.transpose(1, 2))

    def representacion(self, lote) -> torch.Tensor:
        """z = [promedio global, última semana, covariables, embeddings]."""
        m = self.mapas(lote.x)
        emb = [e(lote.categoricas[:, i]) for i, e in enumerate(self.embeddings)]
        return torch.cat([m.mean(dim=2), m[:, :, -1], lote.covariables, *emb], dim=1)

    def partes(self, lote) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(logit de la compuerta, g, h_int, h_norm), cada uno (lote,)."""
        z = self.representacion(lote)
        logit = self.compuerta(z).squeeze(-1)
        g = torch.sigmoid(logit) if self.compuerta_fija is None else torch.full_like(logit, self.compuerta_fija)
        return logit, g, self.h_int(z).squeeze(-1), self.h_norm(z).squeeze(-1)

    def forward(self, lote) -> torch.Tensor:
        logit, g, h_int, h_norm = self.partes(lote)
        self._logit = logit if self.training else None
        return g * h_int + (1.0 - g) * h_norm

    def perdida_auxiliar(self, lote) -> torch.Tensor:
        """λ·BCE de la compuerta frente al régimen observado, del último `forward` en entrenamiento.

        `entrenamiento.entrenar` la suma a la pérdida de pronóstico solo al entrenar; la validación usa
        solo el MAE.
        """
        if self._logit is None or self.peso_regimen == 0.0 or self.compuerta_fija is not None:
            return lote.y.new_zeros(())
        regimen = (lote.y < UMBRAL_INTERRUPCION).to(self._logit.dtype)
        return self.peso_regimen * nn.functional.binary_cross_entropy_with_logits(self._logit, regimen)


def construir_original(d: dict, unidades: int = 128, capas: int = 3, abandono: float = 0.1,
                       peso_regimen: float = PESO_REGIMEN, compuerta_fija: float | None = None) -> CNNMezcla:
    """Fábrica con la firma de `correr`: recibe las dimensiones de `DatosPliegue`."""
    return CNNMezcla(d, unidades, capas, abandono, peso_regimen, compuerta_fija)


# --- Cota de Lipschitz (experiments/lipschitz.md) -------------------------------------------------

def _norma_espectral(w: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(w.detach().double(), ord=2))


@dataclass
class Cota:
    """Piezas de la cota del teorema 1 de `experiments/lipschitz.md`."""

    l_representacion: float   # L_r: de la ventana x a [promedio, última semana]
    l_int: float              # L de h_int
    l_norm: float             # L de h_norm
    l_compuerta: float        # ‖u‖/4, o 0 con compuerta fija
    diferencia_expertos: float  # D: cota de sup |h_int − h_norm| en el dominio
    l_continua: float         # max(L_r, 1): de (x, c) a z, con categorías fijas
    total: float              # la cota de Lipschitz de f en el dominio


def constantes(modelo: CNNMezcla) -> dict:
    """Constantes que solo dependen de los pesos (lemas 1 a 3)."""
    l_conv = 1.0
    for capa in modelo.cuerpo:
        if isinstance(capa, nn.Conv1d):
            w = capa.weight.flatten(1)   # (salida, entrada·kernel)
            l_conv *= math.sqrt(capa.kernel_size[0]) * _norma_espectral(w)
    l_r = l_conv * math.sqrt(1.0 + 1.0 / modelo.ventana)

    def l_experto(h: nn.Sequential) -> float:
        return _norma_espectral(h[0].weight) * _norma_espectral(h[3].weight)

    l_g = 0.0 if modelo.compuerta_fija is not None else float(modelo.compuerta.weight.detach().double().norm()) / 4
    return {"l_representacion": l_r, "l_int": l_experto(modelo.h_int), "l_norm": l_experto(modelo.h_norm),
            "l_compuerta": l_g, "l_continua": max(l_r, 1.0)}


def norma_maxima_embeddings(modelo: CNNMezcla) -> float:
    """E = max sobre combinaciones de categorías de ‖e‖ = (Σ_j max_k ‖E_j[k]‖²)^½."""
    return math.sqrt(sum(float(e.weight.detach().double().norm(dim=1).max()) ** 2 for e in modelo.embeddings))


@torch.no_grad()
def cota_lipschitz(modelo: CNNMezcla, centro, radio_x: float, radio_c: float) -> Cota:
    """Cota de Lipschitz de f sobre X = {(x, c): ‖x − x₀‖ ≤ ρ_x, ‖c − c₀‖ ≤ ρ_c}, con categorías fijas.

    `centro` es un `Lote` de una observación (x₀, c₀); sus categorías no importan, porque D se acota
    para todas las combinaciones. Las normas de x son de Frobenius sobre (ventana, canales).
    """
    modelo.eval()
    k = constantes(modelo)
    m = modelo.mapas(centro.x)
    r0 = torch.cat([m.mean(dim=2), m[:, :, -1]], dim=1)
    z0 = torch.cat([r0, centro.covariables, torch.zeros(1, sum(DIM_EMBEDDING), dtype=r0.dtype)], dim=1)
    dif0 = float((modelo.h_int(z0) - modelo.h_norm(z0)).abs())
    radio_z = math.sqrt((k["l_representacion"] * radio_x) ** 2 + radio_c ** 2 + norma_maxima_embeddings(modelo) ** 2)
    d = dif0 + (k["l_int"] + k["l_norm"]) * radio_z
    if modelo.compuerta_fija is not None:
        l_mezcla = modelo.compuerta_fija * k["l_int"] + (1 - modelo.compuerta_fija) * k["l_norm"]
    else:
        l_mezcla = max(k["l_int"], k["l_norm"]) + k["l_compuerta"] * d
    return Cota(k["l_representacion"], k["l_int"], k["l_norm"], k["l_compuerta"], d, k["l_continua"],
                k["l_continua"] * l_mezcla)


@torch.no_grad()
def cociente_empirico(modelo: CNNMezcla, a, b) -> float:
    """max |f(a) − f(b)| / ‖(x_a, c_a) − (x_b, c_b)‖ sobre pares con las mismas categorías."""
    if not torch.equal(a.categoricas, b.categoricas):
        raise ValueError("La cota es para categorías fijas: los pares deben compartirlas.")
    modelo.eval()
    num = (modelo(a) - modelo(b)).abs().double()
    den = torch.sqrt(((a.x - b.x) ** 2).flatten(1).sum(1) + ((a.covariables - b.covariables) ** 2).sum(1)).double()
    return float((num / den.clamp_min(1e-12)).max())
