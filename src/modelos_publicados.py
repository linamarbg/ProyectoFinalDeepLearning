"""Modelos con arquitectura publicada para el Entregable 2: DLinear, N-BEATS, N-HiTS, PatchTST, iTransformer y TFT.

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
* **N-HiTS** (Challu et al., 2023): 3 pilas de un bloque, cada uno con 2 capas densas de 512 y
  ReLU (tabla A3). Antes de cada bloque, un *max pooling* por canal con *kernel* 8, 4 y 1; de las
  cinco opciones de la tabla A3 se fija [8, 4, 1], la que va de lo grueso a lo fino, sin buscar. El
  *backcast* reconstruye la ventana completa y se resta, como en N-BEATS. Con horizonte 1 la
  interpolación jerárquica del pronóstico es la identidad: cada bloque da un coeficiente. Igual que
  N-BEATS, la entrada es la ventana con sus tres canales.
* **iTransformer** (Liu et al., 2024): cada canal, con sus 52 semanas, es un *token*; una capa
  lineal lo lleva a D = 256, siguen 2 bloques de codificador sin posición (atención entre canales,
  residuo y LayerNorm, y capa densa compartida, residuo y LayerNorm, algoritmo 1) y una capa lineal
  pronostica cada canal. D y el número de bloques son los menores de los rangos del apéndice A.2
  ({256, 512} y {2, 3, 4}). El artículo no da las cabezas, la capa densa, la activación ni el
  *dropout*: se fijan 8 cabezas, capa densa de 256 con ReLU y *dropout* 0,1, y el *embedding* y la
  proyección de una sola capa. Como en PatchTST, no se usa la normalización por instancia.
* **PatchTST** (Nie et al., 2023), configuración PatchTST/42: cada canal se procesa por separado con
  pesos compartidos. La ventana se rellena al final repitiendo la última semana y se corta en
  parches de 16 semanas con paso 8, que con 52 semanas dan 6 parches. Cada parche se proyecta a 128
  dimensiones, se le suma una posición aprendida y pasa por 3 capas de codificador con 16 cabezas de
  atención, capa densa de 256 con GELU, *dropout* 0,2 y normalización por lotes. Una capa lineal
  sobre los parches aplanados pronostica cada canal. No se usa la normalización por instancia del
  artículo: los canales ya llegan transformados y dos de los tres son indicadores, cuya desviación
  dentro de la ventana puede ser cero. La representación son los `n_canales` pronósticos.
* **TFT** (Lim et al., 2021), con el tamaño de estado 160, 4 cabezas y *dropout* 0,1 que el artículo
  usa en Electricity: redes de selección de variables, codificadores de contexto estático, LSTM con
  estado inicial estático, enriquecimiento estático, atención interpretable de varias cabezas y
  conexiones residuales con compuerta. Tres adaptaciones propias: (a) las cuatro categóricas y las
  covariables de la semana t entran como variables estáticas, cada una con su propia proyección; (b)
  no hay entradas futuras conocidas, así que no hay decodificador: la atención se consulta desde la
  última semana de la ventana; (c) la salida es puntual, no por cuantiles, porque la pérdida del
  proyecto es el MAE. La representación es el vector de 160 dimensiones de la última semana.

Cotejo con el texto de los artículos (arXiv, 2026-11-17). N-HiTS e iTransformer se escribieron con el
texto a la vista (tabla A3; algoritmo 1 y apéndice A.2). En los otros cuatro coinciden: DLinear, kernel 25 y pesos
compartidos entre canales (sección 4 y apéndice B.2; el relleno replicado no lo dice el artículo, es
el de la descomposición de Autoformer). N-BEATS-G, Width 512, Block-layers 4, Stacks 30 de un bloque,
ReLU y sin pesos compartidos (tabla 18 y apéndice D.3). PatchTST, 3 capas, H = 16, D = 128, F = 256
con GELU y *dropout* 0,2 (apéndice A.1.4); BatchNorm, posición aprendida y relleno con S repeticiones
del último valor, N = ⌊(L − P)/S⌋ + 2 (sección 3.1). TFT, Electricity: estado 160, 4 cabezas y
*dropout* 0,1 (tabla de hiperparámetros, sección 6.3); valores compartidos y cabezas promediadas
(ecuaciones 13-16); estado inicial de la LSTM desde los contextos estáticos. Desvíos además de los
dos de arriba: la ventana es de 52 semanas, no la de los artículos (336 en DLinear y PatchTST/42,
2H a 7H en N-BEATS, 168 en TFT Electricity); N-BEATS fusiona θ y la base lineal en una sola capa
(misma función, menos parámetros); TFT no usa la tasa ni el recorte de gradiente del artículo,
porque la tasa se fija en `tasa_publicados.py`.
"""
from __future__ import annotations

import torch
from torch import nn

import math

from modelos import Cabeza

KERNEL_DLINEAR = 25
HORIZONTE = 1
BLOQUES_NBEATS, CAPAS_NBEATS, UNIDADES_NBEATS = 30, 4, 512
PARCHE, PASO_PARCHE = 16, 8
D_PATCHTST, CABEZAS_PATCHTST, CAPAS_PATCHTST, DENSA_PATCHTST, ABANDONO_PATCHTST = 128, 16, 3, 256, 0.2
D_TFT, CABEZAS_TFT, ABANDONO_TFT = 160, 4, 0.1
POOL_NHITS, CAPAS_NHITS, UNIDADES_NHITS = (8, 4, 1), 2, 512
D_ITR, CAPAS_ITR, CABEZAS_ITR, DENSA_ITR, ABANDONO_ITR = 256, 2, 8, 256, 0.1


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


class BloqueNHITS(nn.Module):
    """Max pooling por canal, MLP y dos salidas lineales: backcast de la ventana y pronóstico."""

    def __init__(self, ventana: int, canales: int, kernel: int, unidades: int, capas: int) -> None:
        super().__init__()
        self.ventana, self.canales = ventana, canales
        self.pool = nn.MaxPool1d(kernel, stride=kernel, ceil_mode=True)
        capas_mlp, ancho = [], canales * math.ceil(ventana / kernel)
        for _ in range(capas):
            capas_mlp += [nn.Linear(ancho, unidades), nn.ReLU()]
            ancho = unidades
        self.cuerpo = nn.Sequential(*capas_mlp)
        self.backcast = nn.Linear(unidades, ventana * canales)
        self.forecast = nn.Linear(unidades, HORIZONTE)

    def forward(self, residuo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """residuo: (lote, ventana · canales), canal por canal."""
        h = self.cuerpo(self.pool(residuo.view(-1, self.canales, self.ventana)).flatten(1))
        return self.backcast(h), self.forecast(h)


class NHITS(NBEATS):
    def __init__(self, d: dict, abandono: float = 0.0, kernels=POOL_NHITS,
                 capas: int = CAPAS_NHITS, unidades: int = UNIDADES_NHITS) -> None:
        nn.Module.__init__(self)
        self.bloques = nn.ModuleList(BloqueNHITS(d["ventana"], d["n_canales"], k, unidades, capas) for k in kernels)
        self.cabeza = Cabeza(HORIZONTE, d["n_covariables"], d["cardinalidades"], abandono)

    def pronostico(self, x: torch.Tensor) -> torch.Tensor:
        return super().pronostico(x.transpose(1, 2))     # canal por canal, para el pooling


class CapaITransformer(nn.Module):
    """Atención entre tokens de canal y capa densa, cada una con residuo y LayerNorm."""

    def __init__(self, d: int, cabezas: int, densa: int, abandono: float) -> None:
        super().__init__()
        self.atencion = nn.MultiheadAttention(d, cabezas, dropout=abandono, batch_first=True)
        self.norma1, self.norma2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.densa = nn.Sequential(nn.Linear(d, densa), nn.ReLU(), nn.Dropout(abandono), nn.Linear(densa, d))
        self.abandono = nn.Dropout(abandono)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.norma1(h + self.abandono(self.atencion(h, h, h, need_weights=True)[0]))
        return self.norma2(h + self.abandono(self.densa(h)))


class ITransformer(nn.Module):
    def __init__(self, d: dict, abandono: float = 0.0) -> None:
        super().__init__()
        self.embedding = nn.Linear(d["ventana"], D_ITR)
        self.capas = nn.ModuleList(CapaITransformer(D_ITR, CABEZAS_ITR, DENSA_ITR, ABANDONO_ITR)
                                   for _ in range(CAPAS_ITR))
        self.proyeccion = nn.Linear(D_ITR, HORIZONTE)
        self.cabeza = Cabeza(d["n_canales"] * HORIZONTE, d["n_covariables"], d["cardinalidades"], abandono)

    def pronostico(self, x: torch.Tensor) -> torch.Tensor:
        """Pronóstico por canal, (lote, n_canales · horizonte): un token por canal."""
        h = self.embedding(x.transpose(1, 2))
        for capa in self.capas:
            h = capa(h)
        return self.proyeccion(h).flatten(1)

    def forward(self, lote) -> torch.Tensor:
        return self.cabeza(self.pronostico(lote.x), lote)


class NormaLotes(nn.Module):
    """Normalización por lotes sobre la última dimensión de (lote, posiciones, d)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.norma = nn.BatchNorm1d(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norma(x.transpose(1, 2)).transpose(1, 2)


class CapaPatchTST(nn.Module):
    """Capa del codificador: atención y capa densa, cada una con residuo y normalización por lotes."""

    def __init__(self, d: int, cabezas: int, densa: int, abandono: float) -> None:
        super().__init__()
        self.atencion = nn.MultiheadAttention(d, cabezas, dropout=abandono, batch_first=True)
        self.norma1, self.norma2 = NormaLotes(d), NormaLotes(d)
        self.densa = nn.Sequential(nn.Linear(d, densa), nn.GELU(), nn.Dropout(abandono), nn.Linear(densa, d))
        self.abandono = nn.Dropout(abandono)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # need_weights=True evita la ruta rápida de atención, cuyo retroceso en GPU no es determinista.
        x = self.norma1(x + self.abandono(self.atencion(x, x, x, need_weights=True)[0]))
        return self.norma2(x + self.abandono(self.densa(x)))


class PatchTST(nn.Module):
    def __init__(self, d: dict, abandono: float = 0.0) -> None:
        super().__init__()
        self.n_parches = (d["ventana"] + PASO_PARCHE - PARCHE) // PASO_PARCHE + 1
        self.proyeccion = nn.Linear(PARCHE, D_PATCHTST)
        self.posicion = nn.Parameter(torch.empty(self.n_parches, D_PATCHTST).uniform_(-0.02, 0.02))
        self.abandono = nn.Dropout(ABANDONO_PATCHTST)
        self.capas = nn.ModuleList(CapaPatchTST(D_PATCHTST, CABEZAS_PATCHTST, DENSA_PATCHTST, ABANDONO_PATCHTST)
                                   for _ in range(CAPAS_PATCHTST))
        self.pronosticador = nn.Linear(self.n_parches * D_PATCHTST, HORIZONTE)
        self.cabeza = Cabeza(d["n_canales"] * HORIZONTE, d["n_covariables"], d["cardinalidades"], abandono)

    def parches(self, x: torch.Tensor) -> torch.Tensor:
        """(lote, ventana, canales) -> (lote · canales, n_parches, PARCHE), con relleno al final."""
        serie = x.transpose(1, 2).reshape(-1, x.shape[1])
        serie = torch.cat([serie, serie[:, -1:].expand(-1, PASO_PARCHE)], dim=1)
        return serie.unfold(1, PARCHE, PASO_PARCHE)

    def pronostico(self, x: torch.Tensor) -> torch.Tensor:
        """Pronóstico por canal, (lote, n_canales · horizonte)."""
        z = self.abandono(self.proyeccion(self.parches(x)) + self.posicion)
        for capa in self.capas:
            z = capa(z)
        return self.pronosticador(z.flatten(1)).reshape(x.shape[0], -1)

    def forward(self, lote) -> torch.Tensor:
        return self.cabeza(self.pronostico(lote.x), lote)


class Compuerta(nn.Module):
    """Unidad lineal con compuerta (GLU): sigmoide(W4 x) · (W5 x)."""

    def __init__(self, entrada: int, salida: int) -> None:
        super().__init__()
        self.puerta, self.valor = nn.Linear(entrada, salida), nn.Linear(entrada, salida)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.puerta(x)) * self.valor(x)


class SumaConCompuerta(nn.Module):
    """Conexión residual con compuerta: LayerNorm(atajo + GLU(dropout(x)))."""

    def __init__(self, d: int, abandono: float) -> None:
        super().__init__()
        self.abandono, self.compuerta, self.norma = nn.Dropout(abandono), Compuerta(d, d), nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, atajo: torch.Tensor) -> torch.Tensor:
        return self.norma(atajo + self.compuerta(self.abandono(x)))


class GRN(nn.Module):
    """Red residual con compuerta del TFT, con contexto opcional."""

    def __init__(self, entrada: int, oculta: int, salida: int, abandono: float, contexto: int | None = None) -> None:
        super().__init__()
        self.capa_entrada = nn.Linear(entrada, oculta)
        self.capa_contexto = nn.Linear(contexto, oculta, bias=False) if contexto is not None else None
        self.capa_oculta = nn.Linear(oculta, oculta)
        self.atajo = nn.Linear(entrada, salida) if entrada != salida else nn.Identity()
        self.abandono, self.compuerta, self.norma = nn.Dropout(abandono), Compuerta(oculta, salida), nn.LayerNorm(salida)

    def forward(self, a: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        eta = self.capa_entrada(a)
        if self.capa_contexto is not None:
            eta = eta + self.capa_contexto(c)
        eta = self.capa_oculta(nn.functional.elu(eta))
        return self.norma(self.atajo(a) + self.compuerta(self.abandono(eta)))


class SeleccionVariables(nn.Module):
    """Pondera n variables ya proyectadas a d dimensiones; devuelve la mezcla y los pesos."""

    def __init__(self, n: int, d: int, abandono: float, contexto: int | None = None) -> None:
        super().__init__()
        self.pesos = GRN(n * d, d, n, abandono, contexto)
        self.por_variable = nn.ModuleList(GRN(d, d, d, abandono) for _ in range(n))

    def forward(self, variables: torch.Tensor, c: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """variables: (..., n, d); c: (..., contexto)."""
        pesos = torch.softmax(self.pesos(variables.flatten(-2), c), dim=-1)
        procesadas = torch.stack([g(variables[..., j, :]) for j, g in enumerate(self.por_variable)], dim=-2)
        return (pesos.unsqueeze(-1) * procesadas).sum(dim=-2), pesos


class AtencionInterpretable(nn.Module):
    """Atención de varias cabezas con valores compartidos; las cabezas se promedian."""

    def __init__(self, d: int, cabezas: int, abandono: float) -> None:
        super().__init__()
        self.d_cabeza = d // cabezas
        self.consultas = nn.ModuleList(nn.Linear(d, self.d_cabeza) for _ in range(cabezas))
        self.claves = nn.ModuleList(nn.Linear(d, self.d_cabeza) for _ in range(cabezas))
        self.valores = nn.Linear(d, self.d_cabeza)
        self.salida = nn.Linear(self.d_cabeza, d, bias=False)
        self.abandono = nn.Dropout(abandono)

    def forward(self, consulta: torch.Tensor, memoria: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """consulta: (lote, d); memoria: (lote, T, d). Devuelve (lote, d) y los pesos (lote, T)."""
        v = self.valores(memoria)
        pesos = []
        for q, k in zip(self.consultas, self.claves):
            puntaje = torch.einsum("bd,btd->bt", q(consulta), k(memoria)) / math.sqrt(self.d_cabeza)
            pesos.append(torch.softmax(puntaje, dim=-1))
        medios = torch.stack(pesos).mean(dim=0)
        return self.salida(torch.einsum("bt,btd->bd", self.abandono(medios), v)), medios


class TFT(nn.Module):
    def __init__(self, d: dict, abandono: float = 0.0, estado: int = D_TFT, cabezas: int = CABEZAS_TFT,
                 abandono_cuerpo: float = ABANDONO_TFT) -> None:
        super().__init__()
        n_estaticas = len(d["cardinalidades"]) + d["n_covariables"]
        self.emb_categoricas = nn.ModuleList(nn.Embedding(n, estado) for n in d["cardinalidades"])
        self.emb_covariables = nn.ModuleList(nn.Linear(1, estado) for _ in range(d["n_covariables"]))
        self.emb_canales = nn.ModuleList(nn.Linear(1, estado) for _ in range(d["n_canales"]))
        self.seleccion_estatica = SeleccionVariables(n_estaticas, estado, abandono_cuerpo)
        self.contextos = nn.ModuleDict({k: GRN(estado, estado, estado, abandono_cuerpo)
                                        for k in ("seleccion", "enriquecimiento", "oculto", "celda")})
        self.seleccion_temporal = SeleccionVariables(d["n_canales"], estado, abandono_cuerpo, contexto=estado)
        self.lstm = nn.LSTM(estado, estado, batch_first=True)
        self.tras_lstm = SumaConCompuerta(estado, abandono_cuerpo)
        self.enriquecimiento = GRN(estado, estado, estado, abandono_cuerpo, contexto=estado)
        self.atencion = AtencionInterpretable(estado, cabezas, abandono_cuerpo)
        self.tras_atencion = SumaConCompuerta(estado, abandono_cuerpo)
        self.posicional = GRN(estado, estado, estado, abandono_cuerpo)
        self.tras_bloque = SumaConCompuerta(estado, abandono_cuerpo)
        self.cabeza = Cabeza(estado, d["n_covariables"], d["cardinalidades"], abandono)

    def representacion(self, lote) -> tuple[torch.Tensor, dict]:
        """Vector de la última semana, (lote, estado), y los pesos interpretables."""
        estaticas = torch.stack(
            [e(lote.categoricas[:, i]) for i, e in enumerate(self.emb_categoricas)]
            + [e(lote.covariables[:, i:i + 1]) for i, e in enumerate(self.emb_covariables)], dim=1)
        estatico, pesos_estaticos = self.seleccion_estatica(estaticas)
        c = {k: g(estatico) for k, g in self.contextos.items()}

        canales = torch.stack([e(lote.x[:, :, i:i + 1]) for i, e in enumerate(self.emb_canales)], dim=2)
        contexto_t = c["seleccion"].unsqueeze(1).expand(-1, lote.x.shape[1], -1)
        entrada, pesos_temporales = self.seleccion_temporal(canales, contexto_t)

        salida, _ = self.lstm(entrada, (c["oculto"].unsqueeze(0), c["celda"].unsqueeze(0)))
        phi = self.tras_lstm(salida, entrada)
        theta = self.enriquecimiento(phi, c["enriquecimiento"].unsqueeze(1).expand_as(phi))
        atendido, pesos_atencion = self.atencion(theta[:, -1], theta)
        delta = self.tras_atencion(atendido, theta[:, -1])
        final = self.tras_bloque(self.posicional(delta), phi[:, -1])
        return final, {"estaticas": pesos_estaticos, "canales": pesos_temporales, "atencion": pesos_atencion}

    def forward(self, lote) -> torch.Tensor:
        return self.cabeza(self.representacion(lote)[0], lote)


PUBLICADOS = {"dlinear": DLinear, "nbeats": NBEATS, "nhits": NHITS, "patchtst": PatchTST,
              "itransformer": ITransformer, "tft": TFT}


REFERENCIA_E2 = ["gru", "rnn", "tcn", "transformer"]   # Top 10 sin diseño publicado
MODELOS_E2 = [*PUBLICADOS, *REFERENCIA_E2]


def construir_e2(nombre: str, dimensiones: dict, abandono: float = 0.0) -> nn.Module:
    """Crea cualquiera de los diez del Top 10: los publicados con su artículo, los demás con la
    arquitectura de referencia de la sección 14.3 (su cabeza no lleva abandono)."""
    if nombre in REFERENCIA_E2:
        from arquitecturas import REFERENCIA, construir
        return construir(nombre, dimensiones, *REFERENCIA)
    return construir_publicado(nombre, dimensiones, abandono)


def construir_publicado(nombre: str, dimensiones: dict, abandono: float = 0.0) -> nn.Module:
    """Crea un modelo publicado con su arquitectura del artículo; solo el abandono de la cabeza varía."""
    if nombre not in PUBLICADOS:
        raise ValueError(f"Modelo publicado desconocido: {nombre}. Opciones: {sorted(PUBLICADOS)}.")
    return PUBLICADOS[nombre](dimensiones, abandono)
