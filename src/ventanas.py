"""Ventanas de historia por corredor y covariables ajustadas solo en entrenamiento.

Sigue la propuesta de eda/decisiones_para_modelos.md. Cada observación es una fila del panel: el
corredor c al cierre de la semana t, con objetivo en t+1. Su ventana cubre las semanas t-L+1 ... t,
de la más antigua a la más reciente, con tres canales por semana τ:

* `nivel`: log1p(tasa_τ / base8_t), o 0 si no hay dato. Usa la base de la fila, que solo depende del
  pasado, así que este canal no necesita escalado.
* `observado`: 1 si el panel permite conocer la tasa de τ.
* `iniciado`: 1 si τ es igual o posterior a la primera aparición del corredor.

No se interpola ni se rellena hacia adelante: una semana sin dato puede ser una semana sin envíos.
Tampoco se descartan filas con la ventana incompleta. Las demás variables entran como covariables de
la fila t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CATEGORICAS, CON_INDICADOR, COVARIABLES, COVARIABLES_LOG


def indices_temporales(p: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ubica cada fila del panel por corredor y semana.

    Returns
    -------
    cid : identificador entero del corredor de cada fila (`mercado` + `cod_mpio`).
    w : número de semana de cada fila, desde la primera del panel.
    pos : matriz (corredor, semana) con la posición de la fila, o -1 si esa semana no existe.
    """
    clave = p["mercado"].astype(str) + "|" + p["cod_mpio"].astype(str)
    cid = pd.factorize(clave)[0]
    w = ((p["semana"] - p["semana"].min()).dt.days // 7).to_numpy()
    pos = np.full((cid.max() + 1, w.max() + 1), -1, dtype=np.int32)
    pos[cid, w] = np.arange(len(p), dtype=np.int32)
    if np.count_nonzero(pos >= 0) != len(p):
        raise ValueError("Hay más de una fila por corredor y semana.")
    return cid, w, pos


def fila_rezagada(cid: np.ndarray, w: np.ndarray, pos: np.ndarray, rezago: int) -> np.ndarray:
    """Devuelve la posición de la fila del mismo corredor `rezago` semanas antes, o -1 si no existe."""
    out = np.full(len(w), -1, dtype=np.int32)
    hay = w >= rezago
    out[hay] = pos[cid[hay], w[hay] - rezago]
    return out


def matriz_tasa(p: pd.DataFrame, cid: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Arma la matriz (corredor, semana) con la tasa que el panel permite conocer.

    Viene de `matriz_tasa` en eda/comun.py. Una semana τ tiene dato si existe la fila τ (`tasa_t`) o
    la fila τ-1 (`tasa_t1`). La matriz llega hasta t+1, porque contiene el objetivo de cada fila: por
    eso una ventana debe cortarse en la columna t.
    """
    tasas = np.full((cid.max() + 1, w.max() + 2), np.nan)
    tasas[cid, w + 1] = p["tasa_t1"].to_numpy()
    tasas[cid, w] = p["tasa_t"].to_numpy()
    return tasas


def canales_ventana(p: pd.DataFrame, filas: np.ndarray, ventana: int) -> np.ndarray:
    """Calcula los canales de las filas `filas`.

    Returns
    -------
    Arreglo (filas, ventana, 3) con `nivel`, `observado` e `iniciado`. La última semana es t.
    """
    cid, w, _ = indices_temporales(p)
    tasas = matriz_tasa(p, cid, w)
    primera = np.argmax(~np.isnan(tasas), axis=1)

    semanas = w[filas, None] + np.arange(-ventana + 1, 1)   # de t-L+1 a t: nunca t+1
    existe = semanas >= 0
    corredor = cid[filas, None]
    tasa = tasas[corredor, np.clip(semanas, 0, None)]
    tasa[~existe] = np.nan

    observado = ~np.isnan(tasa)
    base = p["base8"].to_numpy()[filas, None]
    nivel = np.where(observado, np.log1p(np.nan_to_num(tasa) / base), 0.0)
    iniciado = semanas >= primera[corredor]   # una semana anterior al panel nunca la alcanza
    return np.stack([nivel, observado, iniciado], axis=-1).astype(np.float32)


def _numericas(p: pd.DataFrame) -> np.ndarray:
    """Arma la matriz de covariables; aplica log1p a las columnas muy asimétricas."""
    columnas = [np.log1p(p[c].to_numpy(dtype=np.float64)) for c in COVARIABLES_LOG]
    columnas += [p[c].to_numpy(dtype=np.float64) for c in COVARIABLES]
    return np.column_stack(columnas)


class Transformador:
    """Imputación, escalado y vocabularios ajustados solo con las filas de entrenamiento."""

    def ajustar(self, p: pd.DataFrame, filas: np.ndarray) -> "Transformador":
        """Calcula medianas, medias, desvíos y vocabularios con las filas `filas` de `p`."""
        t = p.iloc[filas]
        X = _numericas(t)
        self.mediana = np.nanmedian(X, axis=0)
        imputada = np.where(np.isnan(X), self.mediana, X)
        self.media, self.desvio = imputada.mean(axis=0), imputada.std(axis=0)
        self.desvio[self.desvio == 0] = 1.0
        # El 0 queda para las categorías que no aparecen en entrenamiento.
        self.vocabulario = {c: {v: i + 1 for i, v in enumerate(sorted(t[c].astype(str).unique()))}
                            for c in CATEGORICAS}
        return self

    def covariables(self, p: pd.DataFrame) -> np.ndarray:
        """Devuelve las covariables escaladas, seguidas de los indicadores de ausencia."""
        X = _numericas(p)
        escaladas = (np.where(np.isnan(X), self.mediana, X) - self.media) / self.desvio
        ausente = np.column_stack([p[c].isna().to_numpy() for c in CON_INDICADOR])
        return np.hstack([escaladas, ausente]).astype(np.float32)

    def categoricas(self, p: pd.DataFrame) -> np.ndarray:
        """Devuelve los códigos enteros de las categorías: (filas, n_categoricas)."""
        codigos = [p[c].astype(str).map(self.vocabulario[c]).fillna(0).to_numpy(dtype=np.int64)
                   for c in CATEGORICAS]
        return np.column_stack(codigos)

    def cardinalidades(self) -> list[int]:
        """Devuelve el tamaño de cada vocabulario, contando el 0 de las categorías nuevas."""
        return [len(self.vocabulario[c]) + 1 for c in CATEGORICAS]


@dataclass
class ConjuntoVentanas:
    """Observaciones de un conjunto: entrenamiento, parada temprana o validación."""

    x: np.ndarray            # (observaciones, ventana, 3)
    covariables: np.ndarray  # (observaciones, n_covariables)
    categoricas: np.ndarray  # (observaciones, n_categoricas)
    y: np.ndarray            # (observaciones,)
    fila: np.ndarray         # identificador para emparejar predicciones
    semana_t1: np.ndarray    # semana objetivo

    def __len__(self) -> int:
        return len(self.y)


def construir_conjunto(p: pd.DataFrame, filas: np.ndarray, transformador: Transformador,
                       ventana: int) -> ConjuntoVentanas:
    """Arma las ventanas y covariables de las filas `filas` del panel.

    Parameters
    ----------
    p : panel completo. Debe contener la historia de `filas`.
    filas : posiciones en `p` de las observaciones del conjunto.
    transformador : ya ajustado con las filas de entrenamiento.
    ventana : número de semanas L, incluida t.
    """
    t = p.iloc[filas]
    return ConjuntoVentanas(
        x=canales_ventana(p, filas, ventana),
        covariables=transformador.covariables(t),
        categoricas=transformador.categoricas(t),
        y=t["y_reg"].to_numpy(dtype=np.float64),
        fila=t["fila"].to_numpy(),
        semana_t1=t["semana_t1"].to_numpy(),
    )
