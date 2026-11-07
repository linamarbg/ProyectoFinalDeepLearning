"""Ventanas de historia por corredor, con escalado y vocabularios ajustados solo en entrenamiento.

Cada observación es una fila del panel: el corredor c al cierre de la semana t, con objetivo en
t+1. Su ventana contiene las semanas t-L+1 ... t de ese corredor, de la más antigua a la más
reciente. El panel no es rectangular, así que una semana sin fila queda en cero y con la máscara en
False. El relleno con cero es provisional hasta que Camilo defina los faltantes.

Las ventanas no se copian. `din` guarda una vez las variables de cada fila del panel, e `indices`
dice qué filas forman cada ventana. Una ventana solo apunta a semanas <= t, y esa es la garantía
contra la fuga, aunque `din` contenga filas posteriores.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CATEGORICAS, DINAMICAS, DINAMICAS_LOG, ESTATICAS, ESTATICAS_LOG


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


def agregar_rezago(p: pd.DataFrame) -> pd.DataFrame:
    """Añade `y_rezago`: el y_reg de la fila t-1, que habla de la semana t y ya se conoce en t.

    El y_reg de la propia fila t es el objetivo y nunca entra como variable.
    """
    previa = fila_rezagada(*indices_temporales(p), 1)
    y = p["y_reg"].to_numpy()
    return p.assign(y_rezago=np.where(previa >= 0, y[previa], np.nan))


def _numericas(p: pd.DataFrame, con_log: list[str], sin_log: list[str]) -> np.ndarray:
    """Arma una matriz numérica; aplica log1p a las columnas muy asimétricas."""
    columnas = [np.log1p(p[c].to_numpy(dtype=np.float64)) for c in con_log]
    columnas += [p[c].to_numpy(dtype=np.float64) for c in sin_log]
    return np.column_stack(columnas)


def _estandarizar(X: np.ndarray, media: np.ndarray, desvio: np.ndarray) -> np.ndarray:
    """Estandariza e imputa con la media de entrenamiento, que tras escalar es cero."""
    return np.nan_to_num((X - media) / desvio, nan=0.0).astype(np.float32)


class Transformador:
    """Escalado y vocabularios ajustados solo con las filas de entrenamiento."""

    def ajustar(self, p: pd.DataFrame, filas: np.ndarray) -> "Transformador":
        """Calcula medias, desvíos y vocabularios con las filas `filas` de `p`."""
        t = p.iloc[filas]
        din = _numericas(t, DINAMICAS_LOG, DINAMICAS)
        est = _numericas(t, ESTATICAS_LOG, ESTATICAS)
        self.media_din, self.desvio_din = np.nanmean(din, axis=0), np.nanstd(din, axis=0)
        self.media_est, self.desvio_est = np.nanmean(est, axis=0), np.nanstd(est, axis=0)
        self.desvio_din[self.desvio_din == 0] = 1.0
        self.desvio_est[self.desvio_est == 0] = 1.0
        # El 0 queda para las categorías que no aparecen en entrenamiento.
        self.vocabulario = {c: {v: i + 1 for i, v in enumerate(sorted(t[c].astype(str).unique()))}
                            for c in CATEGORICAS}
        return self

    def dinamicas(self, p: pd.DataFrame) -> np.ndarray:
        """Devuelve las variables de cada fila, escaladas: (filas, n_dinamicas)."""
        return _estandarizar(_numericas(p, DINAMICAS_LOG, DINAMICAS), self.media_din, self.desvio_din)

    def estaticas(self, p: pd.DataFrame) -> np.ndarray:
        """Devuelve los atributos fijos de cada fila, escalados: (filas, n_estaticas)."""
        return _estandarizar(_numericas(p, ESTATICAS_LOG, ESTATICAS), self.media_est, self.desvio_est)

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

    din: np.ndarray          # (filas del panel, n_dinamicas), compartida entre conjuntos
    indices: np.ndarray      # (observaciones, ventana): filas de `din`, o -1 si la semana no existe
    estaticas: np.ndarray    # (observaciones, n_estaticas)
    categoricas: np.ndarray  # (observaciones, n_categoricas)
    y: np.ndarray            # (observaciones,)
    fila: np.ndarray         # identificador para emparejar predicciones
    semana_t1: np.ndarray    # semana objetivo

    def __len__(self) -> int:
        return len(self.y)


def construir_conjunto(p: pd.DataFrame, filas: np.ndarray, transformador: Transformador,
                       ventana: int, din: np.ndarray | None = None) -> ConjuntoVentanas:
    """Arma las ventanas de las filas `filas` del panel.

    Parameters
    ----------
    p : panel completo, con `y_rezago`. Debe contener la historia de `filas`.
    filas : posiciones en `p` de las observaciones del conjunto.
    transformador : ya ajustado con las filas de entrenamiento.
    ventana : número de semanas L, incluida t.
    din : matriz ya calculada con este transformador, para no repetirla entre conjuntos.
    """
    cid, w, pos = indices_temporales(p)
    semanas = w[filas, None] - np.arange(ventana - 1, -1, -1)   # (n, L): de t-L+1 a t
    corredores = np.broadcast_to(cid[filas, None], semanas.shape)
    existe = semanas >= 0
    indices = np.full(semanas.shape, -1, dtype=np.int32)
    indices[existe] = pos[corredores[existe], semanas[existe]]
    t = p.iloc[filas]
    return ConjuntoVentanas(
        din=transformador.dinamicas(p) if din is None else din,
        indices=indices,
        estaticas=transformador.estaticas(t),
        categoricas=transformador.categoricas(t),
        y=t["y_reg"].to_numpy(dtype=np.float64),
        fila=t["fila"].to_numpy(),
        semana_t1=t["semana_t1"].to_numpy(),
    )
