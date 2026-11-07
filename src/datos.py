"""Carga del panel, objetivo, variables espaciales y pliegues de la validación.

Viene de src/datos.py del Entregable 3 de Machine Learning, de los mismos autores. Los pliegues y
las variables son los mismos, para que las predicciones se puedan emparejar por `fila`.

La diferencia está en `cargar_panel`: por defecto lee solo hasta el fin del entrenamiento, de modo
que 2025 ni siquiera entra en memoria mientras se desarrolla.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import BallTree

from config import (DIVIPOLA, FIN_TRAIN, HUECO, INICIO_TEST, N_EXTERNOS, N_INTERNOS, PANEL,
                    SEMANAS_EXTERNO, UMBRAL_INTERRUPCION)

K_VECINOS = 8       # municipios vecinos
VENTANA_HIST = 26   # semanas de las tasas históricas de vecindad


def vecinos_knn(lat: np.ndarray, lon: np.ndarray, k: int = K_VECINOS) -> np.ndarray:
    """Devuelve los k municipios más cercanos a cada uno (haversine), sin incluirlo a él."""
    X = np.radians(np.column_stack([lat, lon]))
    _, idx = BallTree(X, metric="haversine").query(X, k=k + 1)
    return idx[:, 1:]


def municipios_divipola() -> pd.DataFrame:
    """Código y coordenadas de la cabecera de los municipios de la DIVIPOLA."""
    d = pd.read_csv(DIVIPOLA, dtype=str)
    d["cod_mpio"] = d["cod_mpio"].str.zfill(5)
    d["lat"] = d["latitud"].str.replace(",", ".").astype(float)
    d["lon"] = d["longitud"].str.replace(",", ".").astype(float)
    return d[["cod_mpio", "lat", "lon"]].drop_duplicates("cod_mpio").reset_index(drop=True)


def variables_espaciales(p: pd.DataFrame, k: int = K_VECINOS, ventana: int = VENTANA_HIST) -> pd.DataFrame:
    """Calcula las variables de vecindad con información hasta el cierre de la semana t.

    Una corredor-semana está en caída si `ratio_t < 0,5`.

    * `frac_caida_mpio_t`: fracción de los otros corredores del mismo municipio en caída en t.
    * `frac_caida_vec_t`: fracción de corredores de los k municipios vecinos en caída en t.
    * `tasa_int_vec26`: tasa de caída de los vecinos en las últimas 26 semanas.
    * `tasa_int_mpio26`: tasa de caída del propio municipio en las últimas 26 semanas.

    Returns
    -------
    DataFrame con las cuatro columnas, alineado con el índice de `p`.
    """
    caida = (p["ratio_t"] < UMBRAL_INTERRUPCION).astype(float)
    clave = pd.DataFrame({"cod_mpio": p["cod_mpio"].to_numpy(), "semana": p["semana"].to_numpy(),
                          "caida": caida.to_numpy()})
    g = clave.groupby(["semana", "cod_mpio"])["caida"].agg(["sum", "count"])
    # El grafo usa todos los municipios de la DIVIPOLA, un conjunto que no depende del tiempo. Un
    # vecino sin corredores activos en una semana aporta 0 al numerador y al denominador.
    divi = municipios_divipola()
    mpios = divi["cod_mpio"].to_numpy()
    S = g["sum"].unstack(fill_value=0.0).reindex(columns=mpios, fill_value=0.0)
    N = g["count"].astype(float).unstack(fill_value=0.0).reindex(columns=mpios, fill_value=0.0)
    semanas = pd.date_range(S.index.min(), S.index.max(), freq="W-MON")
    S, N = S.reindex(semanas, fill_value=0.0), N.reindex(semanas, fill_value=0.0)
    vec = vecinos_knn(divi["lat"].to_numpy(), divi["lon"].to_numpy(), k)
    A = np.zeros((len(mpios), len(mpios)))
    A[np.repeat(np.arange(len(mpios)), k), vec.ravel()] = 1.0

    Sv, Nv = S.to_numpy() @ A.T, N.to_numpy() @ A.T
    Sr = S.rolling(ventana, min_periods=1).sum().to_numpy()   # incluye t, no pasa de t
    Nr = N.rolling(ventana, min_periods=1).sum().to_numpy()
    Svr, Nvr = Sr @ A.T, Nr @ A.T

    with np.errstate(invalid="ignore", divide="ignore"):
        tablas = {
            "frac_caida_vec_t": Sv / Nv,
            "tasa_int_vec26": Svr / Nvr,
            "tasa_int_mpio26": Sr / Nr,
        }
    fila = pd.Index(semanas).get_indexer(p["semana"])
    col = pd.Index(mpios).get_indexer(p["cod_mpio"])
    out = pd.DataFrame(index=p.index)
    for nombre, M in tablas.items():
        out[nombre] = M[fila, col]
    s_m = S.to_numpy()[fila, col]
    n_m = N.to_numpy()[fila, col]
    with np.errstate(invalid="ignore", divide="ignore"):
        out["frac_caida_mpio_t"] = np.where(n_m > 1, (s_m - caida.to_numpy()) / (n_m - 1), np.nan)
    return out[["frac_caida_mpio_t", "frac_caida_vec_t", "tasa_int_vec26", "tasa_int_mpio26"]]


def cargar_panel(incluir_prueba: bool = False) -> pd.DataFrame:
    """Lee el panel y añade `fila`, `y_reg` y las variables espaciales.

    Parameters
    ----------
    incluir_prueba : solo True en la corrida definitiva. Por defecto no se lee ninguna fila con
        semana objetivo posterior al fin del entrenamiento.

    Returns
    -------
    DataFrame ordenado por semana objetivo. `fila` identifica cada observación y sirve para
    emparejar predicciones. Como el orden empieza por la semana objetivo, recortar el final del
    panel no cambia la `fila` de las semanas anteriores.
    """
    filtros = None if incluir_prueba else [("semana_t1", "<=", FIN_TRAIN)]
    p = pd.read_parquet(PANEL, filters=filtros)
    if not incluir_prueba and p["semana_t1"].max() > FIN_TRAIN:
        raise RuntimeError("Se leyeron filas posteriores al fin del entrenamiento.")
    p = p.sort_values(["semana_t1", "mercado", "cod_mpio"], kind="mergesort").reset_index(drop=True)
    p["fila"] = np.arange(len(p), dtype=np.int64)
    p["ratio_t1"] = p["tasa_t1"].fillna(0.0) / p["base8"]
    p["y_reg"] = np.log1p(p["ratio_t1"])
    return pd.concat([p, variables_espaciales(p)], axis=1)


def particion(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parte el panel por semana objetivo en (entrenamiento, prueba 2025)."""
    train = p[p["semana_t1"] <= FIN_TRAIN].reset_index(drop=True)
    test = p[p["semana_t1"] >= INICIO_TEST].reset_index(drop=True)
    return train, test


def pliegues_semanales(semanas: pd.Series, n_splits: int, gap: int = HUECO,
                       test_size: int | None = None):
    """Genera pliegues de ventana creciente sobre semanas completas.

    Ninguna semana queda partida entre conjuntos.

    Yields
    ------
    (posiciones de entrenamiento, posiciones de validación) sobre las filas de `semanas`.
    """
    s = pd.to_datetime(semanas).to_numpy()
    unicas = np.unique(s)
    tss = TimeSeriesSplit(n_splits=n_splits, gap=gap, test_size=test_size)
    for tr_w, va_w in tss.split(unicas):
        yield np.flatnonzero(np.isin(s, unicas[tr_w])), np.flatnonzero(np.isin(s, unicas[va_w]))


def pliegues_externos(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Devuelve los cuatro bloques externos de 52 semanas, cada uno con 8 semanas de hueco."""
    return list(pliegues_semanales(train["semana_t1"], N_EXTERNOS, HUECO, SEMANAS_EXTERNO))


def pliegues_internos(semanas: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Devuelve tres bloques de ventana creciente dentro de un entrenamiento externo."""
    return list(pliegues_semanales(semanas, N_INTERNOS, HUECO))
