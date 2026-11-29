"""Carga y caché de los datos del dashboard. Solo lee archivos de resultados ya calculados.

Ninguna cifra se escribe a mano: cada función lee su archivo del repositorio. Si un archivo falta,
porque su corrida o su rama todavía no está, la función devuelve None y la página lo dice.
"""
from __future__ import annotations

import ast
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data" / "dashboard"
EDA = RAIZ / "eda" / "resultados"

NOMBRES = {
    "original": "Modelo original", "cnn": "CNN (E1)", "lstm": "LSTM (E1)", "mlp": "MLP (E1)",
    "lineal": "Referencia lineal", "mlp_e2": "MLP (E2)", "tft": "TFT", "transformer": "Transformer",
    "patchtst": "PatchTST", "rnn": "RNN simple", "gru": "GRU", "dlinear": "DLinear", "nbeats": "N-BEATS",
    "tcn": "TCN", "nhits": "N-HiTS", "itransformer": "iTransformer",
    "mediana_entrenamiento": "Mediana del entrenamiento", "persistencia": "Persistencia",
    "ingenuo_estacional": "Ingenuo estacional",
}
REFERENCIAS = ["mediana_entrenamiento", "persistencia", "ingenuo_estacional"]


def nombre(m: str) -> str:
    return NOMBRES.get(m, m)


def _json(ruta: Path) -> dict | None:
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def _csv(ruta: Path) -> pd.DataFrame | None:
    return pd.read_csv(ruta) if ruta.exists() else None


@lru_cache(maxsize=None)
def descripcion() -> dict | None:
    return _json(EDA / "problema_descripcion.json")


@lru_cache(maxsize=None)
def general() -> dict | None:
    return _json(EDA / "general_resultados.json")


@lru_cache(maxsize=None)
def series() -> dict | None:
    return _json(EDA / "series_resultados.json")


@lru_cache(maxsize=None)
def limitacion() -> dict | None:
    return _json(RAIZ / "resultados" / "piloto_limitacion_e2.json")


@lru_cache(maxsize=None)
def tabla_modelos() -> tuple[pd.DataFrame | None, str]:
    """La tabla de 2025 con más semillas que haya en la rama, y de dónde salió.

    Si está el análisis del E3, se arma de sus métricas por corrida (incluye el modelo original) y se le
    agregan las referencias ingenuas de la tabla de diez semillas.
    """
    e3 = RAIZ / "estadistica" / "resultados_e3" / "metricas_por_corrida.csv"
    if e3.exists():
        m = pd.read_csv(e3)
        auc = "auc_interrupcion" if "auc_interrupcion" in m else "auc"
        t = (m.groupby("modelo").agg(semillas=("semilla", "nunique"), mae_media=("mae", "mean"), mae_de=("mae", "std"),
                                     auc=(auc, "mean")).reset_index())
        ref = RAIZ / "resultados" / "semillas_e3" / "comparacion_10" / "tabla_por_modelo.csv"
        if ref.exists():
            r = pd.read_csv(ref)
            t = pd.concat([t, r[r["semillas"] == 1][["modelo", "semillas", "mae_media", "mae_de", "auc"]]], ignore_index=True)
        return t, str(e3.relative_to(RAIZ))
    for ruta in [RAIZ / "estadistica" / "resultados_e3" / "tabla_por_modelo.csv",
                 RAIZ / "resultados" / "semillas_e3" / "comparacion_10" / "tabla_por_modelo.csv",
                 RAIZ / "estadistica" / "resultados_e2" / "tabla_por_modelo.csv"]:
        if ruta.exists():
            return pd.read_csv(ruta), str(ruta.relative_to(RAIZ))
    return None, ""


@lru_cache(maxsize=None)
def contrastes_cnn() -> pd.DataFrame | None:
    """Diferencia de MAE de cada modelo frente a la CNN con su IC 95 % por bloques."""
    _, fuente = tabla_modelos()
    carpeta = (RAIZ / fuente).parent if fuente else RAIZ / "estadistica" / "resultados_e2"
    t = _csv(carpeta / "familia_f1_frente_cnn.csv")
    if t is None:
        return None
    ic = t["ic95_bloques"].map(ast.literal_eval)
    return t.assign(ic_inf=ic.map(lambda v: v[0]), ic_sup=ic.map(lambda v: v[1]))


@lru_cache(maxsize=None)
def segmentos() -> pd.DataFrame | None:
    return _csv(RAIZ / "resultados" / "exploratorios_e2" / "segmentos.csv")


@lru_cache(maxsize=None)
def cobertura_conforme() -> pd.DataFrame | None:
    return _csv(RAIZ / "resultados" / "exploratorios_e2" / "conforme_resumen.csv")


@lru_cache(maxsize=None)
def costo() -> pd.DataFrame | None:
    return _csv(RAIZ / "resultados" / "costo_inferencia.csv")


@lru_cache(maxsize=None)
def muestra() -> tuple[pd.DataFrame, dict[str, np.ndarray]] | None:
    meta, arr = DATOS / "muestra_2025.csv", DATOS / "muestra_2025.npz"
    if not (meta.exists() and arr.exists()):
        return None
    m = pd.read_csv(meta, dtype={"cod_mpio": str})
    a = np.load(arr)
    datos = {k: a[k] for k in ("x", "covariables", "categoricas", "fila")}
    if not np.array_equal(datos["fila"], m["fila"].to_numpy()):
        raise ValueError("muestra_2025.csv y muestra_2025.npz no tienen las mismas filas.")
    m["etiqueta"] = m["municipio"].str.title() + " → " + m["mercado"]
    return m, datos


@lru_cache(maxsize=None)
def intervalos() -> pd.DataFrame | None:
    return _csv(DATOS / "intervalos_2025.csv")


@lru_cache(maxsize=None)
def historia() -> pd.DataFrame | None:
    ruta = DATOS / "series_muestra.csv"
    return pd.read_csv(ruta, dtype={"cod_mpio": str}) if ruta.exists() else None


def leer_texto(relativa: str) -> str | None:
    ruta = RAIZ / relativa
    return ruta.read_text(encoding="utf-8") if ruta.exists() else None
