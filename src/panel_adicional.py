"""Adaptador de los conjuntos adicionales al formato del panel SIPSA (preregistro/conjuntos_adicionales.md).

Cada conjunto se vuelve un panel con las columnas que usan `ventanas.py`, `metricas.py` y `correr.py`,
así que las ventanas, los modelos y las métricas son los mismos del problema principal:

* `mercado` es el identificador de la serie y `cod_mpio` vale "0": un corredor por serie.
* `tasa_t` es el valor de la serie en t, y `base8`, `cv8`, `pend8_rel`, `activas8` y `activas26` se
  calculan como en `src/armado_panel/02_construir_panel.py`, solo con el pasado de t.
* Elegibilidad igual a la del panel: valor de t+1 observado, `activas8 >= 4`, `base8 > 0` y valor de t
  observado. Objetivo `y_reg = log1p(tasa_t1 / base8)`.

Partición por posición (sección 5 del preregistro): las series se alinean por su final en un calendario
sintético (`semana`), de modo que las últimas 52 semanas objetivo de todas las series son la prueba. Entre
el fin del entrenamiento y la prueba hay 8 semanas de hueco. La validación es el bloque externo 4 de
`datos.pliegues_externos` sobre el entrenamiento, como el k4 del panel. La fecha real, cuando existe, solo
sirve para `sem_sin` y `sem_cos`.

Uso:
    python src/panel_adicional.py construir     # arma los tres paneles en datos/adicionales/
    python src/panel_adicional.py congelar      # guarda o verifica el hash de cada prueba
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from config import CANALES, HUECO, RAIZ
from conjuntos_adicionales import CARPETA, CONJUNTOS, seleccionar, series
from datos import pliegues_externos, pliegues_internos
from metricas import escala_mase
from ventanas import Transformador, construir_conjunto

SEMANAS_PRUEBA = 52
VENTANA_BASE = 8       # como VENTANA en 02_construir_panel.py
MIN_ACTIVAS = 4
ORIGEN = pd.Timestamp("2000-01-03")   # lunes; el calendario sintético empieza aquí
RUTA_HASH = RAIZ / "preregistro" / "hash_prueba_adicionales.json"

COVARIABLES_LOG = ["ratio_t", "ratio_t_1"]
COVARIABLES_BASE = ["log_base8", "cv8", "pend8_rel", "activas8", "activas26"]
CALENDARIO = ["sem_sin", "sem_cos"]
CON_INDICADOR = ["ratio_t_1"]
# Las cabezas de los modelos esperan las cuatro categóricas del panel (modelos.DIM_EMBEDDING). El
# identificador de la serie ocupa la primera posición; las otras tres reciben una categoría constante,
# así la arquitectura no cambia (su embedding actúa como un sesgo).
CATEGORICAS = ["mercado", "cat_constante_2", "cat_constante_3", "cat_constante_4"]
CON_FECHAS = {"m4_semanal", "ilinet"}


def covariables(nombre: str) -> list[str]:
    return COVARIABLES_BASE + (CALENDARIO if nombre in CON_FECHAS else [])


def pendiente(y: np.ndarray) -> float:
    """Copia literal de `pendiente` en 02_construir_panel.py: mínimos cuadrados, ignorando NaN."""
    m = ~np.isnan(y)
    if m.sum() < 3:
        return np.nan
    x = np.arange(len(y))[m]
    yy = y[m]
    xc = x - x.mean()
    return float((xc * (yy - yy.mean())).sum() / (xc ** 2).sum())


def epiweek_a_fecha(epiweek: int) -> pd.Timestamp:
    """Domingo de inicio de la semana epidemiológica MMWR: la semana 1 contiene el 4 de enero."""
    anio, semana = divmod(int(epiweek), 100)
    cuatro = pd.Timestamp(anio, 1, 4)
    return cuatro - pd.Timedelta(days=(cuatro.dayofweek + 1) % 7) + pd.Timedelta(weeks=semana - 1)


def fecha_inicio(nombre: str, inicio) -> pd.Timestamp | None:
    if nombre == "ilinet":
        return epiweek_a_fecha(inicio)
    if nombre == "m4_semanal" and isinstance(inicio, str):
        return pd.Timestamp(inicio.split(" ")[0])
    return None


def panel_serie(serie: str, valores: np.ndarray, desplazamiento: int, fecha0: pd.Timestamp | None) -> pd.DataFrame:
    """Filas de una serie, de t = 0 a t = n-2, con las variables del panel calculadas con el pasado."""
    s = pd.Series(valores, dtype=float)
    n = len(s)
    activa = (s > 0).astype(float).where(s.notna())
    base = s.rolling(VENTANA_BASE, min_periods=MIN_ACTIVAS).mean()
    f = pd.DataFrame({
        "mercado": serie, "cod_mpio": "0",
        "semana": ORIGEN + pd.to_timedelta(7 * (np.arange(n) + desplazamiento), unit="D"),
        "tasa_t": s, "tasa_t1": s.shift(-1), "tasa_t_1": s.shift(1), "base8": base,
        "std8": s.rolling(VENTANA_BASE, min_periods=MIN_ACTIVAS).std(),
        "pend8": s.rolling(VENTANA_BASE, min_periods=MIN_ACTIVAS).apply(pendiente, raw=True),
        "activas8": activa.rolling(VENTANA_BASE, min_periods=1).sum(),
        "activas26": activa.rolling(26, min_periods=1).mean(),
    })
    if fecha0 is not None:
        semana_anio = (fecha0 + pd.to_timedelta(7 * (np.arange(n) + 1), unit="D")).isocalendar().week.astype(int)
        f["sem_sin"] = np.sin(2 * np.pi * semana_anio.to_numpy() / 52.18)
        f["sem_cos"] = np.cos(2 * np.pi * semana_anio.to_numpy() / 52.18)
    return f.iloc[:-1]   # la última semana no tiene objetivo


def construir_panel(nombre: str) -> pd.DataFrame:
    """Panel de las series incluidas por `conjuntos_adicionales.seleccionar`, alineadas por el final."""
    s = series(nombre)
    s = s[seleccionar(nombre, s)["incluida"].to_numpy()].reset_index(drop=True)
    largo_max = int(s["valores"].map(len).max())
    p = pd.concat([panel_serie(r.serie, r.valores, largo_max - len(r.valores), fecha_inicio(nombre, r.inicio))
                   for r in s.itertuples()], ignore_index=True)
    p = p[p["tasa_t1"].notna() & (p["activas8"] >= MIN_ACTIVAS) & (p["base8"] > 0) & p["tasa_t"].notna()].copy()
    p["ratio_t"] = p["tasa_t"] / p["base8"]
    p["ratio_t_1"] = p["tasa_t_1"] / p["base8"]
    p["cv8"] = p["std8"] / p["base8"]
    p["pend8_rel"] = p["pend8"] / p["base8"]
    p["log_base8"] = np.log1p(p["base8"])
    p["semana_t1"] = p["semana"] + pd.Timedelta(days=7)
    return p.drop(columns=["tasa_t_1", "std8", "pend8"]).reset_index(drop=True)


def ruta_panel(nombre: str):
    return CARPETA / nombre / "panel.parquet"


def limites(p: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(fin del entrenamiento, inicio de la prueba), por semana objetivo."""
    ultima = p["semana_t1"].max()
    inicio_prueba = ultima - pd.Timedelta(weeks=SEMANAS_PRUEBA - 1)
    return inicio_prueba - pd.Timedelta(weeks=HUECO + 1), inicio_prueba


def cargar_panel_adicional(nombre: str, incluir_prueba: bool = False) -> pd.DataFrame:
    """Como `datos.cargar_panel`: por defecto no devuelve ninguna fila posterior al fin del entrenamiento."""
    p = pd.read_parquet(ruta_panel(nombre))
    fin_train, _ = limites(p)
    if not incluir_prueba:
        p = p[p["semana_t1"] <= fin_train]
    p = p.sort_values(["semana_t1", "mercado", "cod_mpio"], kind="mergesort").reset_index(drop=True)
    p["fila"] = np.arange(len(p), dtype=np.int64)
    for c in CATEGORICAS[1:]:
        p[c] = "0"
    p["ratio_t1"] = p["tasa_t1"] / p["base8"]
    p["y_reg"] = np.log1p(p["ratio_t1"])
    return p


class TransformadorAdicional(Transformador):
    """El `Transformador` del panel con las listas de columnas de cada conjunto."""

    def __init__(self, nombre: str):
        self.log, self.cov, self.ind, self.cat = COVARIABLES_LOG, covariables(nombre), CON_INDICADOR, CATEGORICAS

    def _x(self, p: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.log1p(p[c].to_numpy(dtype=np.float64)) for c in self.log]
                               + [p[c].to_numpy(dtype=np.float64) for c in self.cov])

    def ajustar(self, p, filas):
        t = p.iloc[filas]
        X = self._x(t)
        self.mediana = np.nanmedian(X, axis=0)
        imputada = np.where(np.isnan(X), self.mediana, X)
        self.media, self.desvio = imputada.mean(axis=0), imputada.std(axis=0)
        self.desvio[self.desvio == 0] = 1.0
        self.vocabulario = {c: {v: i + 1 for i, v in enumerate(sorted(t[c].astype(str).unique()))}
                            for c in self.cat}
        return self

    def covariables(self, p):
        X = self._x(p)
        escaladas = (np.where(np.isnan(X), self.mediana, X) - self.media) / self.desvio
        ausente = np.column_stack([p[c].isna().to_numpy() for c in self.ind])
        return np.hstack([escaladas, ausente]).astype(np.float32)

    def categoricas(self, p):
        return np.column_stack([p[c].astype(str).map(self.vocabulario[c]).fillna(0).to_numpy(dtype=np.int64)
                                for c in self.cat])

    def cardinalidades(self):
        return [len(self.vocabulario[c]) + 1 for c in self.cat]


@dataclass
class DatosPliegueAdicional:
    entrenamiento: object
    parada: object
    evaluacion: object
    escala_mase: float
    dimensiones: dict


def _armar(nombre, p, filas_tr, filas_parada, filas_eval, ventana, escala) -> DatosPliegueAdicional:
    t = TransformadorAdicional(nombre).ajustar(p, filas_tr)
    tr = construir_conjunto(p, filas_tr, t, ventana)
    return DatosPliegueAdicional(
        entrenamiento=tr,
        parada=construir_conjunto(p, filas_parada, t, ventana) if filas_parada is not None else None,
        evaluacion=construir_conjunto(p, filas_eval, t, ventana), escala_mase=escala,
        dimensiones={"ventana": ventana, "n_canales": len(CANALES), "n_covariables": tr.covariables.shape[1],
                     "cardinalidades": t.cardinalidades()})


def preparar_validacion(nombre: str, p: pd.DataFrame, ventana: int) -> DatosPliegueAdicional:
    """Bloque k4 sobre el panel sin prueba: elige la tasa. Igual a `correr.preparar_pliegue(p, 4)`."""
    externo_tr, externo_va = pliegues_externos(p)[-1]
    interno_tr, interno_va = pliegues_internos(p["semana_t1"].iloc[externo_tr])[-1]
    filas_tr = externo_tr[interno_tr]
    return _armar(nombre, p, filas_tr, externo_tr[interno_va], externo_va, ventana, escala_mase(p, filas_tr))


def _filas_prueba(p: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    fin_train, inicio_prueba = limites(p)
    return np.flatnonzero(p["semana_t1"] <= fin_train), np.flatnonzero(p["semana_t1"] >= inicio_prueba)


def preparar_prueba(nombre: str, p: pd.DataFrame, ventana: int) -> DatosPliegueAdicional:
    """Etapa 1 de la definitiva: parada temprana con el último bloque interno; fija la época."""
    todo_tr, prueba = _filas_prueba(p)
    interno_tr, interno_va = pliegues_internos(p["semana_t1"].iloc[todo_tr])[-1]
    return _armar(nombre, p, todo_tr[interno_tr], todo_tr[interno_va], prueba, ventana, escala_mase(p, todo_tr))


def preparar_reentrenamiento(nombre: str, p: pd.DataFrame, ventana: int) -> DatosPliegueAdicional:
    """Etapa 2: todo el entrenamiento, sin parada; este modelo evalúa la prueba."""
    todo_tr, prueba = _filas_prueba(p)
    return _armar(nombre, p, todo_tr, None, prueba, ventana, escala_mase(p, todo_tr))


# Columnas del hash: identidad de la fila y valores observados. Las covariables derivadas (cv8 y las
# demás) salen de estos mismos valores y varían en el último decimal entre procesadores (ARM del Mac
# y x86 de Colab), así que no entran. El hash anterior, con todas las columnas, queda en
# `preregistro/hash_prueba_adicionales.json` bajo "anterior".
COLUMNAS_HASH = ["cod_mpio", "mercado", "semana", "semana_t1", "base8", "tasa_t", "tasa_t1"]
METODO_HASH = ("sha256 del CSV de las filas de prueba del panel adaptado, solo las columnas "
               + ", ".join(COLUMNAS_HASH) + "; orden semana_t1, mercado, cod_mpio; fechas %Y-%m-%d; "
               "decimales %.10g")


def hash_prueba(nombre: str) -> tuple[str, int]:
    """sha256 del CSV de las filas de prueba (identidad y valores observados), sin mostrarlas."""
    p = pd.read_parquet(ruta_panel(nombre), columns=COLUMNAS_HASH)
    _, inicio_prueba = limites(p)
    t = p[p["semana_t1"] >= inicio_prueba].sort_values(["semana_t1", "mercado", "cod_mpio"], kind="mergesort")
    t = t[COLUMNAS_HASH].copy()
    for c in t.columns:
        if pd.api.types.is_datetime64_any_dtype(t[c]):
            t[c] = t[c].dt.strftime("%Y-%m-%d")
    texto = t.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    return hashlib.sha256(texto.encode("utf-8")).hexdigest(), len(t)


def verificar_hash(nombre: str) -> str:
    guardado = json.loads(RUTA_HASH.read_text(encoding="utf-8"))[nombre]["sha256"]
    valor, _ = hash_prueba(nombre)
    if valor != guardado:
        raise RuntimeError(f"La prueba de {nombre} cambió. Guardado {guardado}, ahora {valor}.")
    return valor


def resumen_entrenamiento(nombre: str) -> dict:
    """Cifras solo del entrenamiento (para el eje de desbalance del preregistro)."""
    p = cargar_panel_adicional(nombre)
    fin_train, _ = limites(pd.read_parquet(ruta_panel(nombre), columns=["semana_t1"]))
    return {"filas_entrenamiento": int(len(p)), "series": int(p["mercado"].nunique()),
            "fin_entrenamiento": str(fin_train.date()),
            "frac_interrupcion": float((p["ratio_t1"] < 0.5).mean()),
            "frac_objetivo_cero": float((p["tasa_t1"] == 0).mean())}


def main() -> int:
    orden = sys.argv[1:]
    if orden == ["construir"]:
        resumen = {}
        for n in CONJUNTOS:
            construir_panel(n).to_parquet(ruta_panel(n), index=False)
            resumen[n] = resumen_entrenamiento(n)
        salida = RAIZ / "resultados" / "conjuntos_adicionales" / "resumen_paneles.json"
        salida.write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
        print(json.dumps(resumen, indent=2, ensure_ascii=False))
        return 0
    if orden == ["congelar"]:
        guardado = json.loads(RUTA_HASH.read_text(encoding="utf-8")) if RUTA_HASH.exists() else {}
        for n in CONJUNTOS:
            valor, filas = hash_prueba(n)
            if n in guardado and guardado[n]["metodo"] == METODO_HASH:
                if guardado[n]["sha256"] != valor:
                    print(f"ERROR: la prueba de {n} cambió.")
                    return 1
                print(f"{n}: hash verificado ({filas} filas)")
            else:
                if n in guardado and guardado[n]["filas"] != filas:
                    print(f"ERROR: la prueba de {n} cambió de tamaño.")
                    return 1
                nuevo = {"sha256": valor, "filas": filas, "semanas": SEMANAS_PRUEBA, "metodo": METODO_HASH,
                         "fecha": str(date.today())}
                if n in guardado:
                    nuevo["anterior"] = {k: v for k, v in guardado[n].items() if k != "anterior"}
                guardado[n] = nuevo
                print(f"{n}: hash guardado ({filas} filas)")
        RUTA_HASH.write_text(json.dumps(guardado, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
