"""Rutas, partición y funciones compartidas por los cuadernos del EDA.

La partición sigue DECISIONES.md (registrada el 2026-11-06):
    entrenamiento  semana objetivo <= 2024-10-21
    prueba         semanas objetivo 2025-01-06 a 2025-12-29 (congelada con su hash)
    hueco          8 semanas (en la práctica quedan 10 entre la última semana de entrenamiento y la
                   primera de prueba)

Todo análisis que informa una decisión usa solo el entrenamiento. La prueba solo entra en la
comparación de distribuciones entre particiones y en su huella SHA-256.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "datos"
PANEL = RAW / "panel_corredores.parquet"
EDA = RAIZ / "eda"
RES = EDA / "resultados"
FIG = EDA / "figuras"

SEMILLA = 42

# Partición de DECISIONES.md
FIN_TRAIN = pd.Timestamp("2024-10-21")
INICIO_TEST = pd.Timestamp("2025-01-06")
FIN_TEST = pd.Timestamp("2025-12-29")
HUECO = 8
UMBRAL_INTERRUPCION = 0.5           # interrupción: ratio_t1 < 0,5, es decir y_reg < ln(1,5)
OBJ = "y_reg"
CLAVE = ["mercado", "cod_mpio"]     # clave de cada serie (grupo_dom cambia de una semana a otra)

# Constantes que datos_ml.py importa. Corresponden a la validación anidada del proyecto de Machine
# Learning; este EDA no las usa para validar (la validación de origen móvil la define Lina en src/).
N_EXTERNOS, SEMANAS_EXTERNO, N_INTERNOS = 4, 52, 3

AZUL, NARANJA, GRIS, ROJO, VERDE = "#1c7ed6", "#e8590c", "#868e96", "#c92a2a", "#2f9e44"


def estilo() -> None:
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def cargar() -> pd.DataFrame:
    """Panel con `y_reg`, `fila` y variables espaciales (datos_ml.cargar_panel) y la partición."""
    import datos_ml
    p = datos_ml.cargar_panel()
    p["particion"] = np.select([p["semana_t1"] <= FIN_TRAIN,
                                (p["semana_t1"] >= INICIO_TEST) & (p["semana_t1"] <= FIN_TEST)],
                               ["entrenamiento", "prueba"], "hueco")
    return p


# Hash oficial de la prueba: el de preregistro/hash_prueba.json (rama lina/pipeline, 2026-11-07).
HASH_PRUEBA_PREREGISTRO = "988ab7ac22cbfc0e4bac4b0c600959a860e640029748014048abe9a852c78753"
METODO_HASH_PRUEBA = ("sha256 del CSV de las filas de prueba del panel crudo, orden semana_t1, mercado, "
                      "cod_mpio; fechas %Y-%m-%d; decimales %.10g")


def hash_prueba_oficial() -> tuple[str, int]:
    """Hash de la prueba con el método de src/congelar_prueba.py, sobre el panel crudo.

    Reproduce `hash_prueba()` de Lina: lee solo las filas de 2025, las ordena por semana_t1,
    mercado y cod_mpio, ordena las columnas y escribe el CSV con fechas %Y-%m-%d y decimales %.10g.
    No muestra ni resume los valores de la prueba.
    """
    filtros = [("semana_t1", ">=", INICIO_TEST), ("semana_t1", "<=", FIN_TEST)]
    t = pd.read_parquet(PANEL, filters=filtros)
    t = t.sort_values(["semana_t1", "mercado", "cod_mpio"], kind="mergesort")
    t = t[sorted(t.columns)]
    for c in t.columns:
        if pd.api.types.is_datetime64_any_dtype(t[c]):
            t[c] = t[c].dt.strftime("%Y-%m-%d")
    texto = t.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    return hashlib.sha256(texto.encode("utf-8")).hexdigest(), len(t)


def huella(df: pd.DataFrame) -> str:
    """Huella auxiliar del EDA: SHA-256 de las columnas clave y el objetivo, en orden de `fila`.

    No es el hash oficial de la prueba; ese es `hash_prueba_oficial()`.
    """
    clave = df.sort_values("fila")[["fila", "mercado", "cod_mpio", "semana_t1", OBJ]].reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(clave, index=False).to_numpy().tobytes()).hexdigest()


def guardar(nombre: str, obj) -> Path:
    """Guarda un resultado en eda/resultados/<nombre>.json (las cifras del texto salen de aquí)."""
    RES.mkdir(parents=True, exist_ok=True)
    ruta = RES / f"{nombre}.json"
    ruta.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_a_json), encoding="utf-8")
    return ruta


def _a_json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date())
    raise TypeError(type(x))


def figura(fig, nombre: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{nombre}.png", dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------------------------
# Series por corredor
# ---------------------------------------------------------------------------------------------

def matriz_tasa(p: pd.DataFrame, hasta: pd.Timestamp | None = None) -> tuple[np.ndarray, pd.MultiIndex, pd.DatetimeIndex]:
    """Matriz corredor × semana con la tasa (kg por día de encuesta) que el panel permite conocer.

    Una corredor-semana tiene dato si aparece como semana t de alguna fila (`tasa_t`) o como semana
    t+1 de alguna fila (`tasa_t1`). Con `hasta`, solo se usan semanas <= `hasta`: ninguna semana
    posterior entra a la matriz. NaN = semana sin dato en el panel.
    """
    a = p[["mercado", "cod_mpio", "semana", "tasa_t"]].rename(columns={"tasa_t": "tasa"})
    b = p[["mercado", "cod_mpio", "semana_t1", "tasa_t1"]].rename(columns={"semana_t1": "semana", "tasa_t1": "tasa"})
    v = pd.concat([a, b], ignore_index=True)
    if hasta is not None:
        v = v[v["semana"] <= hasta]
    v = v.drop_duplicates(["mercado", "cod_mpio", "semana"])
    semanas = pd.date_range(v["semana"].min(), v["semana"].max(), freq="W-MON")
    m = v.set_index(["mercado", "cod_mpio", "semana"])["tasa"].unstack("semana").reindex(columns=semanas)
    return m.to_numpy(), m.index, semanas


def acf_agrupada(Z: np.ndarray, rezagos: int) -> np.ndarray:
    """ACF agrupada de un panel con faltantes: Z centrada por serie, NaN = sin dato.

    rho(k) = sum z_t z_{t-k} / n_k dividido por sum z_t^2 / n_0, sobre todos los pares observados.
    """
    W = (~np.isnan(Z)).astype(float)
    Z0 = np.nan_to_num(Z)
    v0 = (Z0 ** 2).sum() / W.sum()
    out = [1.0]
    for k in range(1, rezagos + 1):
        out.append(((Z0[:, k:] * Z0[:, :-k]).sum() / (W[:, k:] * W[:, :-k]).sum()) / v0)
    return np.array(out)


def escenario_adf_kpss(p_adf: float, p_kpss: float, alfa: float = 0.05) -> str:
    """Los cuatro escenarios de la lectura conjunta ADF (H0: raíz unitaria) y KPSS (H0: estacionaria)."""
    ra, rk = p_adf < alfa, p_kpss < alfa
    if ra and not rk:
        return "estacionaria (coinciden)"
    if not ra and rk:
        return "no estacionaria (coinciden)"
    if ra and rk:
        return "conflicto: ambas rechazan"
    return "conflicto: ninguna rechaza"


def psi(esperado, observado, bins: int = 10) -> float:
    """Índice de estabilidad poblacional con cortes por cuantiles de la distribución esperada."""
    e, o = np.asarray(esperado, float), np.asarray(observado, float)
    e, o = e[~np.isnan(e)], o[~np.isnan(o)]
    cortes = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(cortes) < 3:
        return 0.0
    cortes[0], cortes[-1] = -np.inf, np.inf
    pe = np.clip(np.histogram(e, cortes)[0] / len(e), 1e-6, None)
    po = np.clip(np.histogram(o, cortes)[0] / len(o), 1e-6, None)
    return float(np.sum((po - pe) * np.log(po / pe)))


def resumen_atipicos(df: pd.DataFrame, columnas) -> pd.DataFrame:
    """Atípicos por la regla de Tukey (1,5 RIC) y por z robusta (|x - mediana| / 1,4826 MAD > 3,5)."""
    filas = []
    for c in columnas:
        x = df[c].dropna().to_numpy(float)
        q1, q3 = np.quantile(x, [0.25, 0.75])
        ric = q3 - q1
        med = np.median(x)
        mad = 1.4826 * np.median(np.abs(x - med))
        filas.append({"variable": c, "asimetria": stats.skew(x), "curtosis_exceso": stats.kurtosis(x),
                      "frac_tukey": np.mean((x < q1 - 1.5 * ric) | (x > q3 + 1.5 * ric)),
                      "frac_z_robusta": np.mean(np.abs(x - med) / mad > 3.5) if mad > 0 else np.nan})
    return pd.DataFrame(filas).set_index("variable")


def segmentacion_binaria(x: np.ndarray, min_tam: int = 26, max_cortes: int = 6) -> list[int]:
    """Quiebres en la media por segmentación binaria; un corte entra si supera la penalización BIC."""
    x = np.asarray(x, float)
    n = len(x)
    pen = 2 * np.log(n) * np.var(np.diff(x)) / 2
    cortes, segmentos = [], [(0, n)]
    while len(cortes) < max_cortes:
        mejor = None
        for a, b in segmentos:
            seg = x[a:b]
            if len(seg) < 2 * min_tam:
                continue
            c = np.cumsum(seg)
            m = len(seg)
            ks = np.arange(min_tam, m - min_tam)
            izq = c[ks - 1]
            g = izq ** 2 / ks + (c[-1] - izq) ** 2 / (m - ks) - c[-1] ** 2 / m
            j = int(np.argmax(g))
            if mejor is None or g[j] > mejor[0]:
                mejor = (g[j], a + ks[j], (a, b))
        if mejor is None or mejor[0] < pen:
            break
        cortes.append(int(mejor[1]))
        segmentos.remove(mejor[2])
        segmentos += [(mejor[2][0], mejor[1]), (mejor[1], mejor[2][1])]
    return sorted(cortes)
