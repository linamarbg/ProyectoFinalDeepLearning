"""Pruebas adicionales del Entregable 2 (secciones 7.3, 11.4, 12 y 13 del enunciado).

Complementa `comparacion.py` sin modificarlo. Entradas: series de pérdida semanal por modelo
(semanas × modelos) o vectores de pronóstico y valor real. Funciones puras, sin leer archivos.

Contenido:
    * model_confidence_set      Hansen, Lunde y Nason (2011), estadístico T_max, bootstrap de bloques.
    * mincer_zarnowitz          y = a + b·yhat, prueba F conjunta con errores HAC.
    * arch_lm                   efectos ARCH sobre residuos.
    * permutacion_bloques       prueba de que el score supera al azar, permutando bloques de semanas.
    * distancia_al_techo        γ = (s_techo − s_mejor)/(s_techo − s_base), con IC por bootstrap.
    * frontera_pareto           modelos no dominados en (score, costo).
    * eficiencia_eta            η_k = (s_k − s_base)/(c_k − c_base) con IC por bootstrap.
    * cobertura_intervalos      cobertura empírica y prueba de Kupiec.
    * razon_fuera_dentro        razón entre error fuera y dentro de muestra con IC por bootstrap.
    * entropia_permutacion      predictibilidad intrínseca (Bandt y Pompe), normalizada.

La prueba de fluctuación de Giacomini y Rossi no se implementa: sus valores críticos salen de
tablas del artículo y no se reproducen aquí de memoria. La estabilidad temporal se evalúa con
`razon_fuera_dentro` y con la diferencia entre semestres; el informe lo declara.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

ALFA = 0.05


# --- Model Confidence Set ----------------------------------------------------------------------

def _bloques(T: int, largo: int, rng: np.random.Generator) -> np.ndarray:
    n = int(np.ceil(T / largo))
    ini = rng.integers(0, T, n)
    return ((ini[:, None] + np.arange(largo)[None, :]) % T).ravel()[:T]


def model_confidence_set(perdidas: pd.DataFrame, alfa: float = 0.10, B: int = 2000,
                         largo_bloque: int = 4, semilla: int = 42) -> dict:
    """Conjunto de modelos superiores (estadístico T_max, eliminación secuencial).

    Parameters
    ----------
    perdidas : DataFrame semanas × modelos con la pérdida de cada semana (menor es mejor).
    alfa : nivel del conjunto (el preregistro declara 0,10).

    Returns
    -------
    dict con `conjunto` (lista de modelos que sobreviven), `pvalores` (p de cada paso de eliminación
    en el orden de salida) y `orden_eliminacion`.
    """
    L = perdidas.to_numpy(float)
    T, _ = L.shape
    rng = np.random.default_rng(semilla)
    idx = [_bloques(T, largo_bloque, rng) for _ in range(B)]
    vivos = list(range(L.shape[1]))
    eliminados, pvals = [], []
    p_prev = 0.0
    while len(vivos) > 1:
        S = L[:, vivos]
        k = S.shape[1]
        dbar = S.mean(axis=0)
        dij = dbar[:, None] - dbar[None, :]              # d_ij promedio
        di = dbar - dbar.mean()                          # d_i. = media sobre j de d_ij
        boot_di = np.empty((B, k))
        for b, ix in enumerate(idx):
            m = S[ix].mean(axis=0)
            boot_di[b] = m - m.mean()
        var_i = ((boot_di - di) ** 2).mean(axis=0)
        var_i[var_i == 0] = np.finfo(float).tiny
        t_i = di / np.sqrt(var_i)
        tmax = t_i.max()
        t_boot = ((boot_di - di) / np.sqrt(var_i)).max(axis=1)
        p = float((t_boot >= tmax).mean())
        p = max(p, p_prev)                               # p-valores monótonos del MCS
        p_prev = p
        if p >= alfa:
            break
        peor = int(np.argmax(t_i))
        eliminados.append(perdidas.columns[vivos[peor]])
        pvals.append(p)
        vivos.pop(peor)
    return {"conjunto": [perdidas.columns[i] for i in vivos], "orden_eliminacion": eliminados,
            "pvalores_eliminacion": pvals, "alfa": alfa, "B": B, "largo_bloque": largo_bloque}


# --- Calibración del pronóstico y residuos ----------------------------------------------------

def mincer_zarnowitz(y: np.ndarray, yhat: np.ndarray, rezagos: int = 4) -> dict:
    """Regresa y sobre yhat y contrasta H0: a = 0 y b = 1 (F conjunta, errores HAC de Newey-West)."""
    import statsmodels.api as sm
    X = sm.add_constant(np.asarray(yhat, float))
    m = sm.OLS(np.asarray(y, float), X).fit(cov_type="HAC", cov_kwds={"maxlags": rezagos})
    # H0 conjunta: (a, b) = (0, 1)
    R, q = np.eye(2), np.array([0.0, 1.0])
    w = m.wald_test((R, q), use_f=True, scalar=True)
    return {"a": float(m.params[0]), "b": float(m.params[1]), "F": float(w.statistic),
            "p": float(w.pvalue), "r2": float(m.rsquared)}


def arch_lm(residuos: np.ndarray, rezagos: int = 4) -> dict:
    """Prueba ARCH-LM de Engle sobre los residuos."""
    from statsmodels.stats.diagnostic import het_arch
    lm, p_lm, f, p_f = het_arch(np.asarray(residuos, float), nlags=rezagos)
    return {"LM": float(lm), "p_LM": float(p_lm), "F": float(f), "p_F": float(p_f), "rezagos": rezagos}


def permutacion_bloques(y: np.ndarray, yhat: np.ndarray, semanas: np.ndarray, B: int = 1000,
                        largo_bloque: int = 4, semilla: int = 42) -> dict:
    """H0: el pronóstico no se relaciona con el objetivo. Se permutan bloques de semanas de yhat
    respecto de y (conserva la dependencia dentro del bloque). p = (1 + #{MAE_b <= MAE_obs})/(B + 1)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    uni, inv = np.unique(semanas, return_inverse=True)
    T = len(uni)
    mae_obs = np.abs(y - yhat).mean()
    filas_por_sem = [np.flatnonzero(inv == t) for t in range(T)]
    rng = np.random.default_rng(semilla)
    nb = int(np.ceil(T / largo_bloque))
    menores = 0
    for _ in range(B):
        orden = np.arange(T)
        bloques = [orden[i * largo_bloque:(i + 1) * largo_bloque] for i in range(nb)]
        rng.shuffle(bloques)
        nuevo = np.concatenate(bloques)
        yh = np.empty_like(yhat)
        for t in range(T):
            origen = filas_por_sem[nuevo[t]]
            destino = filas_por_sem[t]
            n = min(len(origen), len(destino))
            yh[destino[:n]] = yhat[origen[:n]]
            if len(destino) > n:
                yh[destino[n:]] = yhat[origen[rng.integers(0, len(origen), len(destino) - n)]]
        if np.abs(y - yh).mean() <= mae_obs:
            menores += 1
    return {"mae_obs": float(mae_obs), "p": float((1 + menores) / (B + 1)), "B": B}


# --- Techo, costo y eficiencia -----------------------------------------------------------------

def distancia_al_techo(s_techo: float, s_mejor: float, s_base: float) -> float:
    """γ = (s_techo − s_mejor) / (s_techo − s_base) con scores donde menor es mejor (MAE)."""
    den = s_techo - s_base
    return float((s_techo - s_mejor) / den) if den != 0 else float("nan")


def frontera_pareto(df: pd.DataFrame, score: str, costo: str) -> pd.Series:
    """Marca los modelos no dominados (menor score y menor costo). Índice igual al de `df`."""
    s, c = df[score].to_numpy(float), df[costo].to_numpy(float)
    nd = np.ones(len(df), bool)
    for i in range(len(df)):
        dom = (s <= s[i]) & (c <= c[i]) & ((s < s[i]) | (c < c[i]))
        nd[i] = not dom.any()
    return pd.Series(nd, index=df.index, name="no_dominado")


def eficiencia_eta(s_k: np.ndarray, c_k: float, s_base: np.ndarray, c_base: float, B: int = 4000,
                   semilla: int = 42) -> dict:
    """η = mejora del score respecto al baseline (s_base − s_k, positiva si mejora) por unidad de
    costo adicional. El IC remuestrea las corridas de ambos. Con c_k ≈ c_base devuelve NaN."""
    s_k, s_base = np.asarray(s_k, float), np.asarray(s_base, float)
    dc = c_k - c_base
    if abs(dc) < 1e-12:
        return {"eta": float("nan"), "ic": (float("nan"), float("nan"))}
    rng = np.random.default_rng(semilla)
    eta = (s_base.mean() - s_k.mean()) / dc
    bs = np.array([(rng.choice(s_base, len(s_base)).mean() - rng.choice(s_k, len(s_k)).mean()) / dc
                   for _ in range(B)])
    return {"eta": float(eta), "ic": (float(np.quantile(bs, ALFA / 2)), float(np.quantile(bs, 1 - ALFA / 2)))}


# --- Intervalos, estabilidad y predictibilidad -------------------------------------------------

def cobertura_intervalos(y: np.ndarray, inferior: np.ndarray, superior: np.ndarray,
                         nominal: float = 0.90) -> dict:
    """Cobertura empírica y prueba de Kupiec (razón de verosimilitud, χ²₁) frente a la nominal."""
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, inferior, superior))
    dentro = (y >= lo) & (y <= hi)
    n, x = len(y), int(dentro.sum())
    p_hat = x / n
    def ll(p):
        p = min(max(p, 1e-12), 1 - 1e-12)
        return x * math.log(p) + (n - x) * math.log(1 - p)
    lr = -2 * (ll(nominal) - ll(p_hat))
    return {"cobertura": float(p_hat), "nominal": nominal, "n": n, "LR_kupiec": float(lr),
            "p_kupiec": float(1 - stats.chi2.cdf(lr, 1)), "longitud_media": float(np.mean(hi - lo))}


def razon_fuera_dentro(err_fuera: np.ndarray, err_dentro: np.ndarray, B: int = 4000,
                       semilla: int = 42) -> dict:
    """Razón de error medio fuera/dentro de muestra, con IC percentil por bootstrap independiente."""
    a, b = np.asarray(err_fuera, float), np.asarray(err_dentro, float)
    rng = np.random.default_rng(semilla)
    r = np.array([rng.choice(a, len(a)).mean() / rng.choice(b, len(b)).mean() for _ in range(B)])
    return {"razon": float(a.mean() / b.mean()), "ic": (float(np.quantile(r, ALFA / 2)),
                                                       float(np.quantile(r, 1 - ALFA / 2)))}


def entropia_permutacion(x: np.ndarray, orden: int = 3, retardo: int = 1) -> float:
    """Entropía de permutación normalizada en [0, 1] (1 = serie aleatoria, impredecible)."""
    x = np.asarray(x, float)
    n = len(x) - (orden - 1) * retardo
    if n <= 0:
        return float("nan")
    patrones = np.array([np.argsort(x[i:i + orden * retardo:retardo], kind="stable") for i in range(n)])
    claves, cuentas = np.unique(patrones, axis=0, return_counts=True)
    p = cuentas / cuentas.sum()
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(orden)))


def friedman_iman_davenport(tabla: pd.DataFrame) -> dict:
    """Friedman con la corrección de Iman y Davenport (distribución F) sobre bloques × modelos.

    F_F = (n − 1)·χ²_F / (n(k − 1) − χ²_F), con gl (k − 1) y (k − 1)(n − 1).
    """
    X = tabla.to_numpy(float)
    n, k = X.shape
    chi2, p_chi2 = stats.friedmanchisquare(*X.T)
    den = n * (k - 1) - chi2
    ff = (n - 1) * chi2 / den if den > 0 else float("inf")
    gl1, gl2 = k - 1, (k - 1) * (n - 1)
    return {"chi2": float(chi2), "p_chi2": float(p_chi2), "F": float(ff), "gl": (gl1, gl2),
            "p_F": float(stats.f.sf(ff, gl1, gl2)) if np.isfinite(ff) else 0.0, "n_bloques": n, "k": k}
