"""Comparación estadística de los modelos base y definición del baseline (secciones 5.1 a 5.4 y 7).

Entrada: las predicciones de cada corrida en el formato de DECISIONES.md,
    resultados/predicciones/<modelo>_s<semilla>.parquet   con columnas fila, semana_t1, y_real, y_pred
y, opcionalmente, una tabla con el costo de cada corrida (segundos de entrenamiento e inferencia y
número de parámetros).

Unidades de análisis (DECISIONES.md: unidad de independencia el corredor, la semana como bloque):
    * entre corridas: cada semilla es una observación pareada (mismo conjunto de prueba para todos
      los modelos). Sirve para media ± DE, t pareada, Wilcoxon, Friedman, potencia y TOST.
    * dentro de la prueba: la pérdida media de cada semana es una observación de la serie de
      diferenciales de Diebold–Mariano. Agregar por semana absorbe la dependencia entre corredores
      de una misma semana. Los intervalos por bootstrap remuestrean bloques de semanas.

Todas las funciones son puras (no leen archivos) salvo `leer_predicciones`.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALFA = 0.05
UMBRAL_INTERRUPCION = np.log(1.5)   # interrupción: y_reg < ln 1,5
PATRON = re.compile(r"^(?P<modelo>.+)_s(?P<semilla>\d+)$")


# ---------------------------------------------------------------------------------------------
# Lectura y validación
# ---------------------------------------------------------------------------------------------

def leer_predicciones(carpeta: Path) -> pd.DataFrame:
    """Lee todos los `<modelo>_s<semilla>.parquet` de una carpeta en formato largo.

    Verifica que todas las corridas predigan exactamente las mismas filas con el mismo `y_real`.
    Sin esa condición las comparaciones pareadas no son válidas.
    """
    partes = []
    for ruta in sorted(Path(carpeta).glob("*.parquet")):
        m = PATRON.match(ruta.stem)
        if not m:
            raise ValueError(f"nombre fuera del formato <modelo>_s<semilla>.parquet: {ruta.name}")
        d = pd.read_parquet(ruta, columns=["fila", "semana_t1", "y_real", "y_pred"])
        partes.append(d.assign(modelo=m["modelo"], semilla=int(m["semilla"])))
    if not partes:
        raise FileNotFoundError(f"no hay predicciones en {carpeta}")
    df = pd.concat(partes, ignore_index=True)
    validar(df)
    return df


def validar(df: pd.DataFrame) -> None:
    """Mismas filas, mismo y_real y ninguna predicción faltante en todas las corridas."""
    if df[["y_real", "y_pred"]].isna().any().any():
        raise ValueError("hay valores faltantes en y_real o y_pred")
    if df.duplicated(["modelo", "semilla", "fila"]).any():
        raise ValueError("filas repetidas dentro de una corrida")
    ref = None
    for (m, s), g in df.groupby(["modelo", "semilla"]):
        g = g.sort_values("fila")
        clave = (g["fila"].to_numpy(), g["y_real"].to_numpy(), g["semana_t1"].to_numpy())
        if ref is None:
            ref = clave
            continue
        if len(clave[0]) != len(ref[0]) or not (clave[0] == ref[0]).all():
            raise ValueError(f"{m} semilla {s}: no predice las mismas filas que la primera corrida")
        if not np.allclose(clave[1], ref[1]) or not (clave[2] == ref[2]).all():
            raise ValueError(f"{m} semilla {s}: y_real o semana_t1 distinto para las mismas filas")


# ---------------------------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------------------------

def escala_mase(y_ajuste: np.ndarray, persistencia_ajuste: np.ndarray) -> float:
    """Escala del MASE: MAE del pronóstico de persistencia en el entrenamiento (dentro de muestra).

    Para este problema la persistencia de `y_reg` es log1p(ratio_t). La escala se calcula una sola
    vez con las filas de entrenamiento y se usa para todos los modelos.
    """
    return float(np.mean(np.abs(np.asarray(y_ajuste) - np.asarray(persistencia_ajuste))))


def metricas(y: np.ndarray, yhat: np.ndarray, escala: float | None = None) -> dict:
    """MAE (primaria), RMSE, MASE y AUC de la interrupción (puntuación −ŷ: menor ŷ, más riesgo)."""
    from sklearn.metrics import roc_auc_score
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    out = {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "sesgo": float(np.mean(e))}
    out["mase"] = out["mae"] / escala if escala else np.nan
    inter = (y < UMBRAL_INTERRUPCION).astype(int)
    out["auc_interrupcion"] = float(roc_auc_score(inter, -yhat)) if 0 < inter.sum() < len(inter) else np.nan
    return out


def metricas_por_corrida(df: pd.DataFrame, escala: float | None = None) -> pd.DataFrame:
    filas = []
    for (m, s), g in df.groupby(["modelo", "semilla"]):
        filas.append({"modelo": m, "semilla": s, **metricas(g["y_real"], g["y_pred"], escala)})
    return pd.DataFrame(filas)


def perdida_semanal(df: pd.DataFrame, perdida: str = "abs") -> pd.DataFrame:
    """Pérdida media por semana objetivo de cada corrida: tabla (semana × (modelo, semilla)).

    `abs` es coherente con el MAE (métrica primaria); `cuad` con el RMSE.
    """
    e = df["y_real"] - df["y_pred"]
    v = e.abs() if perdida == "abs" else e ** 2
    return (df.assign(l=v).groupby(["semana_t1", "modelo", "semilla"])["l"].mean()
            .unstack(["modelo", "semilla"]).sort_index())


# ---------------------------------------------------------------------------------------------
# Intervalos de confianza
# ---------------------------------------------------------------------------------------------

def ic_t(x: np.ndarray, alfa: float = ALFA) -> tuple[float, float]:
    """IC de la media con t de Student (entre semillas)."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    q = stats.t.ppf(1 - alfa / 2, len(x) - 1)
    return (float(m - q * se), float(m + q * se))


def bootstrap_bloques(x: np.ndarray, estadistico=np.mean, largo_bloque: int = 4, B: int = 4000,
                      alfa: float = ALFA, semilla: int = 42) -> tuple[float, float]:
    """IC percentil por bootstrap de bloques circulares (Politis y Romano) sobre una serie semanal.

    `x` puede ser 1D (una serie) o 2D (semanas × columnas): en el segundo caso los bloques
    remuestrean semanas completas y `estadistico` recibe la matriz remuestreada (axis 0 = semanas).
    """
    x = np.asarray(x, float)
    T = x.shape[0]
    rng = np.random.default_rng(semilla)
    n_bloques = int(np.ceil(T / largo_bloque))
    est = np.empty(B)
    base = np.arange(largo_bloque)
    for b in range(B):
        inicios = rng.integers(0, T, n_bloques)
        idx = ((inicios[:, None] + base[None, :]) % T).ravel()[:T]
        est[b] = estadistico(x[idx])
    return (float(np.quantile(est, alfa / 2)), float(np.quantile(est, 1 - alfa / 2)))


def bootstrap_pareado(d: np.ndarray, B: int = 10000, alfa: float = ALFA, semilla: int = 42) -> tuple[float, float]:
    """IC percentil por bootstrap de la media de diferencias pareadas (entre semillas)."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(semilla)
    est = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
    return (float(np.quantile(est, alfa / 2)), float(np.quantile(est, 1 - alfa / 2)))


# ---------------------------------------------------------------------------------------------
# Diebold–Mariano con la corrección de Harvey, Leybourne y Newbold (1997)
# ---------------------------------------------------------------------------------------------

def diebold_mariano_hln(l1: np.ndarray, l2: np.ndarray, h: int = 1, rezagos_extra: int = 0,
                        alternativa: str = "dos-colas") -> dict:
    """Prueba de igual precisión predictiva sobre las series de pérdidas l1 y l2 (mismas semanas).

    d_t = l1_t − l2_t. La varianza de largo plazo usa las autocovarianzas hasta el rezago h − 1
    (Diebold y Mariano, 1995) más `rezagos_extra` (pesos de Bartlett para los adicionales), por si los
    diferenciales semanales tienen autocorrelación. El estadístico se multiplica por el factor de
    Harvey, Leybourne y Newbold y se compara con una t de Student con T − 1 grados de libertad.

    alternativa: "dos-colas", "menor" (H1: l1 < l2, el modelo 1 es mejor) o "mayor".
    """
    d = np.asarray(l1, float) - np.asarray(l2, float)
    T = len(d)
    dbar = d.mean()
    dc = d - dbar
    gamma = [np.dot(dc[k:], dc[:T - k]) / T for k in range(h + rezagos_extra)]
    var = gamma[0] + 2 * sum(gamma[k] for k in range(1, h))
    for j, k in enumerate(range(h, h + rezagos_extra), start=1):
        var += 2 * (1 - j / (rezagos_extra + 1)) * gamma[k]
    if var <= 0:
        return {"dm": np.nan, "dm_hln": np.nan, "p": np.nan, "dif_media": float(dbar), "T": T}
    dm = dbar / np.sqrt(var / T)
    factor = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    est = factor * dm
    if alternativa == "dos-colas":
        p = 2 * stats.t.sf(abs(est), T - 1)
    elif alternativa == "menor":
        p = stats.t.cdf(est, T - 1)
    else:
        p = stats.t.sf(est, T - 1)
    return {"dm": float(dm), "dm_hln": float(est), "p": float(p), "dif_media": float(dbar), "T": T,
            "gl": T - 1, "h": h, "rezagos_extra": rezagos_extra}


# ---------------------------------------------------------------------------------------------
# Diagnóstico de residuos
# ---------------------------------------------------------------------------------------------

def residuos_semanales(df: pd.DataFrame, modelo: str) -> pd.Series:
    """Residuo medio por semana (promedio sobre semillas y corredores) de un modelo."""
    g = df[df["modelo"] == modelo]
    return (g["y_real"] - g["y_pred"]).groupby(g["semana_t1"]).mean().sort_index()


def ljung_box(residuos: np.ndarray, rezagos=(1, 4, 8, 13), gl_modelo: int = 0) -> pd.DataFrame:
    """Ljung–Box en varios rezagos. `gl_modelo` resta grados de libertad (0 para redes, que no
    estiman coeficientes ARMA sobre los residuos; se declara en el informe)."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    r = acorr_ljungbox(np.asarray(residuos, float), lags=list(rezagos), model_df=gl_modelo)
    return r.rename(columns={"lb_stat": "Q", "lb_pvalue": "p"})


def ljung_box_corredores(df: pd.DataFrame, modelo: str, rezago: int = 4, min_semanas: int = 26,
                         alfa: float = ALFA) -> dict:
    """Fracción de corredores cuyos residuos (promediados sobre semillas) rechazan Ljung–Box.

    Solo usa corredores con al menos `min_semanas` semanas consecutivas en la prueba. Se reporta sin
    ajustar y con Holm.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox
    if "corredor" not in df:
        raise ValueError("se necesita una columna 'corredor' (mercado + cod_mpio) para esta prueba")
    g = df[df["modelo"] == modelo].assign(e=lambda x: x["y_real"] - x["y_pred"])
    g = g.groupby(["corredor", "semana_t1"])["e"].mean().reset_index()
    ps = []
    for _, s in g.groupby("corredor"):
        s = s.sort_values("semana_t1")
        if len(s) >= min_semanas and (s["semana_t1"].diff().dt.days.dropna() == 7).all() and s["e"].std() > 0:
            ps.append(float(acorr_ljungbox(s["e"].to_numpy(), lags=[rezago])["lb_pvalue"].iloc[0]))
    ps = np.array(ps)
    if not len(ps):
        return {"corredores": 0}
    return {"corredores": int(len(ps)), "frac_rechaza": float(np.mean(ps < alfa)),
            "frac_rechaza_holm": float(np.mean(holm(ps)["rechaza"]))}


def bds_residuos(residuos: np.ndarray, max_dim: int = 3) -> pd.DataFrame:
    """Prueba BDS (H0: residuos i.i.d.) en las dimensiones 2..max_dim, con ε = 0,7·DE (por defecto)."""
    from statsmodels.tsa.stattools import bds
    est, p = bds(np.asarray(residuos, float), max_dim=max_dim)
    return pd.DataFrame({"dimension": range(2, max_dim + 1), "estadistico": np.atleast_1d(est), "p": np.atleast_1d(p)})


# ---------------------------------------------------------------------------------------------
# Correcciones por comparaciones múltiples
# ---------------------------------------------------------------------------------------------

def holm(p: np.ndarray, alfa: float = ALFA) -> pd.DataFrame:
    """Holm–Bonferroni: p ajustados (monótonos) y decisión."""
    p = np.asarray(p, float)
    m = len(p)
    orden = np.argsort(p)
    aj = np.empty(m)
    acum = 0.0
    for rango, i in enumerate(orden):
        acum = max(acum, min(1.0, (m - rango) * p[i]))
        aj[i] = acum
    return pd.DataFrame({"p": p, "p_holm": aj, "rechaza": aj < alfa})


# ---------------------------------------------------------------------------------------------
# Tamaños de efecto
# ---------------------------------------------------------------------------------------------

def cohen_dz(d: np.ndarray) -> float:
    """d de Cohen para diferencias pareadas: media / DE de las diferencias."""
    d = np.asarray(d, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else np.nan


def cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
    """δ de Cliff: P(X > Y) − P(X < Y), sin suponer emparejamiento."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mayor = (x[:, None] > y[None, :]).sum()
    menor = (x[:, None] < y[None, :]).sum()
    return float((mayor - menor) / (len(x) * len(y)))


def rango_biserial_pareado(d: np.ndarray) -> float:
    """Correlación rango-biserial de Wilcoxon (Kerby, 2014): (R+ − R−) / (R+ + R−), sin ceros."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def prob_superioridad(d: np.ndarray) -> float:
    """Fracción de pares (semillas o semanas) en que el primer modelo tiene menor pérdida (d < 0)."""
    d = np.asarray(d, float)
    return float(np.mean(d < 0) + 0.5 * np.mean(d == 0))


# ---------------------------------------------------------------------------------------------
# Pruebas pareadas, equivalencia y potencia
# ---------------------------------------------------------------------------------------------

def comparar_pareado(a: np.ndarray, b: np.ndarray, delta: float | None = None, alfa: float = ALFA) -> dict:
    """Comparación entre semillas de la métrica de dos modelos (a − b; negativo = a mejor en MAE).

    Devuelve Shapiro–Wilk de las diferencias, t pareada, Wilcoxon exacto, IC t y bootstrap,
    tamaños de efecto y, si se da δ, TOST y la diferencia mínima detectable.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    out = {"n": n, "dif_media": float(d.mean()), "de_dif": float(d.std(ddof=1)) if n > 1 else np.nan,
           "ic_t": ic_t(d, alfa), "ic_bootstrap": bootstrap_pareado(d, alfa=alfa),
           "cohen_dz": cohen_dz(d), "rango_biserial": rango_biserial_pareado(d),
           "prob_superioridad_a": prob_superioridad(d), "cliff_delta": cliff_delta(a, b)}
    out["shapiro_p"] = float(stats.shapiro(d).pvalue) if n >= 3 and np.ptp(d) > 0 else np.nan
    out["t_p"] = float(stats.ttest_rel(a, b).pvalue) if n > 1 and np.ptp(d) > 0 else np.nan
    if np.any(d != 0):
        w = stats.wilcoxon(d, method="exact" if n <= 25 else "auto")
        out["wilcoxon_p"] = float(w.pvalue)
    else:
        out["wilcoxon_p"] = 1.0
    out["wilcoxon_p_minimo_posible"] = 2 / 2 ** n if n <= 25 else np.nan
    if delta is not None:
        out |= tost_pareado(d, delta, alfa)
        out |= {f"rope_{k}": v for k, v in rope_bayesiano(d, delta).items()}
        out["mde"] = diferencia_minima_detectable(out["de_dif"], n, alfa)
        out["potencia_para_delta"] = potencia_t_pareada(out["de_dif"], n, delta, alfa) if out["de_dif"] > 0 else np.nan
    return out


def tost_pareado(d: np.ndarray, delta: float, alfa: float = ALFA) -> dict:
    """Dos pruebas t unilaterales (Schuirmann) para equivalencia en (−δ, δ)."""
    d = np.asarray(d, float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        eq = abs(d.mean()) < delta
        return {"tost_p": 0.0 if eq else 1.0, "equivalente": bool(eq), "delta": delta}
    p1 = stats.t.sf((d.mean() + delta) / se, n - 1)
    p2 = stats.t.cdf((d.mean() - delta) / se, n - 1)
    p = float(max(p1, p2))
    return {"tost_p": p, "equivalente": p < alfa, "delta": delta}


def rope_bayesiano(d: np.ndarray, delta: float, rho: float = 0.0) -> dict:
    """Prueba t bayesiana correlacionada (Benavoli et al., 2017) con región de equivalencia práctica.

    La posterior de la media de d es una t con n − 1 gl, centro d̄ y escala
    sqrt((1/n + rho/(1 − rho)) · s²). `rho` es la correlación entre corridas por compartir datos
    (0 cuando las semillas se comparan sobre el mismo conjunto de prueba con modelos entrenados de forma
    independiente; n_prueba/n_ajuste con validación de origen móvil, como en Nadeau y Bengio).
    Devuelve P(d < −δ), P(|d| ≤ δ) y P(d > δ).
    """
    d = np.asarray(d, float)
    n = len(d)
    escala = np.sqrt((1 / n + rho / (1 - rho)) * d.var(ddof=1))
    if escala == 0:
        m = d.mean()
        return {"p_izq": float(m < -delta), "p_rope": float(abs(m) <= delta), "p_der": float(m > delta)}
    post = stats.t(n - 1, loc=d.mean(), scale=escala)
    izq, der = post.cdf(-delta), post.sf(delta)
    return {"p_izq": float(izq), "p_rope": float(1 - izq - der), "p_der": float(der)}


def t_nadeau_bengio(d: np.ndarray, n_ajuste: int, n_eval: int) -> dict:
    """t corregida de Nadeau y Bengio (2003) para diferencias medidas en varios orígenes o
    particiones que comparten datos de ajuste: var · (1/k + n_eval/n_ajuste)."""
    d = np.asarray(d, float)
    k = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + n_eval / n_ajuste) * var)
    return {"t": float(t), "p": float(2 * stats.t.sf(abs(t), k - 1)), "gl": k - 1}


def diferencia_minima_detectable(sigma_d: float, n: int, alfa: float = ALFA, potencia: float = 0.8) -> float:
    """Menor |media de diferencias| que una t pareada bilateral detecta con la potencia dada."""
    from statsmodels.stats.power import TTestPower
    if not np.isfinite(sigma_d) or sigma_d == 0 or n < 2:
        return np.nan
    efecto = TTestPower().solve_power(nobs=n, alpha=alfa, power=potencia, alternative="two-sided")
    return float(efecto * sigma_d)


def corridas_necesarias(sigma_d: float, delta: float, alfa: float = ALFA, potencia: float = 0.8) -> int:
    """Número de semillas para que la t pareada detecte δ con la potencia dada."""
    from statsmodels.stats.power import TTestPower
    n = TTestPower().solve_power(effect_size=delta / sigma_d, alpha=alfa, power=potencia, alternative="two-sided")
    return int(np.ceil(n))


def potencia_t_pareada(sigma_d: float, n: int, delta: float, alfa: float = ALFA) -> float:
    """Potencia de la t pareada bilateral para detectar una diferencia δ con n pares.

    Usa la t no central: P(T > t_c) + P(T < -t_c), con T ~ t'(n - 1, δ/σ_d · √n). Con efectos grandes
    (δ/σ_d ≳ 4 con n = 8), scipy y statsmodels 0.15 devuelven NaN porque la cola de la t no central
    no converge. En ese régimen la potencia es prácticamente 1, y se usa la aproximación normal
    Φ(nc − t_c) + Φ(−nc − t_c), que ahí es exacta a la precisión de máquina.
    """
    gl = n - 1
    nc = delta / sigma_d * np.sqrt(n)
    t_c = stats.t.ppf(1 - alfa / 2, gl)
    potencia = stats.nct.sf(t_c, gl, nc) + stats.nct.cdf(-t_c, gl, nc)
    if not np.isfinite(potencia):
        potencia = stats.norm.cdf(nc - t_c) + stats.norm.cdf(-nc - t_c)
    return float(min(max(potencia, 0.0), 1.0))


# ---------------------------------------------------------------------------------------------
# Tres o más modelos: Friedman y post-hoc
# ---------------------------------------------------------------------------------------------

def friedman_nemenyi(tabla: pd.DataFrame, alfa: float = ALFA) -> dict:
    """Friedman sobre una tabla bloques × modelos (menor = mejor) y post-hoc de Nemenyi.

    Los bloques son las semillas (o las semanas, como análisis complementario). La diferencia
    crítica de Nemenyi es q_α · sqrt(k(k+1) / (6N)), con q_α del rango studentizado con infinitos
    grados de libertad dividido por sqrt(2) (Demšar, 2006).
    """
    X = tabla.to_numpy(float)
    N, k = X.shape
    fr = stats.friedmanchisquare(*[X[:, j] for j in range(k)])
    rangos = np.apply_along_axis(stats.rankdata, 1, X).mean(axis=0)
    q = stats.studentized_range.ppf(1 - alfa, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    # Kendall W como tamaño de efecto de Friedman
    W = fr.statistic / (N * (k - 1))
    pares = []
    for i, j in itertools.combinations(range(k), 2):
        z = abs(rangos[i] - rangos[j]) / np.sqrt(k * (k + 1) / (6 * N))
        p = float(stats.studentized_range.sf(z * np.sqrt(2), k, np.inf))
        pares.append({"a": tabla.columns[i], "b": tabla.columns[j], "dif_rangos": float(rangos[i] - rangos[j]),
                      "p_nemenyi": p, "significativo": bool(abs(rangos[i] - rangos[j]) > cd)})
    return {"chi2": float(fr.statistic), "p": float(fr.pvalue), "N": N, "k": k, "kendall_W": float(W),
            "rangos_medios": dict(zip(tabla.columns, rangos.tolist())), "diferencia_critica": float(cd),
            "pares": pares}


def anova_medidas_repetidas(tabla: pd.DataFrame) -> dict:
    """ANOVA de una vía de medidas repetidas (bloques × modelos), con la prueba de esfericidad no
    implementada: se reporta solo si Shapiro no rechaza en las diferencias pareadas."""
    from statsmodels.stats.anova import AnovaRM
    largo = tabla.reset_index(names="bloque").melt(id_vars="bloque", var_name="modelo", value_name="y")
    r = AnovaRM(largo, "y", "bloque", within=["modelo"]).fit().anova_table
    return {"F": float(r["F Value"].iloc[0]), "gl_num": float(r["Num DF"].iloc[0]),
            "gl_den": float(r["Den DF"].iloc[0]), "p": float(r["Pr > F"].iloc[0])}


# ---------------------------------------------------------------------------------------------
# Tablas del informe
# ---------------------------------------------------------------------------------------------

def tabla_comparativa(met: pd.DataFrame, costo: pd.DataFrame | None = None, alfa: float = ALFA) -> pd.DataFrame:
    """Tabla 5.1: por modelo, media ± DE e IC t de cada métrica entre semillas, más el costo.

    `costo` (opcional): columnas modelo, semilla, seg_entrenamiento, seg_inferencia, parametros.
    """
    filas = []
    for m, g in met.groupby("modelo"):
        f = {"modelo": m, "corridas": len(g)}
        for c in ["mae", "rmse", "mase", "auc_interrupcion", "sesgo"]:
            x = g[c].to_numpy(float)
            f[f"{c}_media"] = float(np.mean(x))
            f[f"{c}_de"] = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
            f[f"{c}_ic_inf"], f[f"{c}_ic_sup"] = ic_t(x, alfa)
        if costo is not None:
            c_ = costo[costo["modelo"] == m]
            for c in ["seg_entrenamiento", "seg_inferencia", "parametros"]:
                if c in c_:
                    f[c] = float(c_[c].mean())
        filas.append(f)
    return pd.DataFrame(filas).sort_values("mae_media").reset_index(drop=True)


def reduccion_relativa(ref: float, modelo: float) -> float:
    """ΔMAE o ΔRMSE (%) = (ref − modelo) / ref · 100: positivo = el modelo reduce el error."""
    return float((ref - modelo) / ref * 100)


@dataclass
class Baseline:
    modelo: str
    mae_media: float
    mae_de: float
    mae_ic: tuple
    mde_entre_semillas: float
    delta: float | None
    reducciones: pd.DataFrame


def definir_baseline(tabla: pd.DataFrame, met: pd.DataFrame, delta: float | None = None,
                     alfa: float = ALFA, potencia: float = 0.8) -> Baseline:
    """Sección 5.3: mejor modelo por MAE, reducciones relativas frente al mejor y al peor, y la
    mejora mínima detectable que un modelo avanzado necesitaría frente al baseline con el mismo
    número de semillas (usa la mayor DE de diferencias pareadas observada entre modelos)."""
    mejor, peor = tabla.iloc[0], tabla.iloc[-1]
    red = pd.DataFrame([{"modelo": r["modelo"],
                         "delta_mae_vs_peor_%": reduccion_relativa(peor["mae_media"], r["mae_media"]),
                         "delta_mae_vs_mejor_%": reduccion_relativa(mejor["mae_media"], r["mae_media"]),
                         "delta_rmse_vs_peor_%": reduccion_relativa(peor["rmse_media"], r["rmse_media"]),
                         "delta_rmse_vs_mejor_%": reduccion_relativa(mejor["rmse_media"], r["rmse_media"])}
                        for _, r in tabla.iterrows()])
    piv = met.pivot(index="semilla", columns="modelo", values="mae").dropna()
    sig = [np.std(piv[a] - piv[b], ddof=1) for a, b in itertools.combinations(piv.columns, 2)] if piv.shape[0] > 1 else []
    sigma = max(sig) if sig else np.nan
    mde = diferencia_minima_detectable(sigma, piv.shape[0], alfa, potencia)
    return Baseline(mejor["modelo"], float(mejor["mae_media"]), float(mejor["mae_de"]),
                    (float(mejor["mae_ic_inf"]), float(mejor["mae_ic_sup"])), mde, delta, red)


def comparaciones_pareadas(met: pd.DataFrame, semanal: pd.DataFrame, modelos: list[str],
                           delta: float | None = None, alfa: float = ALFA, largo_bloque: int = 4) -> pd.DataFrame:
    """Todas las comparaciones pareadas entre `modelos`:

    * entre semillas: t pareada, Wilcoxon, TOST, tamaños de efecto (MAE por corrida);
    * dentro de la prueba: Diebold–Mariano HLN sobre la pérdida absoluta semanal promediada sobre
      semillas, con IC de la diferencia por bootstrap de bloques de semanas.
    Holm se aplica por separado a cada familia de p (t, Wilcoxon y DM), con m = número de pares.
    """
    piv = met.pivot(index="semilla", columns="modelo", values="mae")
    sem = semanal.T.groupby(level="modelo").mean().T          # semanas × modelo (media sobre semillas)
    filas = []
    for a, b in itertools.combinations(modelos, 2):
        f = {"a": a, "b": b}
        comunes = piv[[a, b]].dropna()
        if len(comunes) > 1:
            f |= {f"semillas_{k}": v for k, v in comparar_pareado(comunes[a], comunes[b], delta, alfa).items()}
        dm = diebold_mariano_hln(sem[a].to_numpy(), sem[b].to_numpy())
        f |= {f"dm_{k}": v for k, v in dm.items()}
        d_sem = (sem[a] - sem[b]).to_numpy()
        f["dm_ic_bootstrap_bloques"] = bootstrap_bloques(d_sem, largo_bloque=largo_bloque)
        f["dm_prob_superioridad_a"] = prob_superioridad(d_sem)
        f["dm_cohen_dz_semanas"] = cohen_dz(d_sem)
        filas.append(f)
    out = pd.DataFrame(filas)
    for col in ["semillas_t_p", "semillas_wilcoxon_p", "dm_p"]:
        if col in out and out[col].notna().all():
            out[col + "_holm"] = holm(out[col].to_numpy(), alfa)["p_holm"].to_numpy()
    return out


def descomponer_varianza(met: pd.DataFrame, columna: str = "mae") -> dict:
    """Varianza entre modelos frente a varianza entre semillas (componentes de un ANOVA de una vía)."""
    g = met.groupby("modelo")[columna]
    dentro = float(g.var(ddof=1).mean())
    entre = float(g.mean().var(ddof=1))
    return {"var_entre_modelos": entre, "var_entre_semillas": dentro,
            "frac_entre_modelos": entre / (entre + dentro) if entre + dentro > 0 else np.nan}
