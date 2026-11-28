"""Explicación local por oclusión: cuánto cambia el pronóstico al quitar cada grupo de entradas.

Funciona igual para los 15 modelos porque solo usa el ONNX. Para una fila:

* una covariable se "quita" poniéndola en 0, que en la escala del transformador es la media del
  entrenamiento (y su indicador de ausencia, si lo tiene, también en 0);
* la historia se quita por tramos: las últimas 4 semanas, las semanas 5 a 13 y las 14 a 52 de la
  ventana pasan a "sin dato" (nivel 0 y observado 0), como una semana sin envíos registrados.

El aporte de un grupo es pronóstico original − pronóstico sin el grupo. No es una descomposición
aditiva exacta: los grupos interactúan, y por eso la suma de aportes no tiene por qué dar el pronóstico.
"""
from __future__ import annotations

import numpy as np

from dashboard import inference

COVARIABLES_LOG = ["n_envios8", "n_alimentos8", "ratio_t", "ratio_t_1", "dist_km"]
COVARIABLES = [
    "log_base8", "cv8", "pend8_rel", "activas8", "activas26", "frac_caida_mercado_t",
    "frac_caida_nacional_t", "festivos_t1", "sem_sin", "sem_cos", "sh_verduras", "sh_frutas",
    "sh_tuberculos", "sh_granos", "sh_lacteos", "sh_carnes", "sh_pescados", "frac_caida_mpio_t",
    "frac_caida_vec_t", "tasa_int_vec26", "tasa_int_mpio26", "mismo_depto", "local", "pdet_origen",
]
CON_INDICADOR = ["frac_caida_mpio_t", "frac_caida_vec_t", "tasa_int_vec26", "ratio_t_1"]
NOMBRES = COVARIABLES_LOG + COVARIABLES
ETIQUETAS = {
    "ratio_t": "Razón de la semana actual", "ratio_t_1": "Razón de la semana anterior",
    "n_envios8": "Envíos en 8 semanas", "n_alimentos8": "Alimentos distintos en 8 semanas",
    "dist_km": "Distancia origen–mercado", "log_base8": "Nivel habitual (base de 8 semanas)",
    "cv8": "Variabilidad en 8 semanas", "pend8_rel": "Tendencia en 8 semanas",
    "activas8": "Semanas activas de 8", "activas26": "Semanas activas de 26",
    "frac_caida_mercado_t": "Caídas en el mismo mercado", "frac_caida_nacional_t": "Caídas en el país",
    "festivos_t1": "Festivos en la semana objetivo", "sem_sin": "Estacionalidad (seno)",
    "sem_cos": "Estacionalidad (coseno)", "frac_caida_mpio_t": "Caídas desde el mismo municipio",
    "frac_caida_vec_t": "Caídas en municipios vecinos", "tasa_int_vec26": "Interrupciones vecinas (26 sem.)",
    "tasa_int_mpio26": "Interrupciones del municipio (26 sem.)", "mismo_depto": "Mismo departamento",
    "local": "Origen local", "pdet_origen": "Municipio PDET",
}
TRAMOS = {"Historia: últimas 4 semanas": (-4, None), "Historia: semanas 5 a 13": (-13, -4),
          "Historia: semanas 14 a 52": (None, -13)}


def _grupos(n_cov: int) -> dict[str, list[int]]:
    g = {ETIQUETAS.get(c, c): [i] for i, c in enumerate(NOMBRES)}
    for j, c in enumerate(CON_INDICADOR):   # los indicadores van después de las numéricas
        if len(NOMBRES) + j < n_cov:
            g[ETIQUETAS.get(c, c)].append(len(NOMBRES) + j)
    g.pop(ETIQUETAS["sem_sin"]), g.pop(ETIQUETAS["sem_cos"])
    g["Estacionalidad"] = [NOMBRES.index("sem_sin"), NOMBRES.index("sem_cos")]
    return g


def oclusion(modelo: str, x: np.ndarray, cov: np.ndarray, cat: np.ndarray) -> list[tuple[str, float]]:
    """Aportes de cada grupo para una sola fila (x de forma (1, L, 3)), de mayor a menor en valor absoluto."""
    variantes_x, variantes_c, nombres = [x[0]], [cov[0]], ["original"]
    for nombre, idx in _grupos(cov.shape[1]).items():
        c = cov[0].copy()
        c[idx] = 0.0
        variantes_x.append(x[0]), variantes_c.append(c), nombres.append(nombre)
    for nombre, (a, b) in TRAMOS.items():
        v = x[0].copy()
        v[slice(a, b), 0] = 0.0
        v[slice(a, b), 1] = 0.0
        variantes_x.append(v), variantes_c.append(cov[0]), nombres.append(nombre)
    X, C = np.stack(variantes_x), np.stack(variantes_c)
    K = np.repeat(cat[:1], len(X), axis=0)
    y = inference.predecir(modelo, X, C, K)
    aportes = [(n, float(y[0] - yi)) for n, yi in zip(nombres[1:], y[1:])]
    return sorted(aportes, key=lambda t: -abs(t[1]))
