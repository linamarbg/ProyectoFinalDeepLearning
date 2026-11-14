"""Referencias ingenuas sobre los bloques de validación. No lee ni evalúa 2025.

Uso:
    python3 src/referencias.py

Oficiales:

* `persistencia`: supone que la tasa de t+1 repite la de t y la expresa sobre la base del objetivo:
  log1p(tasa_t / base8_t), que es log1p(ratio_t). Existe en todas las filas.
* `ingenuo_estacional`: repite el objetivo de hace 52 semanas: el y_reg de la fila t-52. Si esa
  fila no existe, usa la persistencia, y la columna `cobertura` dice cuántas filas sí la tenían.

Variantes, registradas para que se vea qué se comparó y evaluadas solo en las filas que las tienen:

* `persistencia_objetivo`: el y_reg de la fila t-1, sin respaldo.
* `estacional_sobre_base_actual`: la tasa de hace 52 semanas sobre la base de hoy, sin respaldo.
* `mediana_entrenamiento`: un pronóstico constante, la mediana del entrenamiento de cada bloque. Es
  contexto para fijar el margen delta: minimiza el MAE entre los pronósticos que no usan variables.

Escribe `resultados/referencias_validacion.csv` y las predicciones de las dos oficiales y de la
mediana. En la comparación estadística, las tres deben listarse en `--referencias`.

También escribe `resultados/referencias_variabilidad_semanal.csv`: cuánto varía entre semanas la
diferencia de MAE de cada par y qué diferencia detectaría una prueba pareada por semanas.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import FIN_TEST, INICIO_TEST, SALIDA
from datos import cargar_panel, pliegues_externos
from metricas import escala_mase, evaluar
from piloto import diferencia_minima_detectable
from salidas import actualizar_csv, guardar_predicciones
from ventanas import fila_rezagada, indices_temporales

ESTACIONALIDAD = 52   # semanas
SEMILLA_REFERENCIA = 0  # son deterministas; el 0 solo completa el nombre del archivo
SEMANAS_PRUEBA = (FIN_TEST - INICIO_TEST).days // 7 + 1  # semanas objetivo de la prueba


def persistencia(p: pd.DataFrame) -> np.ndarray:
    """Pronostica con la tasa de la semana t sobre la base del objetivo."""
    return np.log1p(p["ratio_t"].to_numpy())


def ingenuo_estacional(p: pd.DataFrame, m: int = ESTACIONALIDAD) -> tuple[np.ndarray, np.ndarray]:
    """Pronostica con el y_reg de la fila t-m, y con la persistencia si esa fila no existe.

    Returns
    -------
    (pronóstico, máscara de las filas que sí tenían el dato de hace m semanas)
    """
    previa = fila_rezagada(*indices_temporales(p), m)
    hay = previa >= 0
    return np.where(hay, p["y_reg"].to_numpy()[previa], persistencia(p)), hay


def mediana_entrenamiento(p: pd.DataFrame) -> np.ndarray:
    """Pronostica cada bloque con la mediana de su entrenamiento; deja NaN fuera de los bloques."""
    y = p["y_reg"].to_numpy()
    pred = np.full(len(p), np.nan)
    for tr, va in pliegues_externos(p):
        pred[va] = np.median(y[tr])
    return pred


def _variantes(p: pd.DataFrame) -> dict[str, np.ndarray]:
    """Calcula las variantes de contraste; dejan NaN donde no hay dato."""
    cid, w, pos = indices_temporales(p)
    y = p["y_reg"].to_numpy()
    previa, anual = fila_rezagada(cid, w, pos, 1), fila_rezagada(cid, w, pos, ESTACIONALIDAD)
    tasa_anual = p["tasa_t1"].fillna(0.0).to_numpy()[anual] / p["base8"].to_numpy()
    return {
        "persistencia_objetivo": np.where(previa >= 0, y[previa], np.nan),
        "estacional_sobre_base_actual": np.where(anual >= 0, np.log1p(tasa_anual), np.nan),
    }


def evaluar_referencias(p: pd.DataFrame) -> pd.DataFrame:
    """Evalúa cada referencia en cada bloque y en los cuatro juntos."""
    pers = persistencia(p)
    esta, hay = ingenuo_estacional(p)
    modelos = {
        "persistencia": (pers, np.ones(len(p), dtype=bool), True),
        "ingenuo_estacional": (esta, hay, True),
    }
    for nombre, v in _variantes(p).items():
        modelos[nombre] = (v, ~np.isnan(v), False)

    constante = mediana_entrenamiento(p)
    modelos["mediana_entrenamiento"] = (constante, ~np.isnan(constante), False)

    y = p["y_reg"].to_numpy()
    pliegues = pliegues_externos(p)
    escalas = [escala_mase(p, tr) for tr, _ in pliegues]
    filas = []
    for nombre, (pred, disponible, oficial) in modelos.items():
        juntos, escala_juntos = [], []
        for k, ((_, va), escala) in enumerate(zip(pliegues, escalas), start=1):
            usar = va if oficial else va[disponible[va]]
            filas.append({"modelo": nombre, "oficial": oficial, "pliegue": f"k{k}", "filas": len(usar),
                          "cobertura": float(disponible[va].mean()),
                          **evaluar(y[usar], pred[usar], escala)})
            juntos.append(usar)
            escala_juntos.append(np.full(len(usar), escala))
        todas = np.concatenate(juntos)
        escala = float(np.concatenate(escala_juntos).mean())
        total_va = np.concatenate([va for _, va in pliegues])
        filas.append({"modelo": nombre, "oficial": oficial, "pliegue": "todos", "filas": len(todas),
                      "cobertura": float(disponible[total_va].mean()),
                      **evaluar(y[todas], pred[todas], escala)})
    return pd.DataFrame(filas)


def variabilidad_semanal(predicciones: dict[str, pd.DataFrame], semanas_prueba: int = SEMANAS_PRUEBA) -> pd.DataFrame:
    """Mide cuánto varía entre semanas la diferencia de MAE de cada par de referencias.

    Con esa desviación calcula la diferencia mínima detectable de una prueba pareada por semanas, para
    las semanas de la prueba y para todas las de validación. El cálculo supone semanas independientes.
    `autocorrelacion_1` dice cuánto se incumple: si es positiva, la diferencia detectable real es mayor.

    Parámetros
    ----------
    predicciones : nombre de la referencia -> tabla con `semana_t1`, `y_real` y `y_pred`.
    semanas_prueba : número de semanas del bloque de prueba.

    Devuelve
    -------
    Una fila por par, con la diferencia `a - b` del MAE semanal.
    """
    mae = pd.DataFrame({nombre: (t["y_real"] - t["y_pred"]).abs().groupby(t["semana_t1"]).mean()
                        for nombre, t in predicciones.items()})
    filas = []
    for a, b in itertools.combinations(mae.columns, 2):
        d = (mae[a] - mae[b]).dropna()
        sigma = float(d.std(ddof=1))
        filas.append({"a": a, "b": b, "semanas": len(d), "dif_media": float(d.mean()), "sigma_semanal": sigma,
                      "autocorrelacion_1": float(d.autocorr(1)), "semanas_prueba": semanas_prueba,
                      "mde_semanas_prueba": diferencia_minima_detectable(sigma, semanas_prueba),
                      "mde_semanas_validacion": diferencia_minima_detectable(sigma, len(d))})
    return pd.DataFrame(filas)


def main(salida: Path = SALIDA) -> int:
    p = cargar_panel()
    tabla = evaluar_referencias(p)
    actualizar_csv(Path(salida) / "resultados" / "referencias_validacion.csv", tabla,
                   clave=["modelo", "pliegue"])

    validacion = np.concatenate([va for _, va in pliegues_externos(p)])
    t = p.iloc[validacion]
    esta, _ = ingenuo_estacional(p)
    oficiales = {"persistencia": persistencia(p), "ingenuo_estacional": esta,
                 "mediana_entrenamiento": mediana_entrenamiento(p)}
    for nombre, pred in oficiales.items():
        ruta = guardar_predicciones(nombre, SEMILLA_REFERENCIA, t["fila"].to_numpy(),
                                    t["semana_t1"].to_numpy(), t["y_reg"].to_numpy(),
                                    pred[validacion], salida)
        print(f"{nombre}: {len(t)} predicciones en {ruta}")

    semanal = variabilidad_semanal({
        nombre: pd.DataFrame({"semana_t1": t["semana_t1"].to_numpy(), "y_real": t["y_reg"].to_numpy(),
                              "y_pred": pred[validacion]})
        for nombre, pred in oficiales.items()})
    actualizar_csv(Path(salida) / "resultados" / "referencias_variabilidad_semanal.csv", semanal, clave=["a", "b"])

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(tabla[tabla["pliegue"] == "todos"].round(4).to_string(index=False))
        print(semanal.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
