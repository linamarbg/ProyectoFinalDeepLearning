"""Incertidumbre, calibración y costo del E3: intervalos conformales en línea, calibración y Pareto.

Uso, con las predicciones de 2025 en Drive:
    python estadistica/incertidumbre_e3.py --drive "$DRIVE/proyecto_final_dl" --salida estadistica/resultados_e3_incertidumbre

No reentrena nada y no elige ningún modelo: resume predicciones de 2025 que ya estaban registradas.

1. **Intervalos conformales en línea.** Las predicciones de validación solo existen para los modelos
   del E1, así que la calibración no puede salir de k4 para todos los rivales. Se usa la misma regla
   para todos, y es causal: el intervalo de la semana w es ŷ ± q_w, donde q_w sale solo de los residuos
   |y − ŷ| de las semanas de 2025 anteriores a w. Las primeras `SEMANAS_ARRANQUE` semanas solo
   calibran y no se evalúan. Hay dos variantes:
   * `particion`: q_w es el cuantil conformal (con la corrección ⌈(n+1)(1−α)⌉/n) de los residuos
     previos (Angelopoulos y Bates, 2022);
   * `adaptativa`: la inferencia conformal adaptativa de Gibbs y Candès (2021), por semanas. Se
     actualiza α_{w+1} = α_w + γ(α − err_w), donde err_w es la fracción de la semana w que quedó
     fuera, y q_w usa el nivel α_w.
   Se reporta la cobertura y el ancho medio, en total y por régimen (interrupción, y < ln 1,5).
2. **Calibración de los intervalos.** La cobertura empírica frente a la nominal en
   `NIVELES`; un modelo calibrado queda sobre la diagonal.
3. **Calibración de probabilidades.** `ece`, `brier` y `tabla_fiabilidad` sirven para la compuerta g
   del modelo original, que es una probabilidad de interrupción. Los rivales no producen una
   probabilidad. `ajustar_temperatura` ajusta una temperatura sobre los logits del bloque de parada.
4. **Pareto.** MAE medio en 2025 frente a costo: segundos de inferencia por 1000 observaciones,
   parámetros y segundos de entrenamiento, todos en Tesla T4, según los registros de cada corrida.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

UMBRAL_Y = math.log(1.5)
SEMANAS_ARRANQUE = 8
ALFA = 0.10
GAMMA = 0.005
NIVELES = (0.5, 0.8, 0.9, 0.95)
SEMILLAS = tuple(range(1, 9))   # las 8 semillas de la definitiva del E2, iguales para todos
CARPETAS_DRIVE = ("resultados", "definitiva_e2_a/resultados", "definitiva_e2_b/resultados")
REFERENCIAS = ("ingenuo_estacional", "mediana_entrenamiento", "persistencia")


# --- Conformal ------------------------------------------------------------------------------------

def cuantil_conformal(residuos: np.ndarray, alfa: float) -> float:
    """Cuantil ⌈(n+1)(1−α)⌉/n de los residuos; +inf si n es muy pequeño para ese nivel."""
    n = len(residuos)
    if n == 0 or alfa <= 0:
        return math.inf
    if alfa >= 1:
        return 0.0
    k = math.ceil((n + 1) * (1 - alfa))
    if k > n:
        return math.inf
    return float(np.partition(residuos, k - 1)[k - 1])


def conformal_en_linea(semana: np.ndarray, y: np.ndarray, pred: np.ndarray, alfa: float = ALFA,
                       arranque: int = SEMANAS_ARRANQUE, adaptativa: bool = False,
                       gamma: float = GAMMA) -> pd.DataFrame:
    """Intervalo de cada fila con los residuos de las semanas anteriores.

    Returns
    -------
    DataFrame con `semana`, `y`, `pred`, `q`, `cubre` y `evaluada` (False en las de arranque).
    """
    orden = np.argsort(semana, kind="stable")
    semana, y, pred = np.asarray(semana)[orden], np.asarray(y, float)[orden], np.asarray(pred, float)[orden]
    residuo = np.abs(y - pred)
    semanas = np.unique(semana)
    q = np.full(len(y), np.nan)
    evaluada = np.zeros(len(y), bool)
    alfa_w = alfa
    for i, w in enumerate(semanas):
        filas = semana == w
        previas = residuo[semana < w]
        nivel = min(max(alfa_w, 0.0), 1.0) if adaptativa else alfa
        q[filas] = cuantil_conformal(previas, nivel)
        if i >= arranque:
            evaluada[filas] = True
        if adaptativa and len(previas):
            err = float(np.mean(residuo[filas] > q[filas]))
            alfa_w = alfa_w + gamma * (alfa - err)
    return pd.DataFrame({"semana": semana, "y": y, "pred": pred, "q": q,
                         "cubre": residuo <= q, "evaluada": evaluada})


def resumen_cobertura(t: pd.DataFrame, umbral: float = UMBRAL_Y) -> dict:
    """Cobertura y ancho medio en las filas evaluadas: total, en interrupción y en el resto."""
    e = t[t["evaluada"]]
    out = {}
    for nombre, m in [("total", np.ones(len(e), bool)), ("interrupcion", e["y"] < umbral),
                      ("resto", e["y"] >= umbral)]:
        s = e[m]
        out[f"cobertura_{nombre}"] = float(s["cubre"].mean()) if len(s) else math.nan
        out[f"ancho_{nombre}"] = float((2 * s["q"]).mean()) if len(s) else math.nan
    out["filas"] = int(len(e))
    return out


def curva_calibracion_intervalos(semana, y, pred, niveles=NIVELES, **kw) -> pd.DataFrame:
    """Cobertura empírica frente a la nominal, con intervalos conformales en línea por nivel."""
    filas = []
    for nivel in niveles:
        t = conformal_en_linea(semana, y, pred, alfa=1 - nivel, **kw)
        r = resumen_cobertura(t)
        filas.append({"nominal": nivel, "empirica": r["cobertura_total"], "ancho": r["ancho_total"]})
    return pd.DataFrame(filas)


# --- Calibración de probabilidades ----------------------------------------------------------------

def tabla_fiabilidad(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> pd.DataFrame:
    """Por intervalo de probabilidad: cuántas filas, probabilidad media y frecuencia observada."""
    prob, y = np.asarray(prob, float), np.asarray(y, float)
    cortes = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, cortes[1:-1]), 0, bins - 1)
    filas = []
    for b in range(bins):
        m = idx == b
        filas.append({"desde": cortes[b], "hasta": cortes[b + 1], "filas": int(m.sum()),
                      "prob_media": float(prob[m].mean()) if m.any() else math.nan,
                      "frecuencia": float(y[m].mean()) if m.any() else math.nan})
    return pd.DataFrame(filas)


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Error de calibración esperado: Σ (n_b/n)·|frecuencia_b − prob_media_b|."""
    t = tabla_fiabilidad(prob, y, bins)
    t = t[t["filas"] > 0]
    return float((t["filas"] * (t["frecuencia"] - t["prob_media"]).abs()).sum() / t["filas"].sum())


def brier(prob: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(prob, float) - np.asarray(y, float)) ** 2))


def ajustar_temperatura(logit: np.ndarray, y: np.ndarray) -> float:
    """T > 0 que minimiza la BCE de σ(logit / T). Se ajusta en el bloque de parada, nunca en 2025."""
    logit, y = np.asarray(logit, float), np.asarray(y, float)

    def bce(log_t: float) -> float:
        z = logit / math.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    return float(math.exp(optimize.minimize_scalar(bce, bounds=(-5, 5), method="bounded").x))


# --- Pareto ---------------------------------------------------------------------------------------

def frente_pareto(t: pd.DataFrame, error: str, costo: str) -> pd.Series:
    """True en las filas que ninguna otra domina: menor o igual en ambos y menor en alguno."""
    e, c = t[error].to_numpy(float), t[costo].to_numpy(float)
    dominada = [(((e <= e[i]) & (c <= c[i])) & ((e < e[i]) | (c < c[i]))).any() for i in range(len(t))]
    return pd.Series(~np.array(dominada), index=t.index)


# --- Lectura de Drive -----------------------------------------------------------------------------

def predicciones_prueba(drive: Path, semillas=SEMILLAS) -> dict[str, dict[int, pd.DataFrame]]:
    """{modelo: {semilla: predicciones de 2025}} de las carpetas de la definitiva."""
    out: dict[str, dict[int, pd.DataFrame]] = {}
    for carpeta in CARPETAS_DRIVE:
        for f in sorted((Path(drive) / carpeta / "predicciones" / "prueba").glob("*_s*.parquet")):
            modelo, s = f.stem.rsplit("_s", 1)
            if modelo in REFERENCIAS or int(s) not in semillas:
                continue
            out.setdefault(modelo, {})[int(s)] = pd.read_parquet(f)
    return out


def costos(drive: Path, semillas=SEMILLAS) -> pd.DataFrame:
    """Parámetros, segundos de entrenamiento e inferencia y GPU de cada corrida de la definitiva."""
    filas = []
    for carpeta in CARPETAS_DRIVE:
        for f in sorted((Path(drive) / carpeta / "corridas").glob("*_p0_s*.json")):
            modelo, s = f.stem.replace("_p0", "").rsplit("_s", 1)
            if int(s) not in semillas:
                continue
            r = json.loads(f.read_text())
            filas.append({"modelo": modelo, "semilla": int(s), "parametros": r["parametros"],
                          "segundos_entrenamiento": r["segundos_entrenamiento"],
                          "segundos_inferencia": r["segundos_inferencia"],
                          "filas_evaluacion": r["filas"]["evaluacion"],
                          "gpu": r["entorno_evaluacion"].get("gpu")})
    return pd.DataFrame(filas)


def analizar(drive: Path, salida: Path) -> dict:
    preds = predicciones_prueba(drive)
    cob, curvas = [], []
    for modelo, por_semilla in sorted(preds.items()):
        for s, p in sorted(por_semilla.items()):
            semana = pd.to_datetime(p["semana_t1"]).to_numpy()
            for variante, adaptativa in [("particion", False), ("adaptativa", True)]:
                t = conformal_en_linea(semana, p["y_real"], p["y_pred"], adaptativa=adaptativa)
                cob.append({"modelo": modelo, "semilla": s, "variante": variante, **resumen_cobertura(t)})
            c = curva_calibracion_intervalos(semana, p["y_real"], p["y_pred"])
            curvas.append(c.assign(modelo=modelo, semilla=s))
    cob = pd.DataFrame(cob)
    curvas = pd.concat(curvas)
    mae = pd.DataFrame([{"modelo": m, "semilla": s, "mae": float(np.mean(np.abs(p["y_real"] - p["y_pred"])))}
                        for m, d in preds.items() for s, p in d.items()])
    k = costos(drive)
    k["ms_por_1000"] = 1e3 * k["segundos_inferencia"] / k["filas_evaluacion"] * 1000
    par = (mae.merge(k, on=["modelo", "semilla"]).groupby("modelo")
           .agg(semillas=("semilla", "nunique"), mae=("mae", "mean"), parametros=("parametros", "first"),
                ms_por_1000=("ms_por_1000", "median"),
                segundos_entrenamiento=("segundos_entrenamiento", "median"),
                gpu=("gpu", lambda g: ",".join(sorted(set(map(str, g)))))).reset_index())
    for costo in ("ms_por_1000", "parametros", "segundos_entrenamiento"):
        par[f"pareto_{costo}"] = frente_pareto(par, "mae", costo)

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    cob.to_csv(salida / "conformal_por_corrida.csv", index=False)
    resumen = (cob.groupby(["modelo", "variante"]).mean(numeric_only=True).drop(columns="semilla")
               .reset_index())
    resumen.to_csv(salida / "conformal_resumen.csv", index=False)
    (curvas.groupby(["modelo", "nominal"]).mean(numeric_only=True).drop(columns="semilla").reset_index()
     .to_csv(salida / "calibracion_intervalos.csv", index=False))
    par.sort_values("mae").to_csv(salida / "pareto.csv", index=False)
    info = {"alfa": ALFA, "gamma": GAMMA, "semanas_arranque": SEMANAS_ARRANQUE, "niveles": list(NIVELES),
            "semillas": list(SEMILLAS), "modelos": sorted(preds),
            "nota": "Intervalos causales con residuos de semanas previas de 2025; no reentrena ni elige modelos."}
    (salida / "parametros.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--drive", type=Path, required=True, help="carpeta proyecto_final_dl de Drive")
    a.add_argument("--salida", type=Path, default=Path(__file__).parent / "resultados_e3_incertidumbre")
    args = a.parse_args()
    info = analizar(args.drive, args.salida)
    print(f"{len(info['modelos'])} modelos; resultados en {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
