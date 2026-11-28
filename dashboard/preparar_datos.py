"""Prepara los datos livianos del dashboard. Corre fuera de la app, con el entorno de entrenamiento.

Uso, con el panel en datos/ y las predicciones de la definitiva en Drive:
    python dashboard/preparar_datos.py --artefactos artifacts --drive "$DRIVE/proyecto_final_dl"

El dashboard nunca entrena ni lee el panel completo. Este script deja en `data/dashboard/`:

* `muestra_2025.npz` y `muestra_2025.csv`: las entradas ya transformadas (ventana, covariables y
  categóricas) de una muestra fija de corredores de 2025, con su identificación y su objetivo
  observado. La muestra son los `POR_MERCADO` corredores con más semanas en 2025 de cada uno de los
  `MERCADOS` mercados con más filas, sin mirar ningún pronóstico. Con ella la app pronostica en vivo.
  Las entradas se transforman con el `transformador.json` de los artefactos, que es el mismo en todos
  los modelos porque todos se ajustaron con las mismas filas;
* `intervalos_2025.csv`: por modelo y semana de 2025, el cuantil conformal en línea al 90 % de los
  residuos absolutos de las semanas anteriores (semilla 1, la de los artefactos). Es causal: la semana
  w no usa su propio error. Las primeras 8 semanas no tienen intervalo;
* `series_muestra.csv`: el y_reg observado de los corredores de la muestra desde 2023, para graficar
  la historia.

Las cifras agregadas (EDA, tabla de modelos, segmentos, costo) se leen de sus archivos del repositorio.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

MERCADOS = 6
POR_MERCADO = 4
ALFA = 0.10
ARRANQUE = 8
CARPETAS_DRIVE = ("resultados", "definitiva_e2_a/resultados", "definitiva_e2_b/resultados")


def elegir_muestra(p: pd.DataFrame, filas_prueba: np.ndarray) -> np.ndarray:
    t = p.iloc[filas_prueba]
    mercados = t["mercado"].value_counts().index[:MERCADOS]
    elegidos = []
    for m in mercados:
        c = (t[t["mercado"] == m].groupby("cod_mpio").size().sort_values(ascending=False, kind="stable"))
        elegidos += [(m, cod) for cod in c.index[:POR_MERCADO]]
    clave = pd.MultiIndex.from_frame(t[["mercado", "cod_mpio"]])
    return filas_prueba[clave.isin(elegidos)]


def cuantiles_en_linea(pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.sort_values("semana_t1")
    res = np.abs(pred["y_real"].to_numpy() - pred["y_pred"].to_numpy())
    semana = pd.to_datetime(pred["semana_t1"]).to_numpy()
    filas = []
    for i, w in enumerate(np.unique(semana)):
        previas = res[semana < w]
        n = len(previas)
        k = math.ceil((n + 1) * (1 - ALFA))
        q = float(np.partition(previas, k - 1)[k - 1]) if i >= ARRANQUE and k <= n else np.nan
        filas.append({"semana_t1": pd.Timestamp(w).date().isoformat(), "q90": q})
    return pd.DataFrame(filas)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--artefactos", type=Path, default=RAIZ / "artifacts")
    a.add_argument("--drive", type=Path, required=True)
    a.add_argument("--salida", type=Path, default=RAIZ / "data" / "dashboard")
    args = a.parse_args()

    from congelar_prueba import verificar_hash
    from config import VENTANA
    from correr import _filas_prueba
    from datos import cargar_panel
    from exportar import transformador_desde_dict
    from ventanas import construir_conjunto

    verificar_hash()
    p = cargar_panel(incluir_prueba=True)
    _, prueba = _filas_prueba(p)
    muestra = elegir_muestra(p, prueba)
    transformadores = sorted(args.artefactos.glob("*/transformador.json"))
    textos = {t.read_text(encoding="utf-8") for t in transformadores}
    if len(textos) != 1:
        raise RuntimeError(f"Se esperaba un solo transformador común y hay {len(textos)}.")
    tr = transformador_desde_dict(json.loads(textos.pop()))
    c = construir_conjunto(p, muestra, tr, VENTANA)

    args.salida.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.salida / "muestra_2025.npz", x=c.x, covariables=c.covariables,
                        categoricas=c.categoricas, fila=c.fila)
    t = p.iloc[muestra]
    meta = pd.DataFrame({"fila": c.fila, "mercado": t["mercado"].to_numpy(),
                         "cod_mpio": t["cod_mpio"].to_numpy(), "municipio": t["mpio_origen"].to_numpy(),
                         "departamento": t["depto_origen"].to_numpy(), "grupo": t["grupo_dom"].to_numpy(),
                         "semana_t1": pd.to_datetime(c.semana_t1).date, "y_real": c.y,
                         "dist_km": t["dist_km"].to_numpy()})
    meta.to_csv(args.salida / "muestra_2025.csv", index=False)

    corredores = set(zip(meta["mercado"], meta["cod_mpio"]))
    h = p[(p["semana_t1"] >= "2023-01-01")]
    h = h[pd.MultiIndex.from_frame(h[["mercado", "cod_mpio"]]).isin(corredores)]
    h[["mercado", "cod_mpio", "semana_t1", "y_reg"]].assign(
        semana_t1=lambda d: d["semana_t1"].dt.date).to_csv(args.salida / "series_muestra.csv", index=False)

    intervalos = []
    for carpeta in CARPETAS_DRIVE:
        for f in sorted((args.drive / carpeta / "predicciones" / "prueba").glob("*_s1.parquet")):
            modelo = f.stem[:-3]
            if modelo in {"ingenuo_estacional", "mediana_entrenamiento", "persistencia"}:
                continue
            intervalos.append(cuantiles_en_linea(pd.read_parquet(f)).assign(modelo=modelo))
    pd.concat(intervalos).drop_duplicates(["modelo", "semana_t1"]).to_csv(
        args.salida / "intervalos_2025.csv", index=False)
    print(f"muestra: {len(meta)} filas, {len(corredores)} corredores; intervalos de "
          f"{pd.concat(intervalos)['modelo'].nunique()} modelos")
    return 0


if __name__ == "__main__":
    sys.exit(main())
