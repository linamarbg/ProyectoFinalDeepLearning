"""Referencias ingenuas y margen δ de cada conjunto adicional (preregistro/conjuntos_adicionales.md).

Las tres referencias del panel (`referencias.py`): mediana del entrenamiento, persistencia e ingenuo
estacional (52 semanas, con la persistencia de respaldo). Son deterministas.

* Validación: el bloque k4 (`panel_adicional.preparar_validacion`), con la mediana de su
  entrenamiento. δ = 1 % del MAE de esa mediana, la regla que dio δ = 0,0032 en el panel.
* Prueba (`--prueba --confirmar`): verifica el hash, deja constancia y evalúa las tres referencias
  una sola vez sobre las filas de prueba, con la mediana y la escala del MASE de todo el
  entrenamiento, como en la etapa 2 de la definitiva. Si ya hay constancia, no repite.

Salidas, en `resultados/conjuntos_adicionales/{conjunto}/`: `referencias_validacion.csv`, `delta.json`
y, con `--prueba`, `referencias_prueba.csv`, `evaluaciones_prueba_referencias.csv` y las predicciones
en `predicciones_referencias_prueba.csv`.

Uso:
    python src/referencias_adicionales.py --conjunto ilinet
    python src/referencias_adicionales.py --conjunto ilinet --prueba --confirmar
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

import numpy as np
import pandas as pd

from config import RAIZ
from conjuntos_adicionales import CONJUNTOS
from datos import pliegues_externos
from metricas import escala_mase, evaluar
from referencias import ingenuo_estacional, persistencia

FRACCION_DELTA = 0.01


def carpeta(conjunto: str):
    c = RAIZ / "resultados" / "conjuntos_adicionales" / conjunto
    c.mkdir(parents=True, exist_ok=True)
    return c


def predicciones(p: pd.DataFrame, filas_tr: np.ndarray) -> dict[str, np.ndarray]:
    y = p["y_reg"].to_numpy()
    esta, _ = ingenuo_estacional(p)
    return {"mediana_entrenamiento": np.full(len(p), np.median(y[filas_tr])),
            "persistencia": persistencia(p), "ingenuo_estacional": esta}


def tabla(p: pd.DataFrame, filas_tr: np.ndarray, filas_eval: np.ndarray, conjunto: str) -> pd.DataFrame:
    y = p["y_reg"].to_numpy()
    _, hay = ingenuo_estacional(p)
    escala = escala_mase(p, filas_tr)
    return pd.DataFrame([{"conjunto": conjunto, "modelo": n, "filas": len(filas_eval),
                          "cobertura_estacional": float(hay[filas_eval].mean()) if n == "ingenuo_estacional" else 1.0,
                          **evaluar(y[filas_eval], pred[filas_eval], escala)}
                         for n, pred in predicciones(p, filas_tr).items()])


def validacion(conjunto: str) -> pd.DataFrame:
    from panel_adicional import cargar_panel_adicional

    p = cargar_panel_adicional(conjunto)
    tr, va = pliegues_externos(p)[-1]
    t = tabla(p, tr, va, conjunto).assign(pliegue="k4")
    mae_mediana = float(t.loc[t["modelo"] == "mediana_entrenamiento", "mae"].iloc[0])
    c = carpeta(conjunto)
    t.to_csv(c / "referencias_validacion.csv", index=False)
    (c / "delta.json").write_text(json.dumps({
        "conjunto": conjunto, "mae_mediana_validacion_k4": mae_mediana, "fraccion": FRACCION_DELTA,
        "delta": FRACCION_DELTA * mae_mediana, "fecha": str(date.today())}, indent=2) + "\n")
    return t


def prueba(conjunto: str) -> pd.DataFrame | None:
    from entrenamiento import entorno
    from panel_adicional import _filas_prueba, cargar_panel_adicional, verificar_hash

    c = carpeta(conjunto)
    registro = c / "evaluaciones_prueba_referencias.csv"
    if registro.exists():
        print(f"{conjunto}: las referencias ya evaluaron la prueba ({registro.name}); no se repite.")
        return None
    huella = verificar_hash(conjunto)
    pd.DataFrame([{"conjunto": conjunto, "fecha": str(date.today()), "hash_prueba": huella,
                   "commit": entorno()["commit"]}]).to_csv(registro, index=False)
    p = cargar_panel_adicional(conjunto, incluir_prueba=True)
    tr, te = _filas_prueba(p)
    t = tabla(p, tr, te, conjunto).assign(pliegue="prueba")
    t.to_csv(c / "referencias_prueba.csv", index=False)
    preds = predicciones(p, tr)
    q = p.iloc[te]
    pd.DataFrame({"fila": q["fila"].to_numpy(), "mercado": q["mercado"].to_numpy(),
                  "semana_t1": q["semana_t1"].to_numpy(), "y_real": q["y_reg"].to_numpy(),
                  **{n: v[te] for n, v in preds.items()}}).to_csv(c / "predicciones_referencias_prueba.csv",
                                                                   index=False)
    return t


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--conjunto", required=True, choices=CONJUNTOS)
    a.add_argument("--prueba", action="store_true")
    a.add_argument("--confirmar", action="store_true")
    args = a.parse_args()
    if args.prueba and not args.confirmar:
        raise ValueError("Esto evalúa la prueba: usa --confirmar, solo después de la definitiva.")
    t = prueba(args.conjunto) if args.prueba else validacion(args.conjunto)
    if t is not None:
        print(t.round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
