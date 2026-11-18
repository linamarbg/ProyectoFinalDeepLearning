"""EDA del Entregable 2: predictibilidad intrínseca y tabla de trazabilidad hallazgo-decisión.

Solo usa entrenamiento (datos_ml.cargar_panel lee hasta FIN_TRAIN). Escribe
eda/resultados/predictibilidad.json y eda/resultados/trazabilidad_hallazgo_decision.md.
Ejecutar desde la raíz:  python eda/fuentes/04_eda_predictibilidad.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "eda"))
sys.path.insert(0, str(RAIZ / "estadistica"))
import comun as C  # noqa: E402
from ampliacion_e2 import entropia_permutacion  # noqa: E402

p = C.cargar()
p = p[p["particion"] == "entrenamiento"]
M, idx, semanas = C.matriz_tasa(p, hasta=C.FIN_TRAIN)

# Serie nacional de y_reg medio por semana objetivo
nac = p.groupby("semana_t1")["y_reg"].mean().sort_index().to_numpy()
rng = np.random.default_rng(C.SEMILLA)

# Corredores con al menos 104 semanas consecutivas de y_reg
p = p.sort_values(["mercado", "cod_mpio", "semana_t1"])
g = p.groupby(["mercado", "cod_mpio"])["y_reg"]
largos = g.size()
elegibles = largos[largos >= 104].index.to_list()
muestra = [elegibles[i] for i in rng.choice(len(elegibles), min(300, len(elegibles)), replace=False)]
series = {k: g.get_group(k).to_numpy() for k in muestra}

R = {"nacional": {}, "corredores": {}, "n_elegibles": len(elegibles), "n_muestra": len(muestra)}
for orden in (3, 4, 5):
    R["nacional"][f"H_orden{orden}"] = entropia_permutacion(nac, orden)
    h = np.array([entropia_permutacion(s, orden) for s in series.values()])
    R["corredores"][f"H_orden{orden}"] = {"mediana": float(np.nanmedian(h)),
                                          "q10": float(np.nanquantile(h, .1)),
                                          "q90": float(np.nanquantile(h, .9))}
# Referencia: ruido blanco de la misma longitud
R["ruido_blanco_orden4"] = float(np.mean([entropia_permutacion(rng.normal(size=300), 4) for _ in range(100)]))

# Margen de mejora informal: MAE de persistencia y de la mediana en validación (resultados del E1)
ref = pd.read_csv(RAIZ / "resultados" / "referencias_validacion.csv")
R["referencias_validacion_mae"] = ref.groupby("modelo")["mae"].mean().round(4).to_dict()
C.guardar("predictibilidad", R)
print(json.dumps(R, indent=1)[:1500])
