"""Tabla de costo de inferencia de todos los artefactos, medida en las mismas condiciones.

Uso:
    python src/costo_artefactos.py ARTEFACTOS [ARTEFACTOS ...] --salida resultados/costo_inferencia.csv

Lee `metadata.json` de cada carpeta, que escriben `exportar.py`, `exportar_onnx.py` y
`cuantizar_onnx.py`. Todas las latencias son en CPU con un hilo de ONNX Runtime, en el mismo equipo, con
entradas de la forma real. No mide nada nuevo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def fila(meta: dict) -> dict:
    o = meta["onnx"]
    lat = {(x["motor"], x["lote"]): x for x in o["latencia_cpu_un_hilo"]}
    q = meta.get("int8") or {}
    return {
        "modelo": meta.get("modelo"), "semilla": meta.get("semilla"), "parametros": meta["parametros"],
        "mflops_por_observacion": o["flops_por_observacion"] / 1e6,
        "ms_lote_1_mediana": lat[("onnxruntime", 1)]["mediana_ms"], "ms_lote_1_p95": lat[("onnxruntime", 1)]["p95_ms"],
        "ms_lote_512_mediana": lat[("onnxruntime", 512)]["mediana_ms"],
        "ms_por_muestra_lote_512": lat[("onnxruntime", 512)]["mediana_ms"] / 512,
        "memoria_pico_mb_lote_512": o["memoria_pico_mb_lote_512"],
        "mae_2025_exportado": meta["ida_y_vuelta"]["mae_exportado"],
        "ida_y_vuelta_dif_max": meta["ida_y_vuelta"]["diferencia_maxima_y"],
        "onnx_vs_pytorch_dif_max": o["verificacion"]["diferencia_maxima_y"],
        "int8": q.get("archivo") is not None if q else False,
        "mae_2025_int8": q.get("mae_int8"), "p_tost_int8": (q.get("tost_semanal") or {}).get("p_tost"),
        "equipo": o["equipo"]["procesador"],
    }


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("raices", type=Path, nargs="+")
    a.add_argument("--salida", type=Path, required=True)
    args = a.parse_args()
    metas = [json.loads(m.read_text(encoding="utf-8")) for r in args.raices for m in sorted(r.glob("*/metadata.json"))]
    t = pd.DataFrame([fila(m) for m in metas if "onnx" in m]).sort_values("mae_2025_exportado")
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.salida, index=False)
    print(t[["modelo", "parametros", "mflops_por_observacion", "ms_lote_1_mediana", "memoria_pico_mb_lote_512"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
