"""Cuantiza a INT8 el ONNX de un artefacto y verifica que la pérdida de MAE sea menor que δ.

Uso, para los modelos cuyo ONNX no cabe en un archivo de GitHub (100 MB):
    python src/cuantizar_onnx.py artifacts/nbeats_s1

Bloque B del enunciado: si un modelo es demasiado pesado, se cuantiza y se verifica que la pérdida de la
métrica primaria sea menor que δ, con TOST cuando sea viable.

1. `onnxruntime.quantization.quantize_dynamic` pasa los pesos de MatMul y Gemm a INT8 y escribe
   `modelo_int8.onnx`;
2. pronostica 2025 con el ONNX de 32 bits y con el de INT8, sobre las mismas filas;
3. calcula el MAE de cada uno y la diferencia semanal d_w = MAE_int8,w − MAE_fp32,w en las 52 semanas;
4. hace TOST con márgenes ±δ sobre la media de d_w (dos pruebas t de una cola, de nivel 0,05).

No elige nada con 2025: el modelo y su configuración ya estaban fijados, y esto solo comprueba que la
compresión no cambia el resultado más allá de δ. El resultado se agrega a `metadata.json`, en la clave
`int8`. Si la equivalencia no se sostiene, el archivo INT8 se borra y el modelo se muestra en el
dashboard con resultados precalculados.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from exportar import cargar

DELTA = 0.0032
ALFA = 0.05


def tost(d: np.ndarray, delta: float = DELTA) -> dict:
    """TOST de la media de d frente a ±δ: equivalente si los dos p son menores que ALFA."""
    d = np.asarray(d, float)
    n, media, ee = len(d), float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    if ee == 0:
        p_inf = p_sup = 0.0 if abs(media) < delta else 1.0
    else:
        p_inf = float(stats.t.sf((media + delta) / ee, n - 1))   # H0: media ≤ −δ
        p_sup = float(stats.t.cdf((media - delta) / ee, n - 1))  # H0: media ≥ +δ
    return {"n": n, "media": media, "ee": ee, "p_inferior": p_inf, "p_superior": p_sup,
            "p_tost": max(p_inf, p_sup), "equivalente": max(p_inf, p_sup) < ALFA, "delta": delta}


def _predecir(ruta: Path, c) -> np.ndarray:
    import onnxruntime as ort

    s = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    salidas = []
    for i in range(0, len(c.y), 8192):
        salidas.append(s.run(None, {"x": c.x[i:i + 8192], "covariables": c.covariables[i:i + 8192],
                                    "categoricas": c.categoricas[i:i + 8192]})[0])
    return np.concatenate(salidas).astype(np.float64)


def cuantizar(carpeta: Path, p: pd.DataFrame, filas: np.ndarray) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    carpeta = Path(carpeta)
    fp32, int8 = carpeta / "modelo.onnx", carpeta / "modelo_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    art = cargar(carpeta)
    c = art.conjunto(p, filas)
    a, b = _predecir(fp32, c), _predecir(int8, c)
    semana = pd.to_datetime(c.semana_t1)
    err = pd.DataFrame({"semana": semana, "fp32": np.abs(c.y - a), "int8": np.abs(c.y - b)})
    sem = err.groupby("semana")[["fp32", "int8"]].mean()
    prueba = tost((sem["int8"] - sem["fp32"]).to_numpy())
    info = {"archivo": int8.name, "sha256": hashlib.sha256(int8.read_bytes()).hexdigest(),
            "bytes": int8.stat().st_size, "bytes_fp32": fp32.stat().st_size,
            "mae_fp32": float(err["fp32"].mean()), "mae_int8": float(err["int8"].mean()),
            "diferencia_maxima_y": float(np.max(np.abs(a - b))), "tost_semanal": prueba}
    if not prueba["equivalente"]:
        int8.unlink()
        info["archivo"] = None
    meta = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
    meta["int8"] = info
    (carpeta / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    return info


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("carpetas", type=Path, nargs="+")
    args = a.parse_args()
    from congelar_prueba import verificar_hash
    from correr import _filas_prueba
    from datos import cargar_panel
    verificar_hash()
    p = cargar_panel(incluir_prueba=True)
    _, prueba = _filas_prueba(p)
    for carpeta in args.carpetas:
        r = cuantizar(carpeta, p, prueba)
        t = r["tost_semanal"]
        print(f"{carpeta}: {r['bytes_fp32'] / 2**20:.0f} MB → {r['bytes'] / 2**20:.0f} MB; MAE {r['mae_fp32']:.5f} → "
              f"{r['mae_int8']:.5f}; TOST p = {t['p_tost']:.2g}, equivalente = {t['equivalente']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
