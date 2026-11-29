"""Condición 4 de R3 y análisis entre conjuntos (sección 8 de preregistro/conjuntos_adicionales.md).

Llama a las funciones de `estadistica/ejecutar_e3.py` sin cambiarlas:

* `consistencia_por_conjunto`: en M4 e ILINet, MAE por semilla de los 16 modelos (15 rivales y el
  original), t pareada original − rival con Holm por conjunto. Dominick quedó fuera (sección 9), así
  que el original debe tener el menor MAE medio en los dos conjuntos que quedan.
* `entre_conjuntos`: SIPSA, M4 e ILINet; MAE medio de cada modelo dividido por el MAE de la mediana
  del entrenamiento en la prueba de ese conjunto. Friedman con Iman–Davenport, Wilcoxon-Holm del
  original frente a cada rival y la prueba bayesiana de rangos con signo con ROPE de ±1 %.

Toda cifra sale de los archivos de `resultados/` y `estadistica/resultados_e3/`. Salida en
`resultados/conjuntos_adicionales/analisis_e3/`.

Uso:
    python src/analisis_conjuntos_e3.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "estadistica"))
from ejecutar_e3 import consistencia_por_conjunto, entre_conjuntos  # noqa: E402

ORIGINAL = "original"
ADICIONALES = ["m4_semanal", "ilinet"]
SEMILLAS = list(range(1, 11))
SALIDA = RAIZ / "resultados" / "conjuntos_adicionales" / "analisis_e3"


def mae_por_semilla(conjunto: str) -> pd.DataFrame:
    """Semillas × modelos con el MAE de la prueba, la familia y el original."""
    base = RAIZ / "resultados"
    fam = pd.read_csv(base / "conjuntos_adicionales" / conjunto / "metricas_por_corrida.csv")
    ori = pd.read_csv(base / "conjuntos_adicionales_original" / conjunto / "metricas_por_corrida.csv")
    t = pd.concat([fam, ori])
    t = t[(t["conjunto"] == "prueba") & t["semilla"].isin(SEMILLAS)]
    if t.duplicated(["modelo", "semilla"]).any():
        raise ValueError(f"{conjunto}: corridas repetidas.")
    return t.pivot(index="semilla", columns="modelo", values="mae")


def mediana_prueba(conjunto: str) -> float:
    r = pd.read_csv(RAIZ / "resultados" / "conjuntos_adicionales" / conjunto / "referencias_prueba.csv")
    return float(r.loc[r["modelo"] == "mediana_entrenamiento", "mae"].iloc[0])


def sipsa() -> tuple[pd.Series, float]:
    """MAE medio en 2025 con las semillas 1 a 10 (análisis de R3) y MAE de la mediana del entrenamiento."""
    m = pd.read_csv(RAIZ / "estadistica" / "resultados_e3" / "metricas_por_corrida.csv")
    m = m[m["semilla"].isin(SEMILLAS)]
    ref = pd.read_csv(RAIZ / "resultados" / "semillas_e3" / "comparacion_10" / "tabla_por_modelo.csv")
    med = float(ref.loc[ref["modelo"] == "mediana_entrenamiento", "mae_media"].iloc[0])
    return m.groupby("modelo")["mae"].mean(), med


def main() -> int:
    SALIDA.mkdir(parents=True, exist_ok=True)
    tablas = {c: mae_por_semilla(c) for c in ADICIONALES}
    for c, t in tablas.items():
        if t.shape != (len(SEMILLAS), 16):
            raise ValueError(f"{c}: se esperaban 10 semillas × 16 modelos y hay {t.shape}.")
    cons = consistencia_por_conjunto(tablas, ORIGINAL, minimo_mejor=len(ADICIONALES))
    cons["pares"].to_csv(SALIDA / "consistencia_por_conjunto.csv", index=False)

    s_mae, s_med = sipsa()
    filas = {"sipsa": s_mae / s_med}
    for c in ADICIONALES:
        filas[c] = tablas[c].mean() / mediana_prueba(c)
    rel = pd.DataFrame(filas).T
    if rel.isna().any().any():
        raise ValueError(f"Faltan modelos en algún conjunto: {rel.columns[rel.isna().any()].tolist()}.")
    rel.to_csv(SALIDA / "mae_relativo_por_conjunto.csv")
    ent = entre_conjuntos(rel, ORIGINAL)
    ent["pares"].to_csv(SALIDA / "entre_conjuntos_pares.csv", index=False)

    medias = {c: tablas[c].mean().sort_values() for c in ADICIONALES}
    resumen = {
        "condicion_4": cons["condicion_4"],
        "original_menor_mae_medio": cons["mejor_mae_medio"],
        "original_significativamente_peor": cons["significativamente_peor"],
        "posicion_original": {c: int(list(medias[c].index).index(ORIGINAL)) + 1 for c in ADICIONALES},
        "mejor_modelo": {c: medias[c].index[0] for c in ADICIONALES},
        "friedman_iman_davenport": {k: (float(v) if isinstance(v, (int, float)) else v)
                                    for k, v in ent["friedman_iman_davenport"].items()},
        "conjuntos_entre": list(rel.index),
    }
    (SALIDA / "resumen.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False, default=str),
                                         encoding="utf-8")
    print(json.dumps(resumen, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
