"""Compara los tamizajes de Lina y de Camilo en los estudios que aparecen en ambos.

Uso:
    python3 literatura/comparar_tamizajes.py --camilo RUTA/tamizaje_camilo.csv

Empareja por DOI y, si no hay, por título normalizado. Un registro de Camilo marcado `dudoso` cuenta
como incluido, porque su protocolo lo pasa a texto completo. No cambia ninguna decisión.

Escribe `comparacion_tamizaje.csv`, con una fila por estudio común, y `comparacion_tamizaje.json`,
con el resumen.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from preparar_tamizaje_lina import normalizar_doi, normalizar_titulo

CARPETA = Path(__file__).resolve().parent


def emparejar(lina: pd.DataFrame, camilo: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una fila por registro de Lina que también está en Camilo."""
    base = camilo[camilo["criterio"] != "E6"].copy()
    por_doi, por_titulo = {}, {}
    for i, (doi, titulo) in enumerate(zip(base["doi"].map(normalizar_doi), base["titulo"].map(normalizar_titulo))):
        if doi:
            por_doi.setdefault(doi, i)
        if titulo:
            por_titulo.setdefault(titulo, i)
    filas = []
    for _, r in lina.iterrows():
        doi, titulo = normalizar_doi(r["doi"]), normalizar_titulo(r["titulo"])
        pos = por_doi.get(doi) if doi else None
        via = "doi"
        if pos is None:
            pos, via = por_titulo.get(titulo) if titulo else None, "titulo"
        if pos is None:
            continue
        c = base.iloc[pos]
        filas.append({
            "id_lina": r["id_registro"], "id_camilo": c["id_registro"], "emparejado_por": via, "titulo": r["titulo"],
            "anio": r["anio"], "en_periodo": r["en_periodo"], "decision_lina": r["decision"], "criterio_lina": r["criterio"],
            "decision_camilo": c["decision"], "criterio_camilo": c["criterio"],
            "pasa_lina": r["decision"] == "incluir", "pasa_camilo": c["decision"] in ("incluir", "dudoso"),
            "origen_lina": "fallo_claude" if r["nota"].startswith("Fallo") else "regla",
        })
    t = pd.DataFrame(filas)
    t["coinciden"] = t["pasa_lina"] == t["pasa_camilo"]
    return t


def acuerdo(t: pd.DataFrame) -> dict:
    """Calcula tabla 2x2, acuerdo observado y kappa de Cohen con intervalo aproximado al 95 %."""
    n = len(t)
    if n == 0:
        return {"n": 0}
    ambos = int((t["pasa_lina"] & t["pasa_camilo"]).sum())
    solo_lina = int((t["pasa_lina"] & ~t["pasa_camilo"]).sum())
    solo_camilo = int((~t["pasa_lina"] & t["pasa_camilo"]).sum())
    ninguno = n - ambos - solo_lina - solo_camilo
    po = (ambos + ninguno) / n
    p_l, p_c = (ambos + solo_lina) / n, (ambos + solo_camilo) / n
    pe = p_l * p_c + (1 - p_l) * (1 - p_c)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    se = math.sqrt(po * (1 - po) / n) / (1 - pe) if pe < 1 else float("nan")
    return {"n": n, "ambos_incluyen": ambos, "solo_lina_incluye": solo_lina, "solo_camilo_incluye": solo_camilo,
            "ambos_excluyen": ninguno, "acuerdo_observado": round(po, 4), "kappa": round(kappa, 4),
            "kappa_ic95": [round(kappa - 1.96 * se, 4), round(kappa + 1.96 * se, 4)]}


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--camilo", required=True)
    a = args.parse_args()

    lina = pd.read_csv(CARPETA / "tamizaje_lina.csv", dtype=str, keep_default_na=False)
    camilo = pd.read_csv(a.camilo, dtype=str, keep_default_na=False)
    t = emparejar(lina, camilo)
    t.sort_values(["coinciden", "id_lina"]).to_csv(CARPETA / "comparacion_tamizaje.csv", index=False, encoding="utf-8")

    no = t[~t["coinciden"]]
    resumen = {
        "registros_lina": len(lina), "registros_camilo_sin_duplicados": int((camilo["criterio"] != "E6").sum()),
        "en_comun": len(t), "emparejados_por": t["emparejado_por"].value_counts().to_dict(),
        "acuerdo_global": acuerdo(t),
        "acuerdo_solo_2018_2026": acuerdo(t[t["en_periodo"] == "si"]),
        "acuerdo_por_origen_de_lina": {o: acuerdo(g) for o, g in t.groupby("origen_lina")},
        "desacuerdos": {
            "total": len(no),
            "solo_lina_incluye_por_criterio_de_camilo": no[no["pasa_lina"]]["criterio_camilo"].value_counts().to_dict(),
            "solo_camilo_incluye_por_criterio_de_lina": no[no["pasa_camilo"]]["criterio_lina"].value_counts().to_dict(),
        },
    }
    (CARPETA / "comparacion_tamizaje.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
