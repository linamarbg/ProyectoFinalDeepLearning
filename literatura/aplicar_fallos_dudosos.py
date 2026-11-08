"""Aplica literatura/fallos_dudosos_lina.csv a literatura/tamizaje_lina.csv.

Uso:
    python3 literatura/aplicar_fallos_dudosos.py --fecha AAAA-MM-DD

Solo cambia registros con decisión `dudoso`. Exige un fallo válido para cada uno y actualiza los
conteos. Guarda el SHA-256 del archivo final para dejar constancia de cuál era el tamizaje antes de
compararlo con el de Camilo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

CARPETA = Path(__file__).resolve().parent
TAMIZAJE = CARPETA / "tamizaje_lina.csv"
FALLOS = CARPETA / "fallos_dudosos_lina.csv"
CONTEOS = CARPETA / "tamizaje_lina_conteos.json"
CRITERIOS = {"E1", "E2", "E3", "E4", "E5"}
NOTA = "Fallo de Claude tras leer título y extractos del resumen, por encargo de Lina"


def aplicar(tabla: pd.DataFrame, fallos: pd.DataFrame, fecha: str) -> pd.DataFrame:
    """Devuelve el tamizaje con los dudosos resueltos.

    Raises
    ------
    ValueError
        Si un dudoso no tiene fallo, si hay fallos que sobran o repetidos, o si alguno es inválido.
    """
    dudosos = set(tabla.loc[tabla["decision"] == "dudoso", "id_registro"])
    if not fallos["id_registro"].is_unique:
        raise ValueError("Hay registros con más de un fallo.")
    ids = set(fallos["id_registro"])
    if ids != dudosos:
        raise ValueError(f"Faltan {sorted(dudosos - ids)[:5]}; sobran {sorted(ids - dudosos)[:5]}.")
    malos = fallos[~fallos["decision"].isin(["incluir", "excluir"])
                   | ((fallos["decision"] == "excluir") & ~fallos["criterio"].isin(CRITERIOS))
                   | ((fallos["decision"] == "incluir") & (fallos["criterio"] != ""))
                   | (fallos["razon"].str.strip() == "")]
    if len(malos):
        raise ValueError(f"Fallos inválidos: {malos['id_registro'].tolist()[:5]}")

    salida = tabla.copy()
    f = fallos.set_index("id_registro")
    es_dudoso = salida["decision"] == "dudoso"
    ids_dudosos = salida.loc[es_dudoso, "id_registro"]
    salida.loc[es_dudoso, "criterio"] = ids_dudosos.map(f["criterio"]).to_numpy()
    salida.loc[es_dudoso, "nota"] = (NOTA + ": " + ids_dudosos.map(f["razon"])).to_numpy()
    salida.loc[es_dudoso, "fecha_decision"] = fecha
    salida.loc[es_dudoso, "decision"] = ids_dudosos.map(f["decision"]).to_numpy()
    return salida


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--fecha", required=True)
    fecha = args.parse_args().fecha

    tabla = pd.read_csv(TAMIZAJE, dtype=str, keep_default_na=False)
    fallos = pd.read_csv(FALLOS, dtype=str, keep_default_na=False)
    resultado = aplicar(tabla, fallos, fecha)
    temporal = TAMIZAJE.with_suffix(".tmp")
    resultado.to_csv(temporal, index=False, encoding="utf-8")
    os.replace(temporal, TAMIZAJE)

    conteos = json.loads(CONTEOS.read_text(encoding="utf-8"))
    en_periodo = resultado[resultado["en_periodo"] == "si"]
    conteos["fallo_dudosos"] = {
        "fecha": fecha,
        "metodo": "Claude leyó título y extractos del resumen, por encargo de Lina",
        "resueltos": len(fallos),
        "incluir": int((fallos["decision"] == "incluir").sum()),
        "excluir": int((fallos["decision"] == "excluir").sum()),
        "excluidos_por_criterio": fallos.loc[fallos["decision"] == "excluir", "criterio"].value_counts().sort_index().to_dict(),
    }
    conteos["tamizaje_final"] = {
        "evaluados": len(resultado),
        **{d: int((resultado["decision"] == d).sum()) for d in ("incluir", "excluir", "dudoso")},
        "excluidos_por_criterio": resultado.loc[resultado["decision"] == "excluir", "criterio"].value_counts().sort_index().to_dict(),
        "en_periodo_2018_2026": {d: int((en_periodo["decision"] == d).sum()) for d in ("incluir", "excluir", "dudoso")},
        "sha256_antes_de_comparar": hashlib.sha256(TAMIZAJE.read_bytes()).hexdigest(),
    }
    CONTEOS.write_text(json.dumps(conteos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: conteos[k] for k in ("fallo_dudosos", "tamizaje_final")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
