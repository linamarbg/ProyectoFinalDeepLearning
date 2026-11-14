"""Congela el conjunto de prueba: guarda su hash en preregistro/hash_prueba.json.

Uso:
    python3 src/congelar_prueba.py             # lo crea si no existe; si existe, lo verifica

Calcula el hash de las filas de 2025 sin mostrar ni resumir sus valores. Si el archivo ya existe y
el hash cambió, termina con error en vez de reemplazarlo.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import date

import pandas as pd

from config import FIN_TEST, INICIO_TEST, PANEL, RAIZ

RUTA_HASH = RAIZ / "preregistro" / "hash_prueba.json"
METODO = ("sha256 del CSV de las filas de prueba del panel crudo, orden semana_t1, mercado, "
          "cod_mpio; fechas %Y-%m-%d; decimales %.10g")


def hash_prueba() -> tuple[str, int]:
    """Calcula el hash canónico de las filas de prueba.

    Returns
    -------
    (hash SHA-256, número de filas)
    """
    filtros = [("semana_t1", ">=", INICIO_TEST), ("semana_t1", "<=", FIN_TEST)]
    t = pd.read_parquet(PANEL, filters=filtros)
    t = t.sort_values(["semana_t1", "mercado", "cod_mpio"], kind="mergesort")
    t = t[sorted(t.columns)]
    for c in t.columns:
        if pd.api.types.is_datetime64_any_dtype(t[c]):
            t[c] = t[c].dt.strftime("%Y-%m-%d")
    texto = t.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    return hashlib.sha256(texto.encode("utf-8")).hexdigest(), len(t)


def verificar_hash() -> str:
    """Comprueba que el conjunto de prueba es el congelado y devuelve su hash.

    Raises
    ------
    RuntimeError
        Si no hay hash guardado o si el conjunto cambió.
    """
    if not RUTA_HASH.exists():
        raise RuntimeError(f"Falta {RUTA_HASH}: corre src/congelar_prueba.py.")
    guardado = json.loads(RUTA_HASH.read_text(encoding="utf-8"))["sha256"]
    valor, _ = hash_prueba()
    if valor != guardado:
        raise RuntimeError(f"El conjunto de prueba cambió. Guardado {guardado}, ahora {valor}.")
    return valor


def main() -> int:
    valor, filas = hash_prueba()
    if RUTA_HASH.exists():
        guardado = json.loads(RUTA_HASH.read_text(encoding="utf-8"))
        if guardado["sha256"] != valor:
            print(f"ERROR: el conjunto de prueba cambió. Guardado {guardado['sha256']}, ahora {valor}")
            return 1
        print(f"Hash verificado: {valor} ({filas} filas)")
        return 0
    RUTA_HASH.write_text(json.dumps({
        "sha256": valor,
        "filas": filas,
        "inicio": str(INICIO_TEST.date()),
        "fin": str(FIN_TEST.date()),
        "metodo": METODO,
        "fecha": str(date.today()),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Hash guardado: {valor} ({filas} filas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
