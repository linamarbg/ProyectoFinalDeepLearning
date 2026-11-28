"""Resume el desarrollo del modelo original y aplica la regla para fijar λ de `design_log.md`.

Uso:
    python experiments/bitacora_desarrollo.py desarrollo.csv [--md salida.md]

El CSV trae una fila por variante, bloque (`pliegue`, de 1 a 3) y semilla, con su `mae`. Imprime el MAE
medio por bloque de cada variante, las diferencias pareadas del original frente a cada ablación y la
decisión sobre λ.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ABLACIONES = ("fija", "sin_regimen")


def tabla(t: pd.DataFrame) -> pd.DataFrame:
    """MAE medio por variante y bloque, con el número de semillas."""
    return t.pivot_table(index="variante", columns="pliegue", values="mae", aggfunc="mean")


def diferencias(t: pd.DataFrame, ablacion: str) -> pd.DataFrame:
    """d = MAE(original) − MAE(ablación) por bloque y semilla, solo en los pares completos."""
    a = t[t["variante"] == "original"].set_index(["pliegue", "semilla"])["mae"]
    b = t[t["variante"] == ablacion].set_index(["pliegue", "semilla"])["mae"]
    d = (a - b).dropna()
    return d.rename("d").reset_index()


def decidir(t: pd.DataFrame, bloques: int = 3, pares: int = 15) -> dict:
    """Aplica la regla. Devuelve si se mantiene λ = 0,5 y el detalle; exige el desarrollo completo."""
    detalle, mantiene = {}, True
    for ab in ABLACIONES:
        d = diferencias(t, ab)
        por_bloque = d.groupby("pliegue")["d"].mean()
        completo = len(d) == pares and len(por_bloque) == bloques
        ok = completo and d["d"].mean() < 0 and int((por_bloque < 0).sum()) >= 2
        detalle[ab] = {"pares": len(d), "media": float(d["d"].mean()) if len(d) else float("nan"),
                       "bloques_mejor": int((por_bloque < 0).sum()), "por_bloque": por_bloque.round(5).to_dict(),
                       "completo": completo, "cumple": ok}
        mantiene &= ok
    completo = all(v["completo"] for v in detalle.values())
    return {"completo": completo, "mantiene_lambda": completo and mantiene, "detalle": detalle}


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("csv", type=Path)
    args = a.parse_args()
    t = pd.read_csv(args.csv)
    print(tabla(t).round(5).to_string())
    r = decidir(t)
    for ab, v in r["detalle"].items():
        print(f"original − {ab}: media {v['media']:+.5f} en {v['pares']} pares; mejor en {v['bloques_mejor']} de 3 bloques")
    if not r["completo"]:
        print("Desarrollo incompleto: la regla todavía no se aplica.")
    else:
        print("Decisión: " + ("se mantiene λ = 0,5." if r["mantiene_lambda"] else "se corren λ = 0,1 y λ = 1."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
