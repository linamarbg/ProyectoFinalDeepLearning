"""Diagrama de flujo de la búsqueda (tipo PRISMA) con los conteos del tamizaje conjunto.

Uso (desde la raíz del repositorio):
    python literatura/scripts_camilo/diagrama_prisma.py

Lee `literatura/tamizaje_conjunto_conteos.json` y `literatura/conteo_modelos_conjunto.json`. Si no
están en el árbol de trabajo (antes de unir las ramas), los toma de `origin/lina/pipeline` con
`git show`. Escribe `literatura/diagrama_prisma.png`.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RAIZ = Path(__file__).resolve().parents[2]
RAMA_LINA = "origin/lina/pipeline"


def leer_json(ruta: str) -> dict:
    local = RAIZ / ruta
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    return json.loads(subprocess.check_output(["git", "show", f"{RAMA_LINA}:{ruta}"], cwd=RAIZ, text=True))


def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def main() -> None:
    c = leer_json("literatura/tamizaje_conjunto_conteos.json")
    m = leer_json("literatura/conteo_modelos_conjunto.json")
    ide, dup, exc = c["identificados"], c["duplicados"], c["excluidos_por_criterio"]
    n_dup = sum(dup.values())
    assert ide["total"] - n_dup == c["unicos"]
    assert c["unicos"] - c["fuera_de_periodo"] == c["evaluados_en_periodo"]
    assert c["evaluados_en_periodo"] - sum(exc.values()) == c["incluidos"] == m["estudios"]
    texto_completo = m["fuente_extraccion"]["texto completo"]

    izquierda = [
        ("Identificación", f"Registros identificados: {miles(ide['total'])}\n"
                           f"Scopus {miles(ide['scopus'])} · WoS {ide['wos']} · IEEE {ide['ieee']} · arXiv {ide['arxiv']}"),
        ("Duplicados", f"Registros únicos: {miles(c['unicos'])}"),
        ("Período", f"Evaluados en 2018-2026: {miles(c['evaluados_en_periodo'])}"),
        ("Tamizaje", f"Estudios incluidos: {c['incluidos']}\n(título, resumen y palabras clave)"),
        ("Texto completo", f"Con texto completo leído: {texto_completo}\n"
                           f"Con extracción desde el resumen: {m['fuente_extraccion']['resumen']}"),
    ]
    # Exclusiones entre una etapa y la siguiente: la i-ésima va entre las cajas i e i + 1.
    derecha = [
        f"Duplicados eliminados: {n_dup}",
        f"Fuera del período: {c['fuera_de_periodo']}",
        "Excluidos por criterio: " + miles(sum(exc.values())) + "\n" +
        " · ".join(f"{k} {miles(v)}" for k, v in exc.items()),
        None,
    ]

    fig, ax = plt.subplots(figsize=(10, 8.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    alto, ys = 1.25, [8.6, 6.75, 4.9, 3.05, 1.2]
    for (etiqueta, texto), y in zip(izquierda, ys):
        ax.add_patch(FancyBboxPatch((0.3, y - alto / 2), 5.4, alto, boxstyle="round,pad=0.05",
                                    fc="#eef3f8", ec="#2b5c8a", lw=1.2))
        ax.text(0.45, y + alto / 2 - 0.2, etiqueta, fontsize=8.5, color="#2b5c8a", va="top", weight="bold")
        ax.text(3.0, y - 0.1, texto, fontsize=10, ha="center", va="center")
    for y0, y1, lateral in zip(ys, ys[1:], derecha):
        ax.annotate("", xy=(3.0, y1 + alto / 2 + 0.05), xytext=(3.0, y0 - alto / 2 - 0.05),
                    arrowprops=dict(arrowstyle="->", color="#2b5c8a", lw=1.2))
        if lateral:
            medio = (y0 + y1) / 2
            ax.add_patch(FancyBboxPatch((6.4, medio - 0.4), 3.4, 0.8, boxstyle="round,pad=0.05",
                                        fc="#f7f7f7", ec="#888888", lw=1))
            ax.text(8.1, medio, lateral, fontsize=9, ha="center", va="center")
            ax.annotate("", xy=(6.35, medio), xytext=(3.0, medio),
                        arrowprops=dict(arrowstyle="->", color="#888888", lw=1))
    k = c["acuerdo_en_periodo"]

    def coma(x: float) -> str:
        return f"{x:.4f}".replace(".", ",")

    ax.text(5, 0.05, f"Doble tamizaje en {k['n']} registros comunes: acuerdo {coma(k['acuerdo_observado'])}, "
                     f"kappa {coma(k['kappa'])} (IC 95 %: {coma(k['kappa_ic95'][0])} a {coma(k['kappa_ic95'][1])})",
            fontsize=8.5, ha="center", color="#444444")
    salida = RAIZ / "literatura" / "diagrama_prisma.png"
    fig.savefig(salida, dpi=160, bbox_inches="tight")
    print(salida)


if __name__ == "__main__":
    main()
