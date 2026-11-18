"""Puntaje y selección del Top 10 del Entregable 2 (sección 3.2 del enunciado).

Lee las frecuencias de familia de literatura/conteo_modelos_conjunto.json (491 estudios) y combina
cuatro criterios con pesos fijados aquí, antes de ver el desempeño de cualquier modelo:

    representatividad  frecuencia de la familia en los 491 estudios, dividida por la mayor entre candidatos
    recencia           año del artículo original, escalado entre 2014 y 2024
    arquitectura       1 si el artículo publica una configuración de capas y dimensiones que se puede usar
                       tal cual (no entra en la búsqueda de la sección 14). TCN y DeepAR ajustan la
                       configuración a cada conjunto de datos y cuentan como no definidas.
    implementacion     1 si ya está en src/ (rama lina/entregable2), 0,5 si es una extensión directa
                       de algo que está, 0 si hay que escribirlo desde cero

Los criterios de citación normalizada y de desempeño reportado en conjuntos comparables no se
calculan: requieren datos bibliométricos verificados que no tenemos en el repositorio. Se declara como
limitación; el informe no cifra citas.

Salida: literatura/top10_e2.csv y literatura/top10_e2.md
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
conteo = json.load(open(RAIZ / "literatura" / "conteo_modelos_conjunto.json"))["familias_todos"]

# modelo, familia de la tabla de conteo, familia arquitectónica, año del artículo original, ¿define arquitectura?, implementación
CANDIDATOS = [
    ("TFT", "Transformer", "atención", 2021, 1, 1.0),
    ("PatchTST", "Transformer", "atención", 2023, 1, 1.0),
    ("iTransformer", "Transformer", "atención", 2024, 1, 0.5),
    ("Transformer (codificador)", "Transformer", "atención", 2017, 0, 0.5),
    ("N-BEATS", "N-BEATS/N-HiTS", "descomposición", 2020, 1, 1.0),
    ("N-HiTS", "N-BEATS/N-HiTS", "descomposición", 2023, 1, 0.5),
    ("DLinear", None, "lineal", 2023, 1, 1.0),
    ("GRU", "GRU", "recurrente", 2014, 0, 0.5),
    ("RNN simple (Elman)", "RNN simple/Elman", "recurrente", 1990, 0, 0.5),
    ("TCN", "TCN", "convolucional", 2018, 0, 0.5),
    ("TDNN/NAR", "TDNN/NAR", "perceptrón con retardos", 1989, 0, 0.0),
    ("ELM", "ELM", "no gradiente", 2006, 0, 0.0),
    ("GNN", "GNN", "grafos", 2017, 0, 0.0),
    ("DeepAR", "DeepAR", "recurrente probabilístico", 2020, 0, 0.0),
]
PESOS = {"representatividad": 0.35, "recencia": 0.25, "arquitectura": 0.20, "implementacion": 0.20}
# Se excluyen por regla, antes de puntuar: equivalen a un modelo base (TDNN/NAR es el MLP con retardos),
# no se entrenan por gradiente con el mismo presupuesto (ELM) o necesitan un grafo que el panel no define (GNN).
EXCLUIDOS = {"TDNN/NAR": "equivale al MLP del Entregable 1 con la ventana de retardos",
             "ELM": "no se entrena por gradiente: no admite el mismo presupuesto de ajuste",
             "GNN": "requiere un grafo que el panel no define"}

fam_max = max(v for k, v in conteo.items() if k not in ("n",))
filas = []
for nombre, fam, arq, anio, definida, impl in CANDIDATOS:
    rep = (conteo.get(fam, 0) / fam_max) if fam else 0.0
    rec = min(max((anio - 2014) / (2024 - 2014), 0.0), 1.0)
    s = (PESOS["representatividad"] * rep + PESOS["recencia"] * rec +
         PESOS["arquitectura"] * definida + PESOS["implementacion"] * impl)
    filas.append(dict(modelo=nombre, familia_conteo=fam or "(sin familia en el conteo)", familia=arq, anio=anio,
                      menciones_familia=conteo.get(fam, 0) if fam else 0, representatividad=round(rep, 3),
                      recencia=round(rec, 3), arquitectura_definida=definida, implementacion=impl,
                      puntaje=round(s, 4), excluido=EXCLUIDOS.get(nombre, "")))
df = pd.DataFrame(filas).sort_values("puntaje", ascending=False).reset_index(drop=True)
elegibles = df[df["excluido"] == ""].reset_index(drop=True)
elegibles["en_top10"] = elegibles.index < 10
df = df.merge(elegibles[["modelo", "en_top10"]], on="modelo", how="left").fillna({"en_top10": False})
df.to_csv(RAIZ / "literatura" / "top10_e2.csv", index=False)
top = df[df["en_top10"] == True]  # noqa: E712
assert top["familia"].nunique() >= 4, "el Top 10 debe cubrir al menos cuatro familias"
md = ["# Top 10 del Entregable 2", "", "Generado por `literatura/top10_e2.py`. Pesos: " +
      ", ".join(f"{k} {v}" for k, v in PESOS.items()) + ".", "",
      "| Modelo | Familia | Año | Menciones de la familia (491) | Arquitectura definida | Implementación | Puntaje | Top 10 | Exclusión |",
      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for r in df.itertuples():
    md.append(f"| {r.modelo} | {r.familia} | {r.anio} | {r.menciones_familia} | {r.arquitectura_definida} | "
              f"{r.implementacion} | {r.puntaje:.4f} | {'sí' if r.en_top10 else 'no'} | {r.excluido} |")
(RAIZ / "literatura" / "top10_e2.md").write_text("\n".join(md) + "\n")
print(df[["modelo", "familia", "puntaje", "excluido", "en_top10"]].to_string())
print("familias en el Top 10:", sorted(top["familia"].unique()))
