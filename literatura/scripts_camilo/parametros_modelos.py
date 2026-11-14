"""Tamaño de los embeddings y número de parámetros de las tres arquitecturas propuestas.

Uso (desde la raíz del repositorio, con el venv del proyecto):
    python literatura/scripts_camilo/parametros_modelos.py

Lee las listas de covariables y categóricas de `src/config.py` en la rama `origin/lina/pipeline` con
`git show`, para no copiarlas a mano. Calcula el vocabulario de cada categórica con las filas de
entrenamiento (semana objetivo hasta FIN_TRAIN), como hace `Transformador.ajustar`, y le suma el 0 de
las categorías nuevas. Cada pliegue de validación ve menos semanas, así que sus vocabularios son
iguales o menores: estos tamaños son el máximo.

Cuenta los parámetros de cada configuración del espacio de búsqueda con fórmulas cerradas y los
comprueba armando los módulos de PyTorch. Escribe `literatura/parametros_modelos.json`.
"""
from __future__ import annotations

import ast
import itertools
import json
import math
import subprocess
from pathlib import Path

import pandas as pd
import torch
from torch import nn

RAIZ = Path(__file__).resolve().parents[2]
RAMA_LINA = "origin/lina/pipeline"

VENTANA, CANALES = 52, 3
OCULTA_CABEZA = 64          # capa oculta común de la cabeza
TOPE_EMBEDDING = 16
UNIDADES = [32, 64, 128]
CAPAS = {"MLP": [2, 3], "LSTM": [1, 2], "CNN": [2, 3]}
KERNEL = 3


def constantes_lina() -> tuple[dict, str]:
    """Lee las listas y la fecha de corte de config.py sin ejecutarlo."""
    fuente = subprocess.check_output(["git", "show", f"{RAMA_LINA}:src/config.py"], cwd=RAIZ, text=True)
    commit = subprocess.check_output(["git", "rev-parse", "--short", RAMA_LINA], cwd=RAIZ, text=True).strip()
    valores = {}
    for nodo in ast.parse(fuente).body:
        if isinstance(nodo, ast.Assign) and isinstance(nodo.targets[0], ast.Name):
            nombre = nodo.targets[0].id
            if nombre in {"COVARIABLES", "COVARIABLES_LOG", "CON_INDICADOR", "CATEGORICAS"}:
                valores[nombre] = ast.literal_eval(nodo.value)
            elif nombre == "FIN_TRAIN":
                valores[nombre] = nodo.value.args[0].value
    return valores, commit


def dim_embedding(n: int) -> int:
    """Regla propia: la mitad de la cardinalidad, redondeada hacia arriba, con tope de 16."""
    return min(TOPE_EMBEDDING, math.ceil(n / 2))


def densa(entrada: int, salida: int) -> int:
    return (entrada + 1) * salida


def parametros(modelo: str, u: int, capas: int, n_cov: int, emb: list[tuple[int, int]]) -> dict:
    """Parámetros del cuerpo, de la cabeza y de los embeddings, con fórmulas cerradas."""
    if modelo == "MLP":
        cuerpo = densa(VENTANA * CANALES, u) + (capas - 1) * densa(u, u)
        rep = u
    elif modelo == "LSTM":
        # PyTorch usa dos vectores de sesgo por compuerta: 4h(d + h) + 8h por capa.
        cuerpo = sum(4 * u * ((CANALES if i == 0 else u) + u) + 8 * u for i in range(capas))
        rep = u
    else:
        cuerpo = sum((CANALES if i == 0 else u) * u * KERNEL + u for i in range(capas))
        rep = 2 * u  # promedio global y última semana
    d_emb = sum(d for _, d in emb)
    cabeza = densa(rep + n_cov + d_emb, OCULTA_CABEZA) + densa(OCULTA_CABEZA, 1)
    embeddings = sum(n * d for n, d in emb)
    return {"cuerpo": cuerpo, "cabeza": cabeza, "embeddings": embeddings,
            "total": cuerpo + cabeza + embeddings}


class Red(nn.Module):
    """Las tres arquitecturas con la cabeza común, solo para contar parámetros."""

    def __init__(self, modelo: str, u: int, capas: int, n_cov: int, emb: list[tuple[int, int]]) -> None:
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(n, d) for n, d in emb)
        if modelo == "MLP":
            dims = [VENTANA * CANALES] + [u] * capas
            self.cuerpo = nn.Sequential(*[nn.Linear(a, b) for a, b in zip(dims, dims[1:])])
            rep = u
        elif modelo == "LSTM":
            self.cuerpo = nn.LSTM(CANALES, u, num_layers=capas, batch_first=True)
            rep = u
        else:
            dims = [CANALES] + [u] * capas
            self.cuerpo = nn.Sequential(*[nn.Conv1d(a, b, KERNEL, padding=KERNEL - 1)  # el relleno no cambia el número de parámetros
                                          for a, b in zip(dims, dims[1:])])
            rep = 2 * u
        self.cabeza = nn.Sequential(nn.Linear(rep + n_cov + sum(d for _, d in emb), OCULTA_CABEZA),
                                    nn.Linear(OCULTA_CABEZA, 1))


def main() -> None:
    c, commit = constantes_lina()
    n_cov = len(c["COVARIABLES"]) + len(c["COVARIABLES_LOG"]) + len(c["CON_INDICADOR"])
    panel = pd.read_parquet(RAIZ / "datos" / "panel_corredores.parquet",
                            columns=["semana_t1", *c["CATEGORICAS"]])
    train = panel[panel["semana_t1"] <= pd.Timestamp(c["FIN_TRAIN"])]
    cardinalidad = {k: int(train[k].astype(str).nunique()) + 1 for k in c["CATEGORICAS"]}
    emb = [(n, dim_embedding(n)) for n in cardinalidad.values()]

    por_modelo = {}
    for modelo in ("MLP", "LSTM", "CNN"):
        filas = []
        for u, capas in itertools.product(UNIDADES, CAPAS[modelo]):
            p = parametros(modelo, u, capas, n_cov, emb)
            real = sum(t.numel() for t in Red(modelo, u, capas, n_cov, emb).parameters())
            assert real == p["total"], (modelo, u, capas, real, p["total"])
            filas.append({"unidades": u, "capas": capas, **p})
        sin_emb = [f["total"] - f["embeddings"] for f in filas]
        por_modelo[modelo] = {"configuraciones": filas,
                              "minimo_sin_embeddings": min(sin_emb), "maximo_sin_embeddings": max(sin_emb)}

    res = {
        "fecha": "2026-11-11",
        "commit_lina": commit,
        "filas_entrenamiento": len(train),
        "n_covariables": n_cov,
        "cardinalidad_con_categoria_nueva": cardinalidad,
        "dim_embedding": {k: dim_embedding(n) for k, n in cardinalidad.items()},
        "oculta_cabeza": OCULTA_CABEZA,
        "kernel_cnn": KERNEL,
        "verificado_con_pytorch": torch.__version__,
        "modelos": por_modelo,
    }
    salida = RAIZ / "literatura" / "parametros_modelos.json"
    salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "modelos"}, ensure_ascii=False, indent=1))
    for m, d in por_modelo.items():
        print(m, d["minimo_sin_embeddings"], d["maximo_sin_embeddings"],
              [(f["unidades"], f["capas"], f["total"]) for f in d["configuraciones"]])


if __name__ == "__main__":
    main()
