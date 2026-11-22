"""Robustez, interpretabilidad y ablación del Entregable 2 (preregistro v2, sección 9). No deciden nada.

No consulta 2025. Usa los modelos de la etapa 1 de la corrida definitiva (los pesos de su mejor época,
guardados en `checkpoints/<modelo>_p0_s<semilla>.pt`) y los evalúa en el bloque de parada de esa etapa:
semanas objetivo de 2023-02-20 a 2024-10-21, que esos pesos no vieron al entrenar. El panel se lee sin
2025 (`cargar_panel()` por defecto) y las filas y el transformador son los mismos de la etapa 1.

Análisis, sobre una submuestra fija del bloque de parada:

1. Robustez, tres severidades de dos perturbaciones: ruido gaussiano en las entradas numéricas (σ veces
   el desvío de cada variable) y covariables faltantes (una fracción de valores reemplazada por la
   media de entrenamiento, que tras el escalado es 0).
2. Interpretabilidad por permutación: aumento del MAE al permutar cada covariable, cada categórica y
   cada canal de la ventana. Fidelidad: permutar juntas las 5 más importantes debe dañar más que
   permutar 5 al azar. Estabilidad: correlación de Spearman de las importancias entre semillas.
3. Ablación del mejor modelo en inferencia: permutar juntos cada grupo de entradas (ventana,
   covariables, categóricas). No es una ablación con reentrenamiento; así se declara.

Uso (en Colab, con GPU):
    python src/robustez_interpretabilidad.py --raices "$DIR_DRIVE" "$DIR_DRIVE/definitiva_e2_a" \
        "$DIR_DRIVE/definitiva_e2_b" --salida "$DIR_DRIVE/resultados/robustez_e2"
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from config import CANALES, CATEGORICAS, CON_INDICADOR, COVARIABLES, COVARIABLES_LOG, RAIZ, VENTANA

MODELOS = ["tft", "transformer", "cnn"]
MEJOR = "tft"
SEMILLAS = [1, 2, 3]
SEVERIDADES = {"ruido": (0.1, 0.25, 0.5), "faltantes": (0.1, 0.25, 0.5)}
MUESTRA = 50_000
TOP = 5
AZAR = 5


def nombres_covariables() -> list[str]:
    return list(COVARIABLES_LOG) + list(COVARIABLES) + [f"falta_{c}" for c in CON_INDICADOR]


def submuestra(c, n: int, semilla: int = 0):
    """Las mismas `n` observaciones para todos los modelos y semillas."""
    from ventanas import ConjuntoVentanas
    if len(c) <= n:
        return c
    i = np.sort(np.random.default_rng(semilla).choice(len(c), n, replace=False))
    return ConjuntoVentanas(c.x[i], c.covariables[i], c.categoricas[i], c.y[i], c.fila[i], c.semana_t1[i])


def permutar(c, entradas: list[tuple[str, int]], rng: np.random.Generator):
    """Copia de `c` con las entradas dadas permutadas entre observaciones.

    `entradas` son pares (bloque, columna) con bloque en {"x", "covariables", "categoricas"}.
    """
    x, cov, cat = c.x.copy(), c.covariables.copy(), c.categoricas.copy()
    for bloque, j in entradas:
        orden = rng.permutation(len(c))
        if bloque == "x":
            x[:, :, j] = x[orden, :, j]
        elif bloque == "covariables":
            cov[:, j] = cov[orden, j]
        else:
            cat[:, j] = cat[orden, j]
    return replace(c, x=x, covariables=cov, categoricas=cat)


def perturbar(c, tipo: str, severidad: float, rng: np.random.Generator):
    """Ruido gaussiano en la ventana y las covariables escaladas, o covariables faltantes."""
    x, cov = c.x.copy(), c.covariables.copy()
    n_esc = len(COVARIABLES_LOG) + len(COVARIABLES)   # los indicadores de ausencia no se tocan
    if tipo == "ruido":
        nivel = x[:, :, :1]
        x[:, :, :1] = nivel + severidad * nivel.std() * rng.standard_normal(nivel.shape).astype(np.float32)
        cov[:, :n_esc] += severidad * cov[:, :n_esc].std(axis=0) * rng.standard_normal(
            cov[:, :n_esc].shape).astype(np.float32)
    elif tipo == "faltantes":
        mascara = rng.random(cov[:, :n_esc].shape) < severidad
        cov[:, :n_esc][mascara] = 0.0
    else:
        raise ValueError(tipo)
    return replace(c, x=x, covariables=cov)


def entradas_individuales() -> list[tuple[str, str, int]]:
    """(nombre, bloque, columna) de cada entrada que se permuta por separado."""
    e = [(n, "covariables", j) for j, n in enumerate(nombres_covariables())]
    e += [(n, "categoricas", j) for j, n in enumerate(CATEGORICAS)]
    e += [(f"ventana_{n}", "x", j) for j, n in enumerate(CANALES)]
    return e


def grupos() -> dict[str, list[tuple[str, int]]]:
    return {"ventana": [("x", j) for j in range(len(CANALES))],
            "covariables": [("covariables", j) for j in range(len(nombres_covariables()))],
            "categoricas": [("categoricas", j) for j in range(len(CATEGORICAS))]}


def analizar(mae, c, modelo: str, semilla: int, rng: np.random.Generator) -> list[dict]:
    """Corre los tres análisis con `mae(conjunto) -> float`."""
    base = mae(c)
    filas = [{"modelo": modelo, "semilla": semilla, "analisis": "base", "variable": "", "severidad": 0.0,
              "mae": base, "delta": 0.0}]

    def fila(analisis, variable, severidad, valor):
        filas.append({"modelo": modelo, "semilla": semilla, "analisis": analisis, "variable": variable,
                      "severidad": severidad, "mae": valor, "delta": valor - base})

    for tipo, niveles in SEVERIDADES.items():
        for s in niveles:
            fila(f"robustez_{tipo}", "", s, mae(perturbar(c, tipo, s, rng)))
    imp = {}
    for nombre, bloque, j in entradas_individuales():
        valor = mae(permutar(c, [(bloque, j)], rng))
        imp[nombre] = valor - base
        fila("importancia", nombre, 0.0, valor)
    orden = sorted(imp, key=imp.get, reverse=True)
    por_nombre = {n: (b, j) for n, b, j in entradas_individuales()}
    fila("fidelidad_top", ",".join(orden[:TOP]), 0.0, mae(permutar(c, [por_nombre[n] for n in orden[:TOP]], rng)))
    for k in range(AZAR):
        elegidas = rng.choice(len(orden), TOP, replace=False)
        fila("fidelidad_azar", ",".join(orden[i] for i in elegidas), float(k),
             mae(permutar(c, [por_nombre[orden[i]] for i in elegidas], rng)))
    if modelo == MEJOR:
        for g, entradas in grupos().items():
            fila("ablacion", g, 0.0, mae(permutar(c, entradas, rng)))
    return filas


def estabilidad(r: pd.DataFrame) -> pd.DataFrame:
    """Spearman de las importancias entre cada par de semillas del mismo modelo."""
    from scipy.stats import spearmanr
    imp = r[r["analisis"] == "importancia"].pivot_table(index="variable", columns=["modelo", "semilla"],
                                                       values="delta")
    filas = []
    for modelo in imp.columns.get_level_values(0).unique():
        m = imp[modelo]
        for i, a in enumerate(m.columns):
            for b in m.columns[i + 1:]:
                filas.append({"modelo": modelo, "semilla_a": a, "semilla_b": b,
                              "spearman": spearmanr(m[a], m[b]).statistic})
    return pd.DataFrame(filas)


def buscar_checkpoint(raices: list[Path], corrida: str) -> Path:
    """El checkpoint de la etapa 1: `<raíz>/checkpoints/<corrida>.pt`, no el de `reentrenamiento/`."""
    candidatos = [Path(r) / "checkpoints" / f"{corrida}.pt" for r in raices]
    candidatos = [r for r in candidatos if r.exists()]
    if len(candidatos) != 1:
        raise FileNotFoundError(f"{corrida}: se esperaba un checkpoint de etapa 1 y hay {candidatos}.")
    return candidatos[0]


def fabricas() -> dict:
    from definitiva import ELEGIDA_MLP, TASA_MLP, TASAS_E2, armar
    from piloto import desde_busqueda
    f, _, _ = armar(pd.read_csv(TASAS_E2), pd.read_csv(ELEGIDA_MLP), pd.read_csv(TASA_MLP))
    f1, _ = desde_busqueda(pd.read_csv(RAIZ / "resultados" / "busqueda_elegidas.csv"))
    return {**f1, **f}


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--raices", type=Path, nargs="+", required=True,
                   help="salidas de las definitivas: la del E1 y las dos del E2")
    a.add_argument("--salida", type=Path, required=True)
    a.add_argument("--modelos", nargs="+", default=MODELOS)
    a.add_argument("--semillas", nargs="+", type=int, default=SEMILLAS)
    args = a.parse_args()

    import torch
    from correr import _armar
    from datos import cargar_panel, pliegues_internos
    from entrenamiento import TensoresVentanas, elegir_dispositivo, predecir

    p = cargar_panel()   # sin 2025
    interno_tr, interno_va = pliegues_internos(p["semana_t1"])[-1]
    datos = _armar(p, interno_tr, None, interno_va, VENTANA, 1.0)
    c = submuestra(datos.evaluacion, MUESTRA)
    print(f"Bloque de parada: {len(datos.evaluacion)} filas, {pd.Timestamp(c.semana_t1.min()).date()} a "
          f"{pd.Timestamp(c.semana_t1.max()).date()}; submuestra de {len(c)}.", flush=True)
    dispositivo = elegir_dispositivo()
    fab = fabricas()
    args.salida.mkdir(parents=True, exist_ok=True)
    ruta = args.salida / "robustez_interpretabilidad.csv"
    previas = pd.read_csv(ruta) if ruta.exists() else pd.DataFrame(columns=["modelo", "semilla"])
    hechas = set(zip(previas["modelo"], previas["semilla"]))

    for modelo in args.modelos:
        for semilla in args.semillas:
            if (modelo, semilla) in hechas:
                continue
            corrida = f"{modelo}_p0_s{semilla}"
            guardado = torch.load(buscar_checkpoint(args.raices, corrida), map_location="cpu", weights_only=False)
            red = fab[modelo](datos.dimensiones)
            red.load_state_dict(guardado["estado"]["mejor_pesos"])
            red.to(dispositivo)

            def mae(conjunto):
                pred = predecir(red, TensoresVentanas(conjunto, dispositivo))
                return float(np.abs(conjunto.y - pred).mean())

            filas = analizar(mae, c, modelo, semilla, np.random.default_rng(semilla))
            previas = pd.concat([previas, pd.DataFrame(filas)], ignore_index=True)
            previas.to_csv(ruta, index=False)
            print(f"{corrida}: MAE base {filas[0]['mae']:.5f}", flush=True)
            del red, guardado
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    estabilidad(previas).to_csv(args.salida / "estabilidad_importancias.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
