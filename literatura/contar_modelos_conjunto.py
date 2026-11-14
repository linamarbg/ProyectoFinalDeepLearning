"""Extrae los modelos de los estudios que faltaban y cuenta las familias en el conjunto final.

Uso:
    python3 literatura/contar_modelos_conjunto.py --extraccion-camilo extraccion_texto_completo.csv --scopus scopus_S1.csv \
        --texto-completo-camilo texto_completo_adicional_camilo.csv

Los estudios incluidos en `tamizaje_conjunto.csv` que no están en la extracción de Camilo se procesan
con el método de su protocolo. El nivel sale de cuántas familias nombran el título, el resumen y las
palabras clave: A, dos o más; B, una; C, ninguna. Los textos completos leídos están en `TEXTO_COMPLETO`.

El 2026-11-08 el detector de Camilo no estaba publicado, así que `FAMILIAS` lo reescribe. El resultado
incluye la coincidencia con sus extracciones hechas desde el resumen, que produjo una herramienta de
IA: es la coincidencia entre dos detectores automáticos. Los textos de los artículos no se guardan.

`--texto-completo-camilo` aplica los textos completos que la herramienta de Camilo obtuvo después,
para estudios que estaban extraídos desde el resumen. Esas filas reemplazan a las de su extracción o
a las de `extraccion_lina.csv` solo en el conteo; los dos archivos de extracción no cambian.

El resultado también dice qué familias añadirían los estudios fuera de 2018-2026 si no hubiera filtro
de años, para comprobar que el filtro no cambia las tres más usadas.

Escribe `extraccion_lina.csv` y `conteo_modelos_conjunto.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from consolidar_tamizaje import FUERA
from preparar_tamizaje_lina import normalizar_titulo

CARPETA = Path(__file__).resolve().parent
REGISTROS = CARPETA / "registros"

FAMILIAS = {
    "LSTM": r"\blstms?\b|long[- ]?short[- ]?term[- ]?memory|\blstnet\b|\bbilstm|\bbi-lstm|\bconvlstm|\bstacked lstm",
    "MLP/ANN": r"\bmlps?\b|multi-?layer perceptron|\banns?\b|artificial neural net|feed-?forward neural|\bbpnn\b|\bbp neural"
               r"|back-?propagation neural|\bbp network|\bfnn\b|\bdnn\b|deep neural net",
    "CNN": r"\bcnns?\b|convolutional neural|\bresnet|\bconvnet",
    "Transformer": r"transformers?\b|\binformer\b|\bautoformer\b|\bpatchtst\b|\bitransformer|\bbert\b",
    "GRU": r"\bgrus?\b|gated recurrent|\bbigru",
    "RNN simple/Elman": r"\brnns?\b|recurrent neural|\belman\b",
    "TDNN/NAR": r"\btdnn\b|time[- ]delay(ed)? neural|\bnarx?\b|\bnnar\b|nonlinear autoregressive neural|non-linear autoregressive",
    "TCN": r"\btcns?\b|temporal convolution",
    "ELM": r"\belms?\b|extreme learning machine",
    "RBF": r"\brbfn?\b|radial basis",
    "N-BEATS/N-HiTS": r"n-?beats|n-?hits|\bnlinear\b|\bdlinear\b",
    "GNN": r"\bgnns?\b|graph neural|\bgcn\b|graph convolution|\bgat\b|graphsage|graph attention",
    "Autoencoder/GAN": r"autoencoder|\bgans?\b|generative adversarial|\bvae\b",
    "ANFIS": r"\banfis\b|neuro-?fuzzy",
    "Reservorio": r"reservoir comput|echo state",
    "DeepAR": r"\bdeepar\b",
    "DBN": r"\bdbn\b|deep belief",
}

# Leídos en la página del artículo el 2026-11-08; solo se registran estos campos.
TEXTO_COMPLETO = {
    "L0724": {"familias": "CNN;GNN", "referencias_no_neuronales": "", "metricas": "MAE;RMSE;R2",
              "frecuencia": "diaria", "horizonte": "varios pasos", "usa_ingenua": "no", "acceso": "leído en arXiv (ar5iv)"},
    "L0440": {"familias": "MLP/ANN", "referencias_no_neuronales": "ARIMA/SARIMA;GARCH;SVR/SVM;Random Forest",
              "metricas": "MAE;RMSE;MAPE", "frecuencia": "diaria", "horizonte": "", "usa_ingenua": "no", "acceso": "leído en MDPI"},
}
SIN_ACCESO = {
    "L0511": "Oxford respondió con una verificación de seguridad",
    "L0328": "el proxy no abrió la página de Emerald",
    "L0029": "el DOI no resuelve",
    "L0286": "solo hay PDF; no se descargó",
}
IEEE = "no se intentó: IEEE respondió con un control antibots en la primera prueba"


def familias_en(texto: str) -> list[str]:
    """Devuelve las familias de redes nombradas en el texto, en el orden de `FAMILIAS`."""
    t = texto.lower()
    return [k for k, patron in FAMILIAS.items() if re.search(patron, t)]


def nivel(n_familias: int) -> str:
    return "A" if n_familias >= 2 else ("B" if n_familias == 1 else "C")


def palabras_clave() -> dict[str, str]:
    """Devuelve título normalizado -> palabras clave, desde las exportaciones de WoS e IEEE Xplore."""
    w = pd.read_csv(REGISTROS / "wos_2026-11-07_W1.txt", sep="\t", dtype=str, keep_default_na=False,
                    encoding="utf-8-sig", index_col=False, quoting=3)
    i = pd.read_csv(REGISTROS / "ieee_2026-11-07_I1.csv", dtype=str, keep_default_na=False)
    salida = {normalizar_titulo(t): f"{a} {b}" for t, a, b in zip(w["TI"], w["DE"], w["ID"])}
    for t, a, b in zip(i["Document Title"], i["Author Keywords"], i["IEEE Terms"]):
        clave = normalizar_titulo(t)
        salida[clave] = f"{salida.get(clave, '')} {a} {b}".strip()
    return salida


def extraer(faltan: pd.DataFrame, lina: pd.DataFrame, claves: dict[str, str]) -> pd.DataFrame:
    """Devuelve una fila por estudio faltante, con las columnas de la extracción de Camilo más `acceso`."""
    resumenes = lina.set_index("id_registro")["resumen"]
    filas = []
    for r in faltan.itertuples():
        texto = f"{r.titulo} {resumenes[r.id_lina]} {claves.get(normalizar_titulo(r.titulo), '')}"
        hallado = familias_en(texto)
        nv = nivel(len(hallado))
        fila = {"id_registro": r.id_lina, "nivel": nv, "fuente_extraccion": "resumen", "familias": ";".join(hallado),
                "referencias_no_neuronales": "", "metricas": "", "frecuencia": "", "horizonte": "", "usa_ingenua": "", "acceso": ""}
        if r.id_lina in TEXTO_COMPLETO:
            fila.update(TEXTO_COMPLETO[r.id_lina], fuente_extraccion="texto completo")
        elif nv != "B":
            fila["acceso"] = SIN_ACCESO.get(r.id_lina, IEEE)
        filas.append(fila)
    return pd.DataFrame(filas)


def calibrar(extraccion_camilo: pd.DataFrame, titulos: pd.Series, scopus: pd.DataFrame) -> dict:
    """Compara el detector con las extracciones de Camilo hechas desde el resumen."""
    textos = {normalizar_titulo(a): " ".join(x) for a, *x in
              zip(scopus["Title"], scopus["Title"], scopus["Abstract"], scopus["Author Keywords"], scopus["Index Keywords"])}
    base = extraccion_camilo[extraccion_camilo["fuente_extraccion"] == "resumen"]
    tp = fp = fn = n = nivel_igual = 0
    for r in base.itertuples():
        texto = textos.get(normalizar_titulo(titulos[r.id_registro]))
        if texto is None:
            continue
        camilo, propio = {f for f in r.familias.split(";") if f}, set(familias_en(texto))
        n += 1
        tp, fp, fn = tp + len(camilo & propio), fp + len(propio - camilo), fn + len(camilo - propio)
        nivel_igual += nivel(len(propio)) == r.nivel
    return {"estudios": n, "coinciden": tp, "solo_detector": fp, "solo_camilo": fn,
            "precision": round(tp / (tp + fp), 4), "exhaustividad": round(tp / (tp + fn), 4),
            "nivel_igual": round(nivel_igual / n, 4)}


def _frecuencia(columna: pd.Series) -> dict[str, int]:
    return dict(Counter(f for celda in columna for f in celda.split(";") if f).most_common())


def contar(e: pd.DataFrame) -> dict:
    """Cuenta las familias con los tres cortes de sensibilidad del protocolo."""
    completos = e[e["fuente_extraccion"] == "texto completo"]
    cortes = {"todos": e, "nivel_A": e[e["nivel"] == "A"], "texto_completo": completos}
    salida = {"estudios": len(e), "fuente_extraccion": e["fuente_extraccion"].value_counts().to_dict(),
              "niveles": e["nivel"].value_counts().to_dict(), "sin_familia_identificada": int((e["familias"] == "").sum())}
    for nombre, tabla in cortes.items():
        conteo = _frecuencia(tabla["familias"])
        salida[f"familias_{nombre}"] = {"n": len(tabla), **conteo}
        salida[f"top3_{nombre}"] = list(conteo)[:3]
    salida["texto_completo"] = {"n": len(completos), "referencias_no_neuronales": _frecuencia(completos["referencias_no_neuronales"]),
                                "metricas": _frecuencia(completos["metricas"]), "frecuencia": _frecuencia(completos["frecuencia"]),
                                "usa_ingenua": _frecuencia(completos["usa_ingenua"])}
    return salida


def sensibilidad_sin_filtro(conjunto: pd.DataFrame, lina: pd.DataFrame, camilo: pd.DataFrame,
                            claves: dict[str, str], en_periodo: dict[str, int]) -> dict:
    """Cuenta las familias que añadirían los estudios fuera de 2018-2026 si no hubiera filtro de años.

    Un estudio entra si lo incluyen los dos tamizajes o el único que lo tiene. Los que incluye solo
    uno de los dos que lo evaluaron no tienen fallo, así que se cuentan aparte, como cota superior.
    `en_periodo` es el conteo de familias del conjunto filtrado, con su `n`.
    """
    fuera = conjunto[conjunto["como_se_decidio"] == FUERA]
    decision, resumenes = lina.set_index("id_registro")["decision"], lina.set_index("id_registro")["resumen"]
    de_camilo = camilo.set_index("id_registro")["familias"]
    conteos, estudios = {"sin_disputa": Counter(), "en_disputa": Counter()}, Counter()
    for r in fuera.itertuples():
        pasa_lina, pasa_camilo = decision.get(r.id_lina) == "incluir", r.id_camilo in de_camilo.index
        if not (pasa_lina or pasa_camilo):
            continue
        if pasa_camilo:
            familias = [f for f in de_camilo[r.id_camilo].split(";") if f]
        else:
            familias = familias_en(f"{r.titulo} {resumenes[r.id_lina]} {claves.get(normalizar_titulo(r.titulo), '')}")
        grupo = "en_disputa" if r.id_lina and r.id_camilo and pasa_lina != pasa_camilo else "sin_disputa"
        conteos[grupo].update(familias)
        estudios[grupo] += 1

    def total(*grupos: str) -> dict:
        suma = Counter({k: v for k, v in en_periodo.items() if k != "n"})
        for g in grupos:
            suma.update(conteos[g])
        return {"n": en_periodo["n"] + sum(estudios[g] for g in grupos), **dict(suma.most_common())}

    sin_filtro, con_disputa = total("sin_disputa"), total("sin_disputa", "en_disputa")
    return {"registros_fuera_de_2018_2026": len(fuera),
            "incluidos_sin_disputa": estudios["sin_disputa"], "incluidos_por_un_solo_tamizaje_sin_fallo": estudios["en_disputa"],
            "familias_que_añaden_los_incluidos_sin_disputa": dict(conteos["sin_disputa"].most_common()),
            "familias_todos_sin_filtro": sin_filtro, "top3_sin_filtro": list(sin_filtro)[1:4],
            "familias_todos_sin_filtro_con_los_disputados": con_disputa, "top3_sin_filtro_con_los_disputados": list(con_disputa)[1:4]}


CAMPOS_EXTRAIDOS = ["fuente_extraccion", "familias", "referencias_no_neuronales", "metricas", "frecuencia",
                    "horizonte", "usa_ingenua"]


def aplicar_textos_adicionales(de_camilo: pd.DataFrame, propia: pd.DataFrame,
                               adicional: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Reemplaza la extracción desde el resumen por la del texto completo en los estudios de `adicional`.

    Cada fila reemplaza la de la extracción de Camilo, por `id_camilo`, o si el estudio no está en ella,
    la de `propia`, por `id_lina`. Solo se aplican las filas leídas en texto completo.

    Raises
    ------
    ValueError
        Si un estudio no está entre los incluidos o ya estaba extraído en texto completo.
    """
    de_camilo, propia = de_camilo.copy(), propia.copy()
    aplicados = []
    for r in adicional[adicional["fuente_extraccion"] == "texto completo"].itertuples():
        tabla, fila = de_camilo, de_camilo["id_registro"] == r.id_camilo
        if not r.id_camilo or not fila.any():
            tabla, fila = propia, propia["id_registro"] == r.id_lina
        if fila.sum() != 1:
            raise ValueError(f"{r.id_lina} no está entre los estudios incluidos.")
        if (tabla.loc[fila, "fuente_extraccion"] == "texto completo").any():
            raise ValueError(f"{r.id_lina} ya estaba extraído en texto completo.")
        tabla.loc[fila, CAMPOS_EXTRAIDOS] = [getattr(r, c) for c in CAMPOS_EXTRAIDOS]
        aplicados.append(r.id_lina)
    return de_camilo, propia, aplicados


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--extraccion-camilo", required=True)
    args.add_argument("--scopus", required=True)
    args.add_argument("--texto-completo-camilo", help="textos completos adicionales de Camilo")
    a = args.parse_args()

    leer = lambda ruta: pd.read_csv(ruta, dtype=str, keep_default_na=False)
    conjunto, lina = leer(CARPETA / "tamizaje_conjunto.csv"), leer(CARPETA / "tamizaje_lina.csv")
    camilo, scopus = leer(a.extraccion_camilo), leer(a.scopus)
    incluidos = conjunto[conjunto["decision"] == "incluir"]
    de_camilo = camilo[camilo["id_registro"].isin(incluidos["id_camilo"])]
    faltan = incluidos[~incluidos["id_camilo"].isin(de_camilo["id_registro"])]

    claves = palabras_clave()
    propia = extraer(faltan, lina, claves)
    propia.sort_values("id_registro").to_csv(CARPETA / "extraccion_lina.csv", index=False, encoding="utf-8")
    columnas = list(camilo.columns)
    if len(de_camilo) + len(propia) != len(incluidos):
        raise RuntimeError("La extracción no cubre todos los estudios incluidos.")

    aplicados = []
    if a.texto_completo_camilo:
        de_camilo, propia, aplicados = aplicar_textos_adicionales(de_camilo, propia, leer(a.texto_completo_camilo))

    titulos = conjunto.set_index("id_camilo")["titulo"]
    conteo = contar(pd.concat([de_camilo[columnas], propia[columnas]], ignore_index=True))
    resumen = {"estudios_de_la_extraccion_de_camilo": len(de_camilo), "estudios_extraidos_aqui": len(propia),
               "textos_completos_adicionales_de_camilo": aplicados,
               **conteo,
               "solo_extraccion_de_camilo": {k: v for k, v in contar(de_camilo).items() if k.startswith(("familias_todos", "top3_todos"))},
               "solo_estudios_extraidos_aqui": {k: v for k, v in contar(propia).items() if k.startswith(("familias_todos", "top3_todos"))},
               "acceso_a_texto_completo_en_niveles_A_y_C": propia.loc[propia["nivel"] != "B", "acceso"].value_counts().to_dict(),
               "calibracion_del_detector": calibrar(camilo, titulos, scopus),
               "sensibilidad_sin_filtro_de_años": sensibilidad_sin_filtro(conjunto, lina, camilo, claves, conteo["familias_todos"])}
    (CARPETA / "conteo_modelos_conjunto.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
