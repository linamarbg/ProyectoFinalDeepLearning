"""Sugiere una clasificación inicial de literatura/tamizaje_lina.csv. NO toma decisiones.

Uso:
    python3 literatura/sugerir_tamizaje.py                                # escribe las sugerencias
    python3 literatura/sugerir_tamizaje.py --adoptar --fecha AAAA-MM-DD   # las pasa a las decisiones

`--adoptar` solo funciona si no hay ninguna decisión registrada, y la declaración de lo que implica
está en literatura/protocolo_tamizaje_lina.md.

Aplica reglas fijas sobre título, resumen y tipo de documento, con los criterios I1 a I4 y E1 a E5
de literatura/protocolo_tamizaje_camilo.md y su mismo orden. Solo escribe las columnas
`sugerencia_claude`, `criterio_sugerido`, `motivo_sugerencia` y `en_periodo`. Las columnas de
decisión no se tocan: las llena Lina.

Si se usa como apoyo, hay que declararlo en el informe. Las reglas buscan palabras, así que se
equivocan: la sugerencia solo sirve para ordenar la lectura.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import pandas as pd

from preparar_tamizaje_lina import (ANIO_MAX, ANIO_MIN, COLUMNAS, CONTEOS, IEEE, SALIDA, WOS,
                                    normalizar_titulo)

COLUMNAS_SUGERENCIA = ["sugerencia_claude", "criterio_sugerido", "motivo_sugerencia", "en_periodo"]
COLUMNAS_DECISION = ["decision", "criterio", "nota", "fecha_decision", "nivel_texto_completo",
                     "familias_resumen"]

# Registros que parecieron mal clasificados al leer las muestras. Se deja la decisión de la regla.
SENALADOS = {
    "L0326": "el título habla de fletes, no del precio del producto; posible exclusión",
    "L0746": "pronostica la participación de mercado del arroz; posible inclusión",
    "L0109": "modela existencias de arroz, que el criterio I1 admite; posible inclusión",
}

AGRO = re.compile(
    r"\b(agri\w*|agro\w*|food\w*|vegetable\w*|fruit\w*|crops?|grains?|cereals?|rice|wheat|corn|maize|soy\w*|"
    r"potato\w*|tomato\w*|onions?|garlic|cabbages?|chill?i\w*|peppers?|bananas?|apples?|citrus|oranges?|"
    r"mango\w*|pork|hogs?|pigs?|beef|cattle|livestock|poultry|chickens?|eggs?|milk|dairy|fish\w*|shrimps?|"
    r"aquatic|seafood|sugar\w*|coffee|cocoa|palm oil|oilseeds?|rapeseed|canola|horticultur\w*|perishable\w*|"
    r"tea|wine|tangor)\b")
MERCADO = re.compile(
    r"\b(prices?|pricing|inflation|demands?|sales?|consumption|suppl(?:y|ies)|arrivals?|shipments?|dispatch\w*|"
    r"exports?|imports?|inventor\w*|reserves?|wholesale|retail|futures|production|output)\b")
PRONOSTICO = re.compile(r"\b(forecast\w*|predict\w*|time[- ]series|projections?|outlook)\b")
RED = re.compile(
    r"\b(neural\w*|neuro\w*|anfis|deep[- ]learning|lstm\w*|bilstm\w*|bi-lstm\w*|gru\w*|bigru\w*|rnns?|cnns?|tcns?|"
    r"transformers?|mlps?|anns?|elms?|extreme learning machine\w*|multi-?layer perceptrons?|"
    r"bp network\w*|back-?propagation|informer|autoformer|fedformer|patchtst|timesnet|tft|deepar|"
    r"n-beats|nbeats|autoencoders?|gnns?|graph learning)\b")
APRENDIZAJE_GENERICO = re.compile(r"\b(machine learning|artificial intelligence|\bai\b|data-driven|ensemble\w*)\b")
# Variable que no es de mercado agroalimentario, buscada en el título.
NO_MERCADO = re.compile(
    r"\b(yields?|phenolog\w*|diseases?|pests?|blight|quality|freshness|safety|adulter\w*|contamin\w*|toxin\w*|"
    r"shelf[- ]life|spoil\w*|rainfall|precipitation|weather|temperature|climat\w*|drought\w*|flood\w*|"
    r"evapotranspiration|soils?|irrigation|water|groundwater|energy|electric\w*|power|load|wind|solar|"
    r"photovoltaic|emissions?|carbon|crude|oil price|gold|metals?|stocks?|bitcoin|crypto\w*|health\w*|patient\w*|"
    r"traffic|tourism|housing|nutrient\w*|moisture|greenhouse)\b")
# Tarea que no es pronóstico temporal, buscada en el título.
NO_PRONOSTICO = re.compile(
    r"\b(classif\w*|detect\w*|segment\w*|recogni\w*|identif\w*|optimi[sz]\w*|recommend\w*|sentiment|"
    r"mapping|images?|grading|sorting|scheduling|routing|blockchain|auction\w*)\b")
REVISION = re.compile(
    r"\b(reviews?|survey|overview|bibliometric|state[- ]of[- ]the[- ]art|retract\w*|erratum|corrigendum|"
    r"proceedings|front matter|table of contents|author index|editorial)\b")
# Pronóstico y variable de mercado a menos de 8 palabras, en cualquier orden.
_MERCADO_T = MERCADO.pattern[2:-2]
_PRON_T = r"(?:forecast\w*|predict\w*|projections?)"
PRONOSTICO_DE_MERCADO = re.compile(
    rf"\b{_PRON_T}\W+(?:\w+\W+){{0,7}}?{_MERCADO_T}\b|\b{_MERCADO_T}\W+(?:\w+\W+){{0,7}}?{_PRON_T}\b")


def _limpiar(texto: str) -> str:
    """Pasa a minúsculas y quita «supply chain», que no es una variable de abastecimiento."""
    return re.sub(r"supply[- ]chains?", " ", str(texto).lower())


def _primero(patron: re.Pattern, texto: str) -> str:
    m = patron.search(texto)
    return m.group(0) if m else ""


def clasificar(titulo: str, resumen: str, tipo: str = "", idioma: str = "English") -> tuple[str, str, str]:
    """Sugiere una clasificación para un registro.

    Parameters
    ----------
    titulo, resumen : textos del registro.
    tipo : tipo de documento de la base, si lo trae.
    idioma : idioma del documento, si la base lo trae.

    Returns
    -------
    (sugerencia, criterio, motivo). La sugerencia es `incluir`, `dudoso` o `excluir`.
    """
    t, r = _limpiar(titulo), _limpiar(resumen)
    todo = f"{t} . {r}"

    if re.search(r"review|editorial|retract", tipo.lower()) or REVISION.search(t):
        return "excluir", "E1", f"tipo de documento: {tipo or _primero(REVISION, t)}"
    if idioma and idioma not in ("English", "Spanish"):
        return "excluir", "E2", f"idioma: {idioma}"

    agro_titulo, agro_resumen = bool(AGRO.search(t)), bool(AGRO.search(r))
    mercado_titulo = bool(MERCADO.search(t))
    otra_variable = _primero(NO_MERCADO, t)
    otra_tarea = _primero(NO_PRONOSTICO, t)
    hay_pronostico = bool(PRONOSTICO.search(todo))
    hay_red = bool(RED.search(todo))
    mercado_en_resumen = bool(PRONOSTICO_DE_MERCADO.search(r))
    # Si el título ya pide pronosticar una variable de mercado de un alimento, palabras como
    # «optimized» o «detection» describen el método o una tarea adicional.
    if mercado_titulo and agro_titulo and PRONOSTICO.search(t):
        otra_tarea = ""

    if otra_variable and not (mercado_titulo and agro_titulo):
        return "excluir", "E3", f"título sobre: {otra_variable}"
    if not (agro_titulo or agro_resumen):
        return "excluir", "E3", "sin producto agroalimentario"
    if not (mercado_titulo or mercado_en_resumen):
        if otra_tarea:
            return "excluir", "E4", f"título sobre: {otra_tarea}"
        return "excluir", "E3", "sin variable de mercado pronosticada"
    if otra_tarea and not mercado_titulo:
        return "excluir", "E4", f"título sobre: {otra_tarea}"
    if not hay_pronostico:
        return "excluir", "E4", "sin términos de pronóstico"
    if not hay_red:
        # «Machine learning» no dice si hubo una red: solo el texto completo lo aclara.
        if APRENDIZAJE_GENERICO.search(todo):
            return "dudoso", "", "habla de aprendizaje automático sin nombrar una red"
        return "excluir", "E5", "sin red neuronal en título o resumen"

    variable = _primero(MERCADO, t) or _primero(MERCADO, r)
    if mercado_titulo and agro_titulo and not otra_variable and not otra_tarea and PRONOSTICO.search(t):
        return "incluir", "", f"título con {variable}, producto y pronóstico; red en título o resumen"
    if otra_variable or otra_tarea:
        return "dudoso", "", f"mezcla {variable} con {otra_variable or otra_tarea}"
    if mercado_titulo and agro_titulo:
        return "dudoso", "", f"{variable} y producto en título; pronóstico solo en resumen"
    if mercado_titulo:
        return "dudoso", "", f"{variable} en título; producto solo en resumen"
    return "dudoso", "", f"pronóstico de {variable} solo en resumen"


def _metadatos() -> dict[str, tuple[str, str]]:
    """Devuelve título normalizado -> (tipo de documento, idioma), desde las exportaciones."""
    w = pd.read_csv(WOS, sep="\t", encoding="utf-8-sig", index_col=False, dtype=str, quoting=3)
    i = pd.read_csv(IEEE, dtype=str)
    datos = {normalizar_titulo(t): (str(dt), str(la)) for t, dt, la in zip(w["TI"], w["DT"], w["LA"])}
    for t, doc in zip(i["Document Title"], i["Document Identifier"]):
        datos.setdefault(normalizar_titulo(t), (str(doc), "English"))
    return datos


def sugerir(tabla: pd.DataFrame, metadatos: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Devuelve la tabla con las columnas de sugerencia, sin tocar las demás."""
    salida = tabla.copy()
    filas = []
    for titulo, resumen in zip(tabla["titulo"], tabla["resumen"]):
        tipo, idioma = metadatos.get(normalizar_titulo(titulo), ("", "English"))
        filas.append(clasificar(titulo, resumen, tipo, idioma))
    salida["sugerencia_claude"] = [f[0] for f in filas]
    salida["criterio_sugerido"] = [f[1] for f in filas]
    salida["motivo_sugerencia"] = [f[2] for f in filas]
    anios = pd.to_numeric(salida["anio"], errors="coerce")
    salida["en_periodo"] = anios.between(ANIO_MIN, ANIO_MAX).map({True: "si", False: "no"})
    return salida


def adoptar_sugerencias(tabla: pd.DataFrame, fecha: str) -> pd.DataFrame:
    """Copia cada sugerencia a las columnas de decisión.

    Raises
    ------
    RuntimeError
        Si ya hay alguna decisión registrada, o si falta alguna sugerencia.
    """
    if (tabla["decision"] != "").any():
        raise RuntimeError("Ya hay decisiones registradas: no se sobrescriben.")
    if (tabla["sugerencia_claude"] == "").any():
        raise RuntimeError("Faltan sugerencias: corre primero sin --adoptar.")
    salida = tabla.copy()
    salida["decision"] = salida["sugerencia_claude"]
    salida["criterio"] = salida["criterio_sugerido"]
    salida["nota"] = "Regla adoptada sin lectura individual: " + salida["motivo_sugerencia"]
    salida["fecha_decision"] = fecha
    for registro, texto in SENALADOS.items():
        salida.loc[salida["id_registro"] == registro, "nota"] += f". SEÑALADO: {texto}"
    return salida


def _guardar(tabla: pd.DataFrame) -> None:
    orden = [c for c in COLUMNAS if c not in ("publicacion", "resumen")] + COLUMNAS_SUGERENCIA + ["publicacion", "resumen"]
    temporal = SALIDA.with_suffix(".tmp")
    tabla[orden].to_csv(temporal, index=False, encoding="utf-8")
    os.replace(temporal, SALIDA)


def _actualizar_conteos(tabla: pd.DataFrame, fecha: str) -> dict:
    """Agrega a los conteos de PRISMA el resultado del tamizaje de título y resumen."""
    conteos = json.loads(CONTEOS.read_text(encoding="utf-8"))
    excluidos = tabla[tabla["decision"] == "excluir"]
    en_periodo = tabla[tabla["en_periodo"] == "si"]
    conteos["tamizaje_titulo_resumen"] = {
        "fecha": fecha,
        "metodo": "reglas de literatura/sugerir_tamizaje.py adoptadas sin lectura individual",
        "evaluados": len(tabla),
        **{d: int((tabla["decision"] == d).sum()) for d in ("incluir", "dudoso", "excluir")},
        "excluidos_por_criterio": excluidos["criterio"].value_counts().sort_index().to_dict(),
        "en_periodo_2018_2026": {d: int((en_periodo["decision"] == d).sum()) for d in ("incluir", "dudoso", "excluir")},
    }
    CONTEOS.write_text(json.dumps(conteos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return conteos["tamizaje_titulo_resumen"]


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--adoptar", action="store_true")
    args.add_argument("--fecha")
    a = args.parse_args()
    tabla = pd.read_csv(SALIDA, dtype=str, keep_default_na=False)
    if a.adoptar:
        if not a.fecha:
            raise SystemExit("--adoptar exige --fecha AAAA-MM-DD")
        resultado = adoptar_sugerencias(tabla, a.fecha)
        _guardar(resultado)
        print(json.dumps(_actualizar_conteos(resultado, a.fecha), indent=2, ensure_ascii=False))
        return 0
    resultado = sugerir(tabla, _metadatos())
    if not resultado[COLUMNAS_DECISION].equals(tabla[COLUMNAS_DECISION]):
        raise RuntimeError("Las columnas de decisión cambiaron: no se guarda nada.")
    _guardar(resultado)
    print(resultado.groupby(["sugerencia_claude", "criterio_sugerido"]).size().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
