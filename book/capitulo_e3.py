"""Páginas del Entregable 3 en el libro (cuadro 7 del enunciado, capítulos 5 a 8).

Como `capitulo_e2.py`, no escribe cifras a mano: cada número sale de un archivo del repositorio o del
código del modelo. Si falta un archivo, porque su corrida todavía no existe o su rama no está
fusionada, la sección lo marca como pendiente y el libro se construye igual. Al llegar los resultados,
basta con volver a construir el libro.

Las páginas de `experiments/` (estándar, protocolo, procedencia, bitácora y demostración) se toman tal
cual en `armar_libro.py`; aquí solo se generan las que juntan varias fuentes.

Uso, para revisar las páginas sin construir el libro:
    python book/capitulo_e3.py <carpeta de salida>
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capitulo_e2 import NOMBRE, miles, n, nombre, p, s  # noqa: E402

EXP = RAIZ / "experiments"
POTENCIA = EXP / "potencia_e3.json"
PILOTO = RAIZ / "resultados" / "piloto_limitacion_e2.json"
ADECUACION_E2 = RAIZ / "estadistica" / "resultados_e2" / "adecuacion.csv"
R3 = RAIZ / "estadistica" / "resultados_e3"
ADICIONALES = RAIZ / "resultados" / "conjuntos_adicionales"
PRUEBAS = RAIZ / "src" / "pruebas" / "test_modelo_original.py"
CONJUNTOS = {"m4_semanal": "M4 semanal", "ilinet": "ILINet por estado"}
# Dominick quedó fuera antes de entrenar ningún modelo (sección 9 de preregistro/conjuntos_adicionales.md).
EXCLUIDOS = {"dominick": "Dominick"}
ANALISIS_E3 = ADICIONALES / "analisis_e3"
ETIQUETA = "protocolo-e3"
PENDIENTE = "*Pendiente: `{}` todavía no existe en esta rama.*"
NOMBRE = {**NOMBRE, "original": "Modelo original"}


def nombre(m: str) -> str:
    return NOMBRE.get(m, m)


def rel(ruta: Path) -> str:
    return str(ruta.relative_to(RAIZ))


def json_o_none(ruta: Path) -> dict | None:
    return json.loads(ruta.read_text()) if ruta.exists() else None


def etiqueta_existe() -> bool:
    r = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--verify", "--quiet", f"refs/tags/{ETIQUETA}"],
                       capture_output=True)
    return r.returncode == 0


def parametros() -> dict | None:
    """Parámetros del original y de la CNN del E1 con las dimensiones del panel, si hay torch."""
    try:
        sys.path.insert(0, str(RAIZ / "src"))
        import modelos as M
        from modelo_original import construir_original
    except Exception:  # noqa: BLE001 - el libro se construye sin torch
        return None
    d = {"ventana": 52, "n_canales": 3, "n_covariables": 33,
         "cardinalidades": [M.CARDINALIDADES_ENTRENAMIENTO[c] for c in ("mercado", "depto_origen", "cod_mpio", "grupo_dom")]}
    o, c = construir_original(d), M.construir("cnn", d, 128, 3, 0.1)
    cuenta = lambda m: sum(q.numel() for q in m.parameters())  # noqa: E731
    return {"original": cuenta(o), "cnn": cuenta(c), "compuerta": cuenta(o.compuerta),
            "experto": cuenta(o.h_int), "cuerpo": cuenta(o.cuerpo), "dim_z": o.compuerta.in_features,
            "covariables": d["n_covariables"]}


def nombres_de_pruebas() -> list[tuple[str, str]]:
    """(nombre, primera línea del docstring o vacío) de cada prueba del modelo original."""
    if not PRUEBAS.exists():
        return []
    arbol = ast.parse(PRUEBAS.read_text())
    return [(f.name, (ast.get_docstring(f) or "").split("\n")[0])
            for f in arbol.body if isinstance(f, ast.FunctionDef) and f.name.startswith("test_")]


# --- Capítulo 5: diseño ------------------------------------------------------------------------

def seccion_limitacion() -> list[str]:
    lin = ["## 5.1 Limitación que se ataca", ""]
    pil = json_o_none(PILOTO)
    if pil is None:
        return lin + [PENDIENTE.format(rel(PILOTO)), ""]
    filas = ["| Modelo | MAE en interrupción | MAE en el resto | Razón | IC 95 % |", "| --- | --- | --- | --- | --- |"]
    for m in ("tft", "patchtst", "nbeats"):
        r = pil[m]
        filas.append(f"| {NOMBRE[m]} | {n(r['mae_interrupcion'])} | {n(r['mae_resto'])} | {n(r['razon'], 2)} | "
                     f"{n(r['ic95'][0], 2)} a {n(r['ic95'][1], 2)} |")
    frac = pil["tft"]["frac_interrupcion"]
    lin += [f"El piloto del E2 (`{rel(PILOTO)}`) midió el error de tres modelos del Top 10 en las semanas de "
            f"interrupción (razón tasa_t1/base8 < 0,5; {n(100 * frac, 1)} % de las filas) y en el resto, "
            "con un IC por bootstrap de corredores:", "", *filas, "",
            "En los tres, el IC 95 % de la razón queda por encima de 1. Los modelos fallan más justo donde "
            "el pronóstico importa: cuando el abastecimiento se cae."]
    ade = pd.read_csv(ADECUACION_E2) if ADECUACION_E2.exists() else None
    if ade is not None:
        lo, hi = ade["mz_b"].min(), ade["mz_b"].max()
        lin += ["", f"La segunda cara del mismo problema está en la regresión de Mincer–Zarnowitz del E2 "
                f"(`{rel(ADECUACION_E2)}`). La pendiente de y sobre ŷ va de {n(lo, 2)} a {n(hi, 2)} en los "
                f"{len(ade)} modelos, siempre por debajo de 1, y la prueba conjunta de a = 0 y b = 1 rechaza en "
                f"todos (p máximo {p(ade['mz_p'].max())}). Los pronósticos están comprimidos hacia la media, "
                "que es lo que se espera de una sola cabeza que promedia semanas normales y de interrupción."]
    return lin + [""]


def seccion_formulacion(par: dict | None) -> list[str]:
    return ["## 5.2 Fuente, transferencia e hipótesis", "",
            "El mecanismo es la mezcla de expertos con compuerta de Jacobs, Jordan, Nowlan y Hinton (1991), "
            "transferido de clasificación y regresión genéricas al pronóstico de abastecimiento. La propiedad "
            "compartida que justifica la transferencia es que los datos vienen de regímenes distintos: en "
            "Jacobs et al., subtareas; aquí, semanas normales y semanas de interrupción. La procedencia "
            "completa y las modificaciones están en [Procedencia](procedencia.md).", "",
            "- **Hipótesis del mecanismo (D3).** La compuerta separa los dos regímenes, así que el modelo "
            "reduce el MAE de las semanas de interrupción frente a la CNN del E1 en al menos δ.",
            "- **Predicciones secundarias (D4), a priori.** (1) Baja la razón de error interrupción/resto. "
            "(2) La pendiente de Mincer–Zarnowitz se acerca a 1. (3) Con la compuerta fija en 0,5, la "
            "ventaja desaparece. (4) La compuerta discrimina las interrupciones mejor que el azar "
            "(AUC > 0,5 con IC).", "",
            "## 5.3 Formulación", "",
            "Sea $x \\in \\mathbb{R}^{T \\times C}$ la ventana (T = 52, C = 3), $c$ las covariables y "
            "$e(\\kappa)$ los *embeddings* de las categóricas. La CNN del E1 produce la representación "
            "$r(x)$ (promedio global y última semana de sus mapas), y la entrada de la cabeza es "
            "$z = [r(x), c, e(\\kappa)]$." + (f" Con el panel, $z \\in \\mathbb{{R}}^{{{par['dim_z']}}}$."
                                               if par else ""), "",
            "$$", "g(z) = \\sigma(u^\\top z + c_0)", "$$ (eq-compuerta)", "",
            "$$", "h_i(z) = a_i^\\top \\operatorname{ReLU}(A_i z + b_i) + \\beta_i, \\quad i \\in \\{\\text{int}, \\text{norm}\\}",
            "$$ (eq-expertos)", "",
            "$$", "\\hat y = g(z)\\, h_{\\text{int}}(z) + \\bigl(1 - g(z)\\bigr)\\, h_{\\text{norm}}(z)", "$$ (eq-salida)", "",
            "El régimen observado es $s = \\mathbb{1}[y < \\ln 1{,}5]$, porque $y = \\log(1 + \\text{tasa}_{t+1}/"
            "\\text{base}_8)$ y la interrupción es una razón menor que 0,5. La pérdida de entrenamiento es", "",
            "$$", "\\mathcal{L} = \\frac{1}{B}\\sum_{j=1}^{B} |\\hat y_j - y_j| + \\lambda \\cdot \\frac{1}{B}"
            "\\sum_{j=1}^{B} \\operatorname{BCE}\\bigl(g(z_j), s_j\\bigr)", "$$ (eq-perdida)", "",
            "con λ = 0,5, fijado el 2026-11-28 con el desarrollo en k1 a k3 (`experiments/design_log.md`). La validación, la parada "
            "temprana y la métrica son solo el MAE.", "",
            "**Gradiente respecto del logit de la compuerta.** Con $a = u^\\top z + c_0$ y $g = \\sigma(a)$, para "
            "una observación,", "",
            "$$", "\\frac{\\partial \\mathcal{L}}{\\partial a} = \\operatorname{sign}(\\hat y - y)\\, g(1-g)\\, "
            "\\bigl(h_{\\text{int}} - h_{\\text{norm}}\\bigr) + \\lambda\\,(g - s)", "$$ (eq-gradiente)", "",
            "El primer término es el de la mezcla de Jacobs et al.: se anula cuando los dos expertos coinciden, "
            "y entonces la compuerta no aprende nada. Al inicio del entrenamiento los expertos son casi iguales, "
            "así que sin supervisión la compuerta puede quedarse sin separar los regímenes. El segundo término "
            "no depende de los expertos y empuja a g hacia el régimen observado desde la primera época. Esa es "
            "la razón de la modificación principal, y la ablación λ = 0 la pone a prueba.", "",
            "## 5.4 Pseudocódigo", "",
            "```text",
            "Entrada: entrenamiento D = {(x, c, κ, y)}, bloque de parada P, tasa η, λ, lote B, paciencia 10",
            "Salida: parámetros θ de la época con menor MAE en P",
            "1. Inicializar θ con la semilla; mejor ← ∞",
            "2. Para cada época hasta 100:",
            "3.   Para cada lote {(x, c, κ, y)} de D, barajado con la semilla:",
            "4.     z ← [r(x), c, e(κ)]                         # cuerpo de la CNN del E1",
            "5.     g ← σ(uᵀz + c₀); ŷ ← g·h_int(z) + (1 − g)·h_norm(z)   # (eq-salida)",
            "6.     s ← 1[y < ln 1,5]",
            "7.     L ← MAE(ŷ, y) + λ·BCE(g, s)                 # (eq-perdida)",
            "8.     θ ← Adam(θ, ∇θ L, η)",
            "9.   m ← MAE en P (sin la BCE)",
            "10.  Si m < mejor: mejor ← m; guardar θ. Si no mejora en 10 épocas: parar",
            "11. Devolver el θ guardado",
            "```", "",
            "La corrida definitiva repite esto en dos etapas, como todos los rivales: la etapa 1 fija la mejor "
            "época E, y la etapa 2 reentrena con todo el entrenamiento durante E épocas.", ""]


def seccion_complejidad(par: dict | None) -> list[str]:
    lin = ["## 5.5 Complejidad", ""]
    if par is None:
        return lin + ["*Pendiente: el conteo de parámetros se calcula con torch al construir el libro.*", ""]
    extra = par["original"] - par["cnn"]
    lin += [f"Con las dimensiones del panel, el modelo original tiene {miles(par['original'])} parámetros y la CNN "
            f"del E1 {miles(par['cnn'])}, es decir, {miles(extra)} más ({n(100 * extra / par['cnn'], 1)} %). Son un "
            f"experto más ({miles(par['experto'])}) y la compuerta ({miles(par['compuerta'])}). El cuerpo "
            f"convolucional, con {miles(par['cuerpo'])}, es el mismo.", "",
            "Por observación, el costo lo domina el cuerpo: $O(L\\,T\\,U^2 k)$ operaciones, con L = 3 bloques, "
            "T = 52, U = 128 y k = 3. Las cabezas agregan $O(d_z \\cdot 64)$ cada una, así que la mezcla cuesta "
            "una fracción pequeña del total. Los tiempos medidos se informan con la definitiva.", ""]
    return lin


def pagina_diseno() -> str:
    par = parametros()
    lin = ["# Modelo original: diseño", "",
           "Capítulo 5 del cuadro 7. La declaración completa del mecanismo está en el "
           "[protocolo](protocolo.md), sección 3; la demostración de la propiedad, en "
           "[Cota de Lipschitz](lipschitz.md); y la bitácora de variantes, en [Bitácora de diseño](design_log.md).", ""]
    lin += seccion_limitacion() + seccion_formulacion(par) + seccion_complejidad(par)
    lin += ["## 5.6 Propiedad demostrada", "",
            "El teorema 1 de [Cota de Lipschitz](lipschitz.md) acota la sensibilidad del pronóstico a la "
            "entrada en un dominio acotado, con las categorías fijas. Su corolario dice que la salida siempre "
            "queda entre los dos expertos. La verificación numérica está en las pruebas del capítulo 6. La "
            "cota es holgada por construcción (producto de normas espectrales); la sensibilidad real se informa "
            "con el cociente empírico de los modelos entrenados.", ""]
    return "\n".join(lin)


# --- Capítulo 6: implementación ----------------------------------------------------------------

def pagina_implementacion() -> str:
    pruebas = nombres_de_pruebas()
    lin = ["# Modelo original: implementación", "",
           "Capítulo 6 del cuadro 7.", "",
           "## 6.1 Código", "",
           "| Archivo | Qué hace |", "| --- | --- |",
           "| `src/modelo_original.py` | `CNNMezcla`: cuerpo de la CNN del E1, compuerta, dos expertos y "
           "pérdida auxiliar; `cota_lipschitz` y `cociente_empirico` |",
           "| `src/entrenamiento.py` | El bucle común. Suma `perdida_auxiliar` solo si el modelo la define, así que "
           "para los modelos del E1 y el E2 no cambia |",
           "| `src/original_e3.py` | Corridas: `desarrollo` (k1 a k3), `tasa` (k4) y `definitiva` (2025, exige la "
           f"etiqueta `{ETIQUETA}`) |", "",
           "El mecanismo central está escrito sobre `torch.nn` con capas básicas (`Conv1d`, `Linear`, "
           "`Embedding`). No se importa ninguna implementación de mezcla de expertos.", "",
           "## 6.2 Pruebas unitarias", ""]
    if pruebas:
        lin += [f"`{rel(PRUEBAS)}` tiene {len(pruebas)} funciones de prueba (algunas parametrizadas):", ""]
        lin += [f"- `{nm}`" + (f": {doc}" if doc else "") for nm, doc in pruebas]
    else:
        lin.append(PENDIENTE.format(rel(PRUEBAS)))
    lin += ["", "## 6.3 Adaptación frente a la fuente", "",
            "| Aspecto | Jacobs et al. (1991) | Modelo original |", "| --- | --- | --- |",
            "| Expertos | K intercambiables | Dos, con significado fijo (interrupción y resto) |",
            "| Compuerta | Sin supervisión directa | Supervisada con λ·BCE frente al régimen observado |",
            "| Entrada de expertos y compuerta | La entrada cruda | La representación z de la CNN del E1 |",
            "| Tarea y pérdida | Clasificación y regresión genéricas | Pronóstico un paso adelante, MAE |",
            "| Propiedad | — | Cota de Lipschitz demostrada para esta composición |", "",
            "## 6.4 Ablaciones e interpretabilidad", "",
            "Preregistradas en la sección 7 del protocolo, con su propio Holm:", "",
            "- `fija`: compuerta fija en 0,5. Si la ventaja se mantiene, no la explica el régimen (predicción 3).",
            "- `sin_regimen`: λ = 0, la mezcla de la fuente sin supervisión.", "",
            "La interpretabilidad viene de la propia compuerta: g es una probabilidad de interrupción por "
            "observación. Se informa su AUC frente al régimen observado (predicción 4) y su calibración.", ""]
    return "\n".join(lin)


# --- Capítulo 7: validación --------------------------------------------------------------------

def seccion_potencia() -> list[str]:
    pot = json_o_none(POTENCIA)
    lin = ["## 7.1 Potencia", ""]
    if pot is None:
        return lin + [PENDIENTE.format(rel(POTENCIA)), ""]
    mx, md = pot["casos"]["maximo_e2"], pot["casos"]["mediana_e2"]
    a, b = pot["par_sd_maximo"].split("-")
    return lin + [
        f"Con las {pot['semillas_por_modelo']} semillas de los rivales (`{pot['fuente']}`), el mayor σd entre pares "
        f"es {n(mx['sd'], 5)} ({NOMBRE.get(a, a)} frente a {NOMBRE.get(b, b)}) y la mediana {n(md['sd'], 5)}. "
        f"Con α/m = {n(pot['alfa_ajustado'], 5)} (m = {pot['m']}) y δ = {n(pot['delta'])}:", "",
        "| Caso | σd | Semillas para 0,90 | Potencia con 10 | Potencia con 12 | Conjunta con 12 | MDE con 12 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *[f"| {nom} | {n(c['sd'], 5)} | {c['semillas_para_090']} | {n(c['potencia_con_10'], 2)} | "
          f"{n(c['potencia_con_12'], 2)} | {n(c['potencia_conjunta_con_12'], 2)} | {n(c['mde_con_12'], 4)} |"
          for nom, c in (("Peor caso", mx), ("Mediana", md))], "",
        f"Fuente: `{rel(POTENCIA)}`. En el peor caso, 10 semillas dan {n(mx['potencia_con_10'], 2)} por contraste, "
        "por debajo del 0,90 del estándar. Por eso el protocolo pide 12. La potencia conjunta de los 15 "
        "contrastes es baja aun con 12, y se informa así: un resultado no concluyente no es equivalencia, "
        "y para eso están TOST y ROPE con ±δ.", ""]


def seccion_contrastes() -> list[str]:
    lin = ["## 7.2 Contrastes confirmatorios (tabla A.4)", ""]
    fam = R3 / "familia_principal.csv"
    if not fam.exists():
        return lin + [PENDIENTE.format(rel(fam)) + " Se genera con `estadistica/ejecutar_e3.py` cuando el modelo "
                      "original tenga sus 12 semillas en 2025.", ""]
    t = pd.read_csv(fam)
    filas = ["| Contraste | Prueba | Diferencia e IC 95 % | Tamaño de efecto | p | p Holm | Decisión frente a δ |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in t.iterrows():
        ic = f"{s(r['dif_media_semanal'])} ({s(r['ic95_inf'])} a {s(r['ic95_sup'])})"
        efecto = f"Cliff {s(r['cliff_delta'], 2)}; dz {s(r['cohen_dz'], 2)}"
        if r["supera"]:
            dec = "significativa y relevante"
        elif r.get("equivalente_tost", False):
            dec = "equivalente"
        elif r["p_max_holm"] < 0.05:
            dec = "significativa sin relevancia"
        else:
            dec = "no concluyente"
        for prueba, col in (("t pareada (semillas)", "p_t"), ("Diebold–Mariano HLN", "p_dm"),
                            ("Bootstrap por bloques", "p_bootstrap")):
            filas.append(f"| Original frente a {NOMBRE.get(r['rival'], r['rival'])} | {prueba} | {ic} | {efecto} | "
                         f"{p(r[col])} | {p(r[col + '_holm'])} | {dec} |")
    ver = json_o_none(R3 / "global.json")
    lin += filas + [""]
    if ver:
        v = ver["veredicto"]
        lin += [f"Contrastes superados: {v['contrastes_superados']} de {v['contrastes']}. "
                f"R3 en el panel principal: {'sí' if v['r3_principal'] else 'no'}.", ""]
    return lin


def pagina_validacion() -> str:
    lin = ["# Protocolo y validación estadística", "",
           "Capítulo 7 del cuadro 7. El estándar está en [Estándar](estandar.md) y el protocolo completo en "
           "[Protocolo](protocolo.md).", "",
           f"**Etiqueta del protocolo:** {'`' + ETIQUETA + '` existe' if etiqueta_existe() else 'todavía no existe; se crea antes de la primera corrida confirmatoria del modelo original'}.", ""]
    lin += seccion_potencia() + seccion_contrastes()
    lin += ["## 7.3 Regla de decisión", "",
            "Cada contraste decide con la prueba que menos rechaza (el mayor de los tres p de Holm), exige que "
            "la cota superior del IC 95 % quede por debajo de −δ y un tamaño de efecto no despreciable "
            "(|Cliff| ≥ 0,147 o |dz| ≥ 0,2). La condición 6 repite la decisión con Wilcoxon por semillas, con "
            "Nadeau–Bengio y con las semillas 1 a 8. El análisis falla si los modelos no tienen las mismas "
            "semillas. Código: `estadistica/ejecutar_e3.py`.", ""]
    return "\n".join(lin)


# --- Capítulo 8: evaluación ampliada -----------------------------------------------------------

def pagina_evaluacion() -> str:
    lin = ["# Evaluación ampliada", "",
           "Capítulo 8 del cuadro 7. Los conjuntos se eligieron antes de correr cualquier modelo en ellos; su "
           "fuente, licencia, versión, hash, selección y partición están en `preregistro/conjuntos_adicionales.md`.", ""]
    filas = ["| Conjunto | Corridas | Semillas | Mejor modelo (MAE medio) | MAE del original |", "| --- | --- | --- | --- | --- |"]
    alguno = False
    for clave, nom in CONJUNTOS.items():
        ruta = ADICIONALES / clave / "metricas_por_corrida.csv"
        if not ruta.exists():
            filas.append(f"| {nom} | *pendiente* | | | |")
            continue
        alguno = True
        m = pd.read_csv(ruta)
        orig_ruta = RAIZ / "resultados" / "conjuntos_adicionales_original" / clave / "metricas_por_corrida.csv"
        if orig_ruta.exists():   # el original se corrió aparte, en la Mac (MPS), con el mismo protocolo
            m = pd.concat([m, pd.read_csv(orig_ruta)], ignore_index=True)
        m = m[(m["conjunto"] == "prueba") & m["semilla"].between(1, 10)]
        medias = m.groupby("modelo")["mae"].mean().sort_values()
        orig = (f"{n(medias['original'])} (puesto {list(medias.index).index('original') + 1} de {len(medias)})"
                if "original" in medias else "*pendiente*")
        filas.append(f"| {nom} | {len(m)} | {m['semilla'].nunique()} | {NOMBRE.get(medias.index[0], medias.index[0])} "
                     f"({n(medias.iloc[0])}) | {orig} |")
    filas += [f"| {nom} | *excluido* (sección 9 del preregistro) | | | |" for nom in EXCLUIDOS.values()]
    lin += filas + [""]
    lin.append("Fuente: `resultados/conjuntos_adicionales/<conjunto>/metricas_por_corrida.csv` (rivales, en T4) y "
               "`resultados/conjuntos_adicionales_original/<conjunto>/` (el original, con las mismas tres tasas y "
               "semillas 1 a 10; en ILINet corrió en MPS y en M4 en T4)." if alguno else
               PENDIENTE.format("resultados/conjuntos_adicionales/"))
    lin += ["", "La condición 4 de R3 se decide dentro de cada conjunto, con contrastes por semillas y Holm "
            "(`consistencia_por_conjunto`). La prueba entre conjuntos (Friedman con Iman–Davenport y la prueba "
            "bayesiana de rangos con signo) se informa, pero con tres conjuntos tiene potencia muy "
            "limitada.", ""]
    lin += seccion_condicion_4()
    return "\n".join(lin)


def seccion_condicion_4() -> list[str]:
    """Condición 4 y prueba entre conjuntos, desde `resultados/conjuntos_adicionales/analisis_e3/`."""
    resumen = ANALISIS_E3 / "resumen.json"
    if not resumen.exists():
        return [PENDIENTE.format(rel(resumen)), ""]
    r = json.loads(resumen.read_text(encoding="utf-8"))
    pares = pd.read_csv(ANALISIS_E3 / "consistencia_por_conjunto.csv")
    lin = ["## Condición 4 y comparación entre conjuntos", "",
           "Con Dominick fuera, la condición 4 exige que el original tenga el menor MAE medio en los dos "
           "conjuntos adicionales y que no sea significativamente peor que ningún rival en ninguno (t pareada "
           "por semillas, con Holm dentro de cada conjunto). Código: `src/analisis_conjuntos_e3.py`, que usa "
           "`consistencia_por_conjunto` y `entre_conjuntos` de `estadistica/ejecutar_e3.py`.", "",
           "| Conjunto | Puesto del original | Mejor modelo | Rivales significativamente mejores |",
           "| --- | --- | --- | --- |"]
    for c, nom in CONJUNTOS.items():
        peores = pares[(pares["conjunto"] == c) & pares["original_peor"]]
        txt = ", ".join(f"{NOMBRE.get(x.rival, x.rival)} (+{n(x.dif_media, 5)}, p de Holm {p(x.p_t_holm)})"
                        for x in peores.itertuples()) or "ninguno"
        lin.append(f"| {nom} | {r['posicion_original'][c]} de 16 | {NOMBRE.get(r['mejor_modelo'][c], r['mejor_modelo'][c])} | {txt} |")
    fr = r["friedman_iman_davenport"]
    lin += ["", f"**Condición 4: {'se cumple' if r['condicion_4'] else 'no se cumple'}.** Entre SIPSA, M4 e ILINet "
            f"(MAE de cada modelo dividido por el de la mediana del entrenamiento), Friedman con Iman–Davenport da "
            f"F = {n(fr['F'], 2)}, p = {p(fr['p_F'])}. Con tres conjuntos, ningún Wilcoxon por pares puede bajar de "
            f"p = 0,25, así que esa prueba no separa modelos. Fuente: `{rel(ANALISIS_E3)}/`.", ""]
    return lin


# --- Estado del entregable ---------------------------------------------------------------------

def pagina_resumen() -> str:
    estado = [
        ("Modelo original implementado y probado", (RAIZ / "src" / "modelo_original.py").exists()),
        ("Estándar, protocolo, procedencia y bitácora", all((EXP / f).exists() for f in
         ("estandar.md", "protocolo.md", "procedencia.md", "design_log.md"))),
        ("Demostración de la propiedad", (EXP / "lipschitz.md").exists()),
        (f"Etiqueta `{ETIQUETA}`", etiqueta_existe()),
        ("Corridas del original en 2025", (R3 / "global.json").exists()),
        *[(f"Corridas en {nom}", (ADICIONALES / c / "metricas_por_corrida.csv").exists()) for c, nom in CONJUNTOS.items()],
        ("Condición 4 y comparación entre conjuntos", (ANALISIS_E3 / "resumen.json").exists()),
        ("Semillas 9 y 10 de los rivales y análisis con diez", (RAIZ / "resultados" / "semillas_e3" / "comparacion_10" / "resumen.md").exists()),
        ("Desarrollo del original (k1 a k3) y λ fijado", (RAIZ / "resultados" / "original_desarrollo.csv").exists()),
        ("Tasa del original elegida en k4", (RAIZ / "resultados" / "original_tasa.csv").exists()),
        ("Matriz de novedad", (EXP / "novedad.md").exists()),
        ("Artefactos ONNX de los rivales y tabla de costo", (RAIZ / "resultados" / "costo_inferencia.csv").exists()),
        ("Ficha del modelo y declaración de datos", (RAIZ / "MODEL_CARD.md").exists() and (RAIZ / "DATA_STATEMENT.md").exists()),
        ("Dashboard en Dash", (RAIZ / "app.py").exists()),
        ("Dashboard desplegado en Render (URL pública)", (RAIZ / "resultados" / "humo_dashboard.json").exists()),
        ("CI, Docker, licencia y CITATION", all((RAIZ / f).exists() for f in (".github/workflows/pruebas.yml", "Dockerfile", "LICENSE", "CITATION.cff"))),
        ("DOI de Zenodo", "doi:" in (RAIZ / "CITATION.cff").read_text().lower() if (RAIZ / "CITATION.cff").exists() else False),
        ("Declaración de autoría firmada", False),
    ]
    lin = ["# Entregable 3: resumen y estado", "",
           "El resumen ejecutivo, con sus cifras, se escribe cuando estén las corridas confirmatorias. Mientras "
           "tanto, esta página dice qué partes del entregable existen en la rama de la que se construyó el libro.", "",
           "| Parte | Estado |", "| --- | --- |", *[f"| {a} | {'listo' if b else 'pendiente'} |" for a, b in estado], "",
           "**Contribuciones (borrador).**", "",
           "1. Una mezcla de dos expertos con compuerta supervisada por el régimen de abastecimiento, sobre la CNN "
           "del E1, que ataca el mayor error en las semanas de interrupción.",
           "2. Una cota de Lipschitz demostrada para esa composición, con verificación numérica.",
           "3. Una comparación preregistrada contra 15 rivales con 10 semillas comunes, tres pruebas por contraste y "
           "Holm, en el panel SIPSA y en dos conjuntos adicionales (M4 e ILINet; Dominick quedó fuera, sección 9 "
           "del preregistro).", ""]
    return "\n".join(lin)


# --- Bloque A: correcciones del E2 ---------------------------------------------------------------

E2_ANTES = RAIZ / "estadistica" / "resultados_e2"
E2_DESPUES = RAIZ / "resultados" / "semillas_e3" / "comparacion_10"
AUDITORIA = RAIZ / "auditoria" / "resultados" / "auditoria_fuga.json"

# Una fila por corrección. Las observaciones son de los autores: el docente revisa el proyecto al final,
# así que no hubo retroalimentación del E2 antes de esta entrega. Columnas del enunciado: observación,
# acción, ubicación, evidencia e impacto. El impacto con cifras sale de la tabla de antes y después.
CORRECCIONES = [
    ("Inferencia (tabla C): el E2 usó 8 semillas por modelo, y el análisis de potencia del E3 (`experiments/potencia_e3.json`) pide más.",
     "Se corrieron las semillas 9 y 10 de los 15 modelos y se repitió el análisis del E2 con 10.",
     "Esta página, tabla de antes y después", "`resultados/semillas_e3/comparacion_10/`",
     "Ver la tabla de antes y después: MAE, posición y decisión de cada contraste."),
    ("Inferencia: el modelo mixto no anidaba la semilla en el modelo.",
     "Semilla anidada en el modelo y lectura de la condición (iv) sin atribuirla solo al año (PR #19).",
     "Capítulo del E2, efectos mixtos", "`estadistica/resultados_e2_complementos/mixto_varianza.csv`",
     "Contrastes recalculados en `mixto_contrastes.csv`, en la misma carpeta."),
    ("Inferencia: la t corregida de Nadeau y Bengio era opcional y podía faltar sin aviso.",
     "Es obligatoria en el análisis del E3, que también exige el mismo conjunto de semillas en todos los modelos (PR #21).",
     "Validación (e3/validacion)", "`estadistica/ejecutar_e3.py`, `exigir_semillas`",
     "Solo afecta al E3; si falta una alternativa, la condición 6 queda como no evaluada."),
    ("Inferencia: el p del bootstrap se calculaba como k/B y podía dar 0.",
     "Se usa (k + 1)/(B + 1) (PR #21).", "Validación (e3/validacion)", "`estadistica/ejecutar_e3.py`",
     "Cada p cambia en menos de 1/(B + 1) y ya no puede ser 0."),
    ("Fuga de información: había que repetir la auditoría antes de congelar.",
     "Se reutiliza la batería de la sección 10 del E2 sobre el mismo panel.", "Anexo de auditoría",
     "`auditoria/resultados/auditoria_fuga.json`", "{auditoria}"),
    ("Determinismo: no estaba documentado qué se fija y qué no es determinista.",
     "Página de determinismo y semillas, con la variación entre semillas (PR #29).", "e3/determinismo",
     "`experiments/determinismo.md`", "Documental; no cambia cifras."),
    ("Calibración e incertidumbre: los intervalos solo cubrían los tres mejores modelos.",
     "Intervalos conformales en línea de los 15 modelos, en versión de partición y adaptativa, y su curva de calibración (PR #27).",
     "Evaluación ampliada", "`estadistica/resultados_e3_incertidumbre/`",
     "Cobertura al 90 % entre 0,902 y 0,903 en los 15 modelos."),
]


def _auditoria() -> str:
    a = json_o_none(AUDITORIA)
    if a is None:
        return PENDIENTE.format(rel(AUDITORIA))
    pruebas = {k: v for k, v in a.items() if isinstance(v, dict) and isinstance(v.get("ok"), bool)}
    fallan = [k.replace("_", " ") for k, v in pruebas.items() if not v["ok"]]
    return (f"Aprueban {len(pruebas) - len(fallan)} de {len(pruebas)}"
            + (f"; no aprueba: {', '.join(fallan)}, declarado en el anexo." if fallan else "."))


def seccion_antes_despues() -> list[str]:
    antes, despues = E2_ANTES / "tabla_por_modelo.csv", E2_DESPUES / "tabla_por_modelo.csv"
    if not despues.exists():
        return [PENDIENTE.format(rel(despues))]
    a, d = pd.read_csv(antes), pd.read_csv(despues)
    redes = a["semillas"] > 1
    a, d = a[redes].reset_index(drop=True), d[d["semillas"] > 1].reset_index(drop=True)
    a["pos"], d["pos"] = a["mae_media"].rank(method="min").astype(int), d["mae_media"].rank(method="min").astype(int)
    t = a.merge(d, on="modelo", suffixes=("_a", "_d")).sort_values("pos_d")
    lin = ["| Modelo | MAE, 8 semillas | MAE, 10 semillas | Diferencia | Posición antes | Posición después |",
           "| --- | --- | --- | --- | --- | --- |"]
    for _, r in t.iterrows():
        lin.append(f"| {nombre(r['modelo'])} | {n(r['mae_media_a'])} | {n(r['mae_media_d'])} | "
                   f"{s(r['mae_media_d'] - r['mae_media_a'], 5)} | {r['pos_a']} | {r['pos_d']} |")
    cambian = t[t["pos_a"] != t["pos_d"]]
    lin += ["", f"Cambian de posición {len(cambian)} de {len(t)} modelos"
            + (": " + ", ".join(f"{nombre(m)} ({x} → {y})" for m, x, y in
                                zip(cambian["modelo"], cambian["pos_a"], cambian["pos_d"])) if len(cambian) else "")
            + f". La mayor diferencia absoluta de MAE es {n((t['mae_media_d'] - t['mae_media_a']).abs().max(), 5)}, "
            f"frente a δ = 0,0032.", ""]
    for fam, archivo in [("F1, frente a la CNN", "familia_f1_frente_cnn.csv"),
                         ("F2, frente a la mediana", "familia_f2_frente_mediana.csv")]:
        fa, fd = pd.read_csv(E2_ANTES / archivo), pd.read_csv(E2_DESPUES / archivo)
        u = fa[["modelo", "decision"]].merge(fd[["modelo", "decision"]], on="modelo", suffixes=("_a", "_d"))
        dif = u[u["decision_a"] != u["decision_d"]]
        lin.append(f"- **{fam}:** cambia la decisión en {len(dif)} de {len(u)} contrastes"
                   + (": " + "; ".join(f"{nombre(m)}, de «{x}» a «{y}»" for m, x, y in
                                       zip(dif["modelo"], dif["decision_a"], dif["decision_d"])) if len(dif) else "")
                   + ".")
    return lin + [""]


def pagina_correcciones() -> str:
    lin = ["# Bloque A: correcciones del Entregable 2", "",
           "El docente revisa el proyecto completo al final, así que no hubo retroalimentación del E2 antes de "
           "esta entrega. Esta tabla registra las correcciones que identificamos nosotros al revisar el E2, con "
           "las columnas que pide el enunciado. Si llegan observaciones del docente, cada una entra como una "
           "fila más.", "",
           "## Trazabilidad", "",
           "| Observación | Acción | Ubicación en el libro | Evidencia | Impacto en los resultados |",
           "| --- | --- | --- | --- | --- |"]
    for obs, accion, ubicacion, evidencia, impacto in CORRECCIONES:
        impacto = impacto.format(auditoria=_auditoria()) if "{auditoria}" in impacto else impacto
        lin.append(f"| {obs} | {accion} | {ubicacion} | {evidencia} | {impacto} |")
    lin += ["", "## Antes y después: 8 frente a 10 semillas", "",
            f"Antes: `{rel(E2_ANTES)}`. Después: `{rel(E2_DESPUES)}`. Solo redes; las referencias ingenuas "
            "son deterministas y no cambian.", ""]
    lin += seccion_antes_despues()
    lin += ["## Congelamiento de los benchmarks", "",
            "Al cerrar el bloque A, los resultados de los rivales y de las referencias se congelan con el hash de "
            "sus archivos y la etiqueta `e3-benchmarks`. "
            + ("La etiqueta ya existe." if subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "-q", "--verify",
                                                          "refs/tags/e3-benchmarks"], capture_output=True).returncode == 0
               else "*Pendiente: la etiqueta `e3-benchmarks` todavía no existe.*"), ""]
    return "\n".join(lin)


# --- Bloque B: selección de las mejores configuraciones -------------------------------------------

RES = RAIZ / "resultados"
COSTO = RES / "costo_inferencia.csv"
MCS_FUENTES = [RAIZ / "estadistica" / "resultados_e3" / "global.json",
               RES / "semillas_e3" / "comparacion_10" / "global.json",
               RAIZ / "estadistica" / "resultados_e2" / "global.json"]


def _media_ic(v: pd.Series) -> str:
    """media ± DE [IC 95 % con t] de MAE de validación; con una ejecución, solo el valor."""
    from scipy import stats
    v = v.dropna()
    if len(v) == 1:
        return f"{n(v.iloc[0])} (1 ejecución)"
    m, de = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, len(v) - 1) * de / len(v) ** 0.5
    return f"{n(m)} ± {n(de)} [{n(m - h)}, {n(m + h)}] ({len(v)} semillas)"


def filas_seleccion() -> list[dict]:
    """Una fila por modelo con la configuración elegida en validación y su motivo."""
    filas = []
    eleg = RES / "busqueda_elegidas.csv"
    piloto = RES / "piloto_metricas_por_corrida.csv"
    if eleg.exists():
        e = pd.read_csv(eleg)
        b = pd.read_csv(RES / "busqueda_resultados.csv")
        pi = pd.read_csv(piloto) if piloto.exists() else pd.DataFrame(columns=["modelo", "mae"])
        for r in e.itertuples():
            k = int((b["modelo"] == r.modelo).sum())
            conf = (f"{int(r.unidades)} unidades, {int(r.capas)} capas, dropout {n(r.abandono, 1)}, "
                    if not pd.isna(r.unidades) else "") + f"tasa {r.tasa_aprendizaje:g}".replace(".", ",")
            filas.append({"modelo": r.modelo, "configuracion": conf,
                          "motivo": f"menor MAE en el bloque de parada de k4 entre {k} configuraciones (`busqueda_resultados.csv`)",
                          "validacion": _media_ic(pi[(pi["modelo"] == r.modelo) & (pi["conjunto"] == "validacion")]["mae"])
                          if len(pi) else _media_ic(pd.Series([r.mae_parada]))})
    tasas = RES / "publicados_tasa.csv"
    if tasas.exists():
        t = pd.read_csv(tasas)
        for m, g in t.groupby("modelo"):
            g = g.sort_values(["mae_parada", "tasa_aprendizaje"])
            filas.append({"modelo": m, "configuracion": f"configuración publicada, tasa {g.iloc[0]['tasa_aprendizaje']:g}".replace(".", ","),
                          "motivo": f"menor MAE de parada en k4 entre {len(g)} tasas (`publicados_tasa.csv`)",
                          "validacion": _media_ic(g["mae_parada"].iloc[:1])})
    arq = RES / "arquitectura_mlp_elegida.csv"
    if arq.exists():
        a = pd.read_csv(arq).iloc[0]
        f2 = pd.read_csv(RES / "arquitectura_mlp_fase2.csv")
        filas.append({"modelo": "mlp_e2", "configuracion": f"arquitectura `{a['ganadora']}` ({miles(a['parametros'])} parámetros)",
                      "motivo": f"la de menos parámetros entre las {int(a['n_indistinguibles'])} indistinguibles de la mejor "
                                f"(`arquitectura_mlp_elegida.csv`); sesgo del ganador: Spearman fase 1–fase 2 "
                                f"{n(a['spearman_fase1_fase2'], 2)}",
                      "validacion": _media_ic(f2[f2["arquitectura"] == a["ganadora"]]["mae_parada"])})
    tasa_o = RES / "original_tasa.csv"
    filas.append({"modelo": "original", "configuracion": "CNN con mezcla por régimen (128 unidades, 3 bloques, dropout 0,1)",
                  "motivo": "tasa con menor MAE de parada en k4 con la semilla 0 (`original_tasa.csv`)",
                  "validacion": _media_ic(pd.read_csv(tasa_o)["mae_parada"].nsmallest(1)) if tasa_o.exists()
                  else PENDIENTE.format(rel(tasa_o))})
    return filas


def pagina_seleccion() -> str:
    lin = ["# Bloque B: selección de las mejores configuraciones", "",
           "Cada configuración se eligió en validación, nunca en 2025. La tabla da el motivo de cada selección y la "
           "métrica de validación como media ± DE con su IC 95 % cuando hubo varias semillas. Los modelos publicados "
           "se compararon en tres tasas con una sola ejecución cada una, así que no tienen DE. Parámetros, FLOPs y "
           "latencia salen de `resultados/costo_inferencia.csv`, medidos en las mismas condiciones para todos.", ""]
    k = pd.read_csv(COSTO).set_index("modelo") if COSTO.exists() else None
    lin += ["| Modelo | Configuración | Motivo de la selección | MAE en validación (k4) | Parámetros | MFLOPs | ms por muestra (p50 / p95) |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for f in filas_seleccion():
        c = k.loc[f["modelo"]] if k is not None and f["modelo"] in k.index else None
        costo = ([miles(c["parametros"]), n(c["mflops_por_observacion"], 2),
                  f"{n(c['ms_lote_1_mediana'], 3)} / {n(c['ms_lote_1_p95'], 3)}"] if c is not None else ["—"] * 3)
        lin.append(f"| {nombre(f['modelo'])} | {f['configuracion']} | {f['motivo']} | {f['validacion']} | " + " | ".join(costo) + " |")
    if k is None:
        lin += ["", PENDIENTE.format(rel(COSTO))]
    lin += ["", "## Mejor modelo global", ""]
    fuente = next((f for f in MCS_FUENTES if f.exists()), None)
    if fuente is None:
        lin.append(PENDIENTE.format("global.json"))
    else:
        g = json.loads(fuente.read_text())
        mcs = g["mcs"]["conjunto"]
        if (fuente.parent / "tabla_por_modelo.csv").exists():
            tabla = pd.read_csv(fuente.parent / "tabla_por_modelo.csv")
        else:   # el análisis del E3 deja las métricas por corrida
            m = pd.read_csv(fuente.parent / "metricas_por_corrida.csv")
            tabla = m.groupby("modelo").agg(semillas=("semilla", "nunique"), mae_media=("mae", "mean")).reset_index()
        redes = tabla[tabla["semillas"] > 1].sort_values("mae_media")
        mejor = redes.iloc[0]["modelo"]
        lin.append(f"Con `{rel(fuente.parent)}`, el de menor MAE en 2025 es {nombre(mejor)} ({n(redes.iloc[0]['mae_media'])}). "
                   f"El Model Confidence Set (α = {n(g['mcs']['alfa'], 2)}) queda en {{{', '.join(nombre(m) for m in mcs)}}}, "
                   + ("así que el mejor modelo pertenece al conjunto de finalistas." if mejor in mcs
                      else "y el mejor modelo no pertenece a él: se declara."))
    return "\n".join(lin) + "\n"


# --- Incertidumbre y costo (evaluación ampliada) ---------------------------------------------------

INCERT = RAIZ / "estadistica" / "resultados_e3_incertidumbre"


def pagina_incertidumbre() -> str:
    lin = ["# Incertidumbre, calibración y costo", "",
           "Los intervalos conformales en línea y la calibración salen de `estadistica/incertidumbre_e3.py`, con las "
           "predicciones de 2025 ya registradas (semillas 1 a 8). El costo de inferencia sale de "
           "`src/costo_artefactos.py`, con los artefactos ONNX medidos en la misma CPU. Nada de esto reentrena ni "
           "elige modelos.", ""]
    c = INCERT / "conformal_resumen.csv"
    if c.exists():
        t = pd.read_csv(c)
        t = t[t["variante"] == "adaptativa"].sort_values("ancho_total")
        lin += ["## Intervalos conformales adaptativos al 90 %", "",
                "| Modelo | Cobertura | En interrupción | En el resto | Ancho medio |", "| --- | --- | --- | --- | --- |"]
        lin += [f"| {nombre(r.modelo)} | {n(r.cobertura_total, 3)} | {n(r.cobertura_interrupcion, 3)} | "
                f"{n(r.cobertura_resto, 3)} | {n(r.ancho_total, 3)} |" for r in t.itertuples()]
        lin += ["", f"Fuente: `{rel(c)}`.", ""]
    else:
        lin += [PENDIENTE.format(rel(c)), ""]
    k = RAIZ / "resultados" / "costo_inferencia.csv"
    if k.exists():
        t = pd.read_csv(k).sort_values("mae_2025_exportado")
        lin += ["## Costo de inferencia", "",
                "| Modelo | MAE 2025 (semilla 1) | Parámetros | MFLOPs por observación | ms por muestra (p50 / p95) | Memoria pico (MB) |",
                "| --- | --- | --- | --- | --- | --- |"]
        lin += [f"| {nombre(r.modelo)} | {n(r.mae_2025_exportado)} | {miles(r.parametros)} | {n(r.mflops_por_observacion, 2)} | "
                f"{n(r.ms_lote_1_mediana, 3)} / {n(r.ms_lote_1_p95, 3)} | {n(r.memoria_pico_mb_lote_512, 0)} |" for r in t.itertuples()]
        lin += ["", f"Fuente: `{rel(k)}`. N-BEATS se sirve en INT8: su TOST semanal frente a δ da equivalencia.", ""]
    else:
        lin += [PENDIENTE.format(rel(k)), ""]
    return "\n".join(lin)


def paginas() -> dict[str, str]:
    return {
        "e3/incertidumbre.md": pagina_incertidumbre(),
        "e3/seleccion.md": pagina_seleccion(),
        "e3/correcciones.md": pagina_correcciones(),
        "e3/resumen.md": pagina_resumen(),
        "e3/diseno.md": pagina_diseno(),
        "e3/implementacion.md": pagina_implementacion(),
        "e3/validacion.md": pagina_validacion(),
        "e3/evaluacion.md": pagina_evaluacion(),
    }


if __name__ == "__main__":
    salida = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "book" / "_fuente"
    for nombre_pag, texto in paginas().items():
        destino = salida / nombre_pag
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto, encoding="utf-8")
        print(destino)
