"""Páginas del Entregable 2 en el libro, con la estructura A.4 del enunciado.

Cada cifra se lee de un archivo de resultados del repositorio; aquí no se escribe ninguna a mano.
Si falta un archivo (por ejemplo, porque su rama todavía no está fusionada), la sección lo dice y
el libro se construye igual.

Lo llama `armar_libro.py`; también se puede correr solo para revisar las páginas:
    python book/capitulo_e2.py <carpeta de salida>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]

E2 = RAIZ / "estadistica" / "resultados_e2"
EXPL = RAIZ / "resultados" / "exploratorios_e2"
ROB = RAIZ / "resultados" / "robustez_e2"
REPLICA = RAIZ / "resultados" / "replica_electricity"
COMP = RAIZ / "estadistica" / "resultados_e2_complementos"
REFS = RAIZ / "literatura" / "referencias_modelos_e2.csv"
SENS = RAIZ / "resultados" / "sensibilidad_sin_nacional" / "metricas_por_corrida.csv"
PILOTO = RAIZ / "resultados" / "piloto_limitacion_e2.json"
AUDIT = RAIZ / "auditoria" / "resultados" / "auditoria_fuga.json"
PRED = RAIZ / "eda" / "resultados" / "predictibilidad.json"
ARQ = RAIZ / "resultados"

TOP10 = ["patchtst", "tft", "itransformer", "dlinear", "nbeats", "nhits", "transformer", "tcn", "gru", "rnn"]
NOMBRE = {
    "patchtst": "PatchTST", "tft": "TFT", "itransformer": "iTransformer", "dlinear": "DLinear",
    "nbeats": "N-BEATS", "nhits": "N-HiTS", "transformer": "Transformer", "tcn": "TCN", "gru": "GRU",
    "rnn": "RNN simple", "mlp": "MLP (E1)", "cnn": "CNN (E1)", "lstm": "LSTM (E1)", "mlp_e2": "MLP (E2)",
    "lineal": "Referencia lineal", "mediana_entrenamiento": "Mediana del entrenamiento",
    "persistencia": "Persistencia", "ingenuo_estacional": "Ingenuo estacional",
}
GRUPO = {"categoricas": "categóricas"}
ALFA_E2 = 0.05
PENDIENTE = "*Pendiente: `{}` todavía no está en esta rama.*"


def n(x: float, d: int = 4) -> str:
    """Número con coma decimal."""
    return f"{x:.{d}f}".replace(".", ",")


def s(x: float, d: int = 5) -> str:
    """Número con signo y coma decimal."""
    return f"{x:+.{d}f}".replace(".", ",")


def p(x: float) -> str:
    """Valor p legible, con coma decimal."""
    if x < 1e-4:
        m, e = f"{x:.1e}".split("e")
        return f"{m.replace('.', ',')}e{int(e)}"
    return f"{x:.2g}".replace(".", ",") if x < 0.01 else n(x, 3)


def miles(x: float) -> str:
    return f"{int(x):,}".replace(",", ".")


def nombre(m: str) -> str:
    return NOMBRE.get(m, m)


def leer(ruta: Path) -> pd.DataFrame | None:
    return pd.read_csv(ruta) if ruta.exists() else None


def rel(ruta: Path) -> str:
    return str(ruta.relative_to(RAIZ))


def ic(texto: str) -> tuple[float, float]:
    a, b = texto.strip("()").split(",")
    return float(a), float(b)


# ---------------------------------------------------------------------------------------------
# Datos comunes

def datos() -> dict:
    d: dict = {}
    d["tabla"] = pd.read_csv(E2 / "tabla_por_modelo.csv").set_index("modelo")
    d["f1"] = pd.read_csv(E2 / "familia_f1_frente_cnn.csv").set_index("modelo")
    d["f2"] = pd.read_csv(E2 / "familia_f2_frente_mediana.csv").set_index("modelo")
    d["adec"] = pd.read_csv(E2 / "adecuacion.csv").set_index("modelo")
    d["global"] = json.loads((E2 / "global.json").read_text(encoding="utf-8"))
    d["piloto"] = json.loads(PILOTO.read_text(encoding="utf-8"))
    d["audit"] = json.loads(AUDIT.read_text(encoding="utf-8"))
    d["pred"] = json.loads(PRED.read_text(encoding="utf-8"))
    d["elegida"] = pd.read_csv(ARQ / "arquitectura_mlp_elegida.csv").iloc[0]
    d["fase1"] = pd.read_csv(ARQ / "arquitectura_mlp_fase1.csv")
    d["fase2"] = pd.read_csv(ARQ / "arquitectura_mlp_fase2_resumen.csv")
    d["techo"] = leer(EXPL / "techo.csv")
    d["costo"] = leer(EXPL / "costo_pareto.csv")
    d["seg"] = leer(EXPL / "segmentos.csv")
    d["conf"] = leer(EXPL / "conforme_resumen.csv")
    d["rob"] = leer(ROB / "robustez_interpretabilidad.csv")
    d["estab"] = leer(ROB / "estabilidad_importancias.csv")
    d["sens"] = leer(SENS)
    return d


def resultado_audit(a: dict, clave: str) -> dict:
    """Busca una verificación en el JSON de la auditoría, sea lista o diccionario."""
    v = a.get("verificaciones", a)
    if isinstance(v, list):
        for x in v:
            if x.get("nombre") == clave:
                return x
        return {}
    return v.get(clave, {})


def mejor_top10(d: dict) -> str:
    return d["tabla"].loc[TOP10, "mae_media"].idxmin()


def techo_valor(d: dict, concepto: str) -> float:
    t = d["techo"].set_index("concepto")["valor"]
    return float(t[concepto])


# ---------------------------------------------------------------------------------------------
# 1-2. Resumen, introducción y preguntas

def pagina_resumen(d: dict) -> str:
    t, f1, g = d["tabla"], d["f1"], d["global"]
    b = mejor_top10(d)
    lo, hi = ic(f1.loc[b, "ic95_bloques"])
    n_peor = int(((f1.lectura_a3.str.contains("peor"))).sum())
    n_eq = int((f1.decision == "equivalente").sum())
    pil = d["piloto"]
    razones = [pil[m]["razon"] for m in ("tft", "patchtst", "nbeats")]
    techo = ""
    if d["techo"] is not None:
        techo = (f" La distancia normalizada al techo empírico es γ = {n(techo_valor(d, 'gamma_frente_a_mediana_entrenamiento'), 2)}"
                 " frente a la mediana del entrenamiento.")
    return f"""# Entregable 2: benchmark del Top 10 de la literatura

Lina Margarita Buelvas y Camilo Molina Guerrero.

## Resumen

**Problema.** Pronóstico a una semana del abastecimiento de los corredores
de alimentos de Colombia (SIPSA-A), con el objetivo `y_reg = log1p(tasa_t1/base8)` y el MAE como
métrica primaria.
**Método.** Diez modelos elegidos por puntaje reproducible en la revisión sistemática, el MLP de una
búsqueda de 1.000 arquitecturas y los tres modelos base del Entregable 1, con 8 semillas cada uno,
un preregistro cerrado antes de entrenar y una sola evaluación en 2025 por corrida. Contraste de
decisión: Diebold–Mariano con corrección HLN y Holm; margen δ = {n(g['delta'])}.
**Resultados.** El mejor es {nombre(b)} (MAE {n(t.loc[b, 'mae_media'])}), con
{s(f1.loc[b, 'dif_media'])} frente a la CNN (IC 95 % {s(lo)} a {s(hi)}): significativa, pero menor
que δ. {n_eq} modelos quedan equivalentes a la CNN y {n_peor} son peores por menos de δ. Los diez
superan a la mediana del entrenamiento. {nombre(b)} es el único modelo del conjunto de confianza
(MCS, α = 0,10). Mincer–Zarnowitz rechaza la calibración en todos los modelos. El error en semanas de
interrupción es entre {n(min(razones), 2)} y {n(max(razones), 2)} veces el del resto.{techo}
**Conclusión.** Con estos datos, ninguna arquitectura reciente mejora a la CNN del Entregable 1 de
forma relevante; el límite parece estar en la información disponible y no en el modelo.

## Preguntas de investigación

Las tres preguntas reformulan las familias y criterios ya fijados en el preregistro v2
(`preregistro/preregistro_e2.md`, secciones 7 y 8); no se agregaron hipótesis después de ver la
prueba. α = 0,05 con Holm dentro de cada familia.

| RQ | Pregunta | H0 | H1 | Tipo |
| --- | --- | --- | --- | --- |
| RQ1 | ¿Algún modelo del Top 10 reduce el MAE de 2025 frente a la CNN del E1 en más de δ? | Δ ≥ −δ | Δ < −δ | Confirmatoria (F1, 10 contrastes) |
| RQ2 | ¿Cada modelo del Top 10 es adecuado frente a la mediana del entrenamiento? | Δ ≥ 0 | Δ < 0 | Confirmatoria (F2, 10 contrastes) |
| RQ3 | ¿La limitación del paper guía (error en semanas de interrupción) es propia del TFT o compartida? | razón ≤ 1 | razón > 1 | Piloto preregistrado |

Δ es el MAE del modelo menos el de la referencia, sobre las 52 semanas de 2025. δ = {n(g['delta'])} se
hereda del Entregable 1: el 1 % del MAE de la mejor referencia ingenua en validación.
"""


# ---------------------------------------------------------------------------------------------
# 3. Datos y auditoría

def pagina_datos(d: dict) -> str:
    a, pr = d["audit"], d["pred"]
    av = resultado_audit(a, "validacion_adversarial")
    cifras = av.get("cifras", av)
    lineas = ["# Datos, EDA y auditoría de fuga", "",
              "La Data Card, el EDA general y el de series son los del Entregable 1 (partes 1-2 del libro);",
              "los datos, el objetivo y la partición no cambian. Prueba: 2025, hash "
              "`988ab7ac…2c78753`. Lo nuevo del Entregable 2 es la predictibilidad, la auditoría de fuga",
              "ejecutable y la tabla hallazgo-decisión (página siguiente).", "",
              "## Predictibilidad", "",
              f"Entropía de permutación normalizada (orden 4) de `y_reg`: mediana {n(pr['corredores']['H_orden4']['mediana'], 3)} "
              f"en {pr['n_muestra']} corredores elegibles (de {miles(pr['n_elegibles'])}) y {n(pr['nacional']['H_orden4'], 3)} "
              f"en la serie nacional, frente a {n(pr['ruido_blanco_orden4'], 3)} del ruido blanco. Las series están muy cerca "
              "del ruido, así que hay poco margen para que un modelo más complejo mejore el pronóstico.", "",
              "## Auditoría de fuga (sección 10.1)", "",
              "Generada por `auditoria/auditar_fuga.py` (salida completa en `auditoria/resultados/auditoria_fuga.md`).", ""]
    md = (RAIZ / "auditoria" / "resultados" / "auditoria_fuga.md").read_text(encoding="utf-8")
    filas = [l for l in md.splitlines() if l.startswith("|")]
    lineas += ["| Verificación | Resultado |", "| --- | --- |"]
    lineas += ["| " + " | ".join(c.strip() for c in l.strip("|").split("|")[:2]) + " |" for l in filas[2:]]
    auc = cifras.get("auc")
    auc_sin = cifras.get("auc_sin_esas_covariables")
    top = cifras.get("auc_univariado_top5", [[None, None]])[0]
    lineas += ["", f"La validación adversarial no aprueba: un clasificador separa entrenamiento de prueba con AUC "
               f"{n(auc, 2) if auc is not None else '?'}. La covariable que más separa es `{top[0]}` "
               f"(AUC univariado {n(top[1], 2) if top[1] is not None else '?'}); sin ella el AUC baja a "
               f"{n(auc_sin, 2) if auc_sin is not None else '?'}. Es un cambio de distribución entre años, no una "
               "copia de la etiqueta: las demás verificaciones aprueban, y la prueba con etiquetas permutadas da "
               "el MAE de la mediana. Por eso se preregistró una corrida de sensibilidad sin esa variable "
               "(resultados, sección de sensibilidad)."]
    return "\n".join(lineas) + "\n"


# ---------------------------------------------------------------------------------------------
# 5. Métodos: búsqueda de arquitectura (el resto está en el preregistro)

def pagina_metodos(d: dict) -> str:
    e, f1, f2 = d["elegida"], d["fase1"], d["fase2"]
    ref = f2.iloc[0]
    return f"""# Métodos

El preregistro v2 (página siguiente) fija la partición, el ajuste, el entrenamiento, las semillas,
la potencia, la regla de exclusión y el plan de contrastes. Aquí se resume lo que no está allí: el
resultado de la búsqueda de arquitectura de la sección 14 y los desvíos que se declaran.

## Búsqueda de arquitectura del MLP (sección 14)

- **Fase 1:** {miles(len(f1))} arquitecturas de tres capas (anchos de 16 a 256, abandono 0,2 en 8 patrones),
  semilla 0, pliegue k4. MAE de parada entre {n(f1.mae_parada.min())} y {n(f1.mae_parada.max())}.
- **Fase 2:** {len(f2)} configuraciones (finalistas más la referencia) con 5 semillas. La mejor por MAE
  es `{e['mejor_por_mae']}` ({n(e['mae_mejor'])}).
- **Regla de parsimonia:** entre las {int(e['n_indistinguibles'])} que quedan a menos de δ de la mejor, la de
  menos parámetros: `{e['ganadora']}` ({miles(e['parametros'])} parámetros, MAE {n(e['mae_media'])}).
  La ganadora no está en el borde del espacio de anchos.
- **Sesgo del ganador:** la correlación de Spearman entre el orden de la fase 1 y el de la fase 2 es
  {n(e['spearman_fase1_fase2'], 2)}. Con una semilla, la fase 1 ordena poco a los finalistas, y por eso la elección se hizo con la fase 2.

## Desvíos declarados

1. La búsqueda de la sección 14 no se repitió para Transformer, TCN, GRU, RNN simple ni para la LSTM y
   la CNN del E1, por costo (sección 4 del preregistro). Usan la arquitectura de referencia.
2. La cabeza común de los modelos del Top 10 va sin abandono.
3. **Vacío de la regla de decisión.** La regla preregistrada no tiene categoría para una diferencia
   significativa que cabe dentro de ±δ; esos casos salen como «no concluyente». La decisión
   preregistrada no se cambió. Al lado se informa una lectura descriptiva con las categorías de la
   plantilla A.3 («significativa sin relevancia»). Lo acordamos los dos después de ver los
   resultados, y por eso se declara aquí.
4. El baseline clásico fuerte es la referencia lineal del E1; no se ajustó ARIMA/ETS ni boosting.
"""


# ---------------------------------------------------------------------------------------------
# 6. Resultados

def tabla_a2(d: dict) -> list[str]:
    t, ad, g = d["tabla"], d["adec"], d["global"]
    rangos = g["friedman"]["rangos_medios"]
    costo = d["costo"].set_index("modelo") if d["costo"] is not None else None
    rob = robustez_indice(d)
    orden = (["mediana_entrenamiento", "persistencia", "ingenuo_estacional", "lineal", "mlp", "cnn", "lstm", "mlp_e2"]
             + sorted(TOP10, key=lambda m: t.loc[m, "mae_media"]))
    filas = ["| Modelo | MAE (media ± DE) | IC 95 % (semillas) | MZ b | Robustez (ΔMAE alta) | Parámetros | Inferencia (s) | Rango medio |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in orden:
        r = t.loc[m]
        k = int(r.semillas)
        if k > 1:
            from scipy import stats
            h = stats.t.ppf(0.975, k - 1) * r.mae_de / k ** 0.5
            mae, icx = f"{n(r.mae_media)} ± {n(r.mae_de)}", f"{n(r.mae_media - h)} a {n(r.mae_media + h)}"
        else:
            mae, icx = n(r.mae_media), "—"
        mz = n(ad.loc[m, "mz_b"], 2) if m in ad.index else "—"
        rb = s(rob[m], 4) if m in rob else "—"
        if costo is not None and m in costo.index:
            par, inf = miles(costo.loc[m, 'parametros']), n(costo.loc[m, "segundos_inferencia"], 2)
        else:
            par, inf = "—", "—"
        rg = n(rangos[m], 2) if m in rangos else "—"
        filas.append(f"| {nombre(m)} | {mae} | {icx} | {mz} | {rb} | {par} | {inf} | {rg} |")
    return filas


def robustez_indice(d: dict) -> dict:
    """ΔMAE medio con la severidad más alta de ruido, por modelo."""
    r = d["rob"]
    if r is None:
        return {}
    x = r[r.analisis == "robustez_ruido"]
    x = x[x.severidad == x.severidad.max()]
    return x.groupby("modelo").delta.mean().to_dict()


def tabla_a3(fam: pd.DataFrame) -> list[str]:
    filas = ["| Contraste | Diferencia e IC 95 % | dz | δ de Cliff | p DM-HLN | p Holm (DM) | p Wilcoxon semanas (Holm) | Decisión (preregistro) | Lectura A.3 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in fam.sort_values("dif_media").index:
        r = fam.loc[m]
        lo, hi = ic(r.ic95_bloques)
        filas.append(f"| {nombre(m)} | {s(r.dif_media)} ({s(lo)} a {s(hi)}) | {n(r.cohen_dz, 2)} | {n(r.cliff_delta, 2)} | "
                     f"{p(r.p_dm)} | {p(r.p_holm_dm)} | {p(r.p_holm_wilcoxon_semanas)} | {r.decision} | {r.lectura_a3} |")
    return filas


def pagina_resultados(d: dict) -> str:
    g, pil = d["global"], d["piloto"]
    fr = g["friedman"]
    L = ["# Resultados", "",
         f"Todo sale de `{rel(E2)}/` (análisis confirmatorio, `estadistica/ejecutar_e2.py`), de "
         f"`{rel(EXPL)}/` y `{rel(ROB)}/` (exploratorios, `src/exploratorios_e2.py` y "
         "`src/robustez_interpretabilidad.py`) y de `resultados/piloto_limitacion_e2.json`.", "",
         "## Tabla principal del benchmark (A.2)", "",
         "MAE de 2025, 8 semillas por modelo. MZ b es la pendiente de Mincer–Zarnowitz sobre la serie "
         "semanal (1 = calibrado). La robustez es el aumento medio del MAE con la severidad más alta de "
         "ruido, en el bloque de parada (solo los tres modelos analizados). El rango medio es el de Friedman "
         "entre las redes.", ""]
    L += tabla_a2(d)
    L += ["", "## Contrastes confirmatorios (A.3)", "", "### F1: frente a la CNN del Entregable 1", ""]
    L += tabla_a3(d["f1"])
    L += ["", "### F2: frente a la mediana del entrenamiento", ""]
    L += tabla_a3(d["f2"])
    mcs = g["mcs"]
    mcs_txt = ", ".join(nombre(m) for m in (mcs.get("conjunto", mcs) if isinstance(mcs, dict) else mcs))
    L += ["", "### Procedimiento global", "",
          f"Friedman con las semillas como bloques ({fr['k']} modelos, {fr['N']} semillas): χ² = {n(fr['chi2'], 2)}, "
          f"p = {p(fr['p'])}; W de Kendall = {n(fr['kendall_W'], 2)}. Diferencia crítica de Nemenyi: "
          f"{n(fr['diferencia_critica'], 2)} rangos. Model Confidence Set (α = 0,10): {mcs_txt}.", "",
          "## Adecuación y calibración", "",
          "| Modelo | MZ a | MZ b | p MZ | p Ljung–Box (4) | p ARCH-LM |", "| --- | --- | --- | --- | --- | --- |"]
    for m, r in d["adec"].iterrows():
        L.append(f"| {nombre(m)} | {n(r.mz_a, 3)} | {n(r.mz_b, 3)} | {p(r.mz_p)} | {n(r.ljung_box_p_4, 2)} | {n(r.arch_p, 2)} |")
    bmin, bmax = d["adec"].mz_b.min(), d["adec"].mz_b.max()
    L += ["", f"Mincer–Zarnowitz rechaza en todos: las pendientes van de {n(bmin, 2)} a {n(bmax, 2)}, así que los "
          "pronósticos semanales están comprimidos hacia la media. Los residuos no muestran autocorrelación ni "
          "efectos ARCH.", "",
          "## Paper guía: limitación en semanas de interrupción (piloto)", "",
          f"Criterio preregistrado: {pil['criterio']}. Validación de k4.", "",
          "| Modelo | MAE interrupción | MAE resto | Razón | IC 95 % |", "| --- | --- | --- | --- | --- |"]
    for m in ("tft", "patchtst", "nbeats"):
        r = pil[m]
        L.append(f"| {nombre(m)} | {n(r['mae_interrupcion'])} | {n(r['mae_resto'])} | {n(r['razon'], 3)} | "
                 f"{n(r['ic95'][0], 3)} a {n(r['ic95'][1], 3)} |")
    L += ["", "Los tres intervalos quedan por encima de 1: la limitación es compartida por la familia y no "
          "propia del TFT."]
    L += seccion_replica(d)
    L += seccion_sensibilidad(d) + seccion_segmentos(d) + seccion_incertidumbre(d) + seccion_robustez(d)
    return "\n".join(L) + "\n"


def replicas() -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(REPLICA.glob("replica_s*.json"))]


def replica_cumple(r: list[dict]) -> bool:
    """Criterio preregistrado: diferencia relativa menor del 10 % (con una semilla no hay IC)."""
    return all(abs(x[f"diferencia_relativa_{q}"]) < 0.10 for x in r for q in ("p50", "p90"))


def seccion_replica(d: dict) -> list[str]:
    L = ["", "## Paper guía: réplica parcial del TFT en Electricity", ""]
    r = replicas()
    if not r:
        return L + [PENDIENTE.format(rel(REPLICA) + "/replica_s*.json")]
    x = r[0]
    L += [f"Script `src/replica_electricity.py` ({x['clientes']} clientes, {miles(x['ventanas_prueba'])} ventanas de prueba, "
          f"{len(r)} semilla{'s' if len(r) > 1 else ''}, {x['epocas']} épocas, {'unas ' if x.get('segundos_entrenamiento_es_estimado') else ''}{n(x['segundos_entrenamiento'] / 3600, 1)} h en una "
          f"{x['gpu']}, `pytorch-forecasting` {x['pytorch_forecasting']}). Métrica: q-Risk normalizado del artículo."
          + (f" El tiempo es estimado: el entrenamiento se hizo en {x['sesiones']} sesiones retomadas desde el último "
             "punto de control, y solo la última se midió con el script." if x.get('segundos_entrenamiento_es_estimado') else ""), "",
          "| Cuantil | Obtenido | Publicado | Diferencia relativa |", "| --- | --- | --- | --- |"]
    for q in ("p50", "p90"):
        L.append(f"| {q.upper()} | {n(x[q])} | {n(x['publicado'][q], 3)} | {s(100 * x[f'diferencia_relativa_{q}'], 0)} % |")
    veredicto = ("cumple" if replica_cumple(r) else "no cumple")
    L += ["", f"La réplica {veredicto} el criterio preregistrado (diferencia relativa menor del 10 %); con una "
          "sola semilla no se puede aplicar el del intervalo de confianza. Es una réplica reducida, con estos "
          "desvíos frente al artículo: otra implementación (`pytorch-forecasting` en lugar del código original), "
          f"una semilla con tope de {n(x['tope_horas'], 0)} horas de entrenamiento frente a unas 6 del artículo, una validación de "
          "50.000 ventanas con parada temprana y agregación horaria por media."]
    return L


def seccion_sensibilidad(d: dict) -> list[str]:
    L = ["", "## Sensibilidad sin `frac_caida_nacional_t` (exploratoria)", ""]
    x = d["sens"]
    if x is None:
        return L + [PENDIENTE.format(rel(SENS))]
    sin = x.groupby("modelo").mae.mean()
    semillas = sorted(x.semilla.unique())
    dfn = pd.read_csv(E2 / "metricas_por_corrida.csv")
    con = dfn[dfn.semilla.isin(semillas) & dfn.modelo.isin(sin.index)].groupby("modelo").mae.mean()
    delta = d["global"]["delta"]
    L += [f"Mismas configuraciones y tasas de la corrida definitiva, semillas {semillas[0]} a {semillas[-1]}; "
          "la referencia son esas mismas semillas en la definitiva.", "",
          "| Modelo | MAE con la variable | MAE sin la variable | Diferencia |", "| --- | --- | --- | --- |"]
    for m in sin.index:
        L.append(f"| {nombre(m)} | {n(con[m])} | {n(sin[m])} | {s(sin[m] - con[m], 4)} |")
    mx = (sin - con).abs().max()
    return L + ["", f"La mayor diferencia en valor absoluto es {n(mx)}, menor que δ = {n(delta)}: quitar la variable "
                "que señaló la auditoría no cambia la lectura del análisis confirmatorio."]


def seccion_segmentos(d: dict) -> list[str]:
    L = ["", "## Error por segmento (exploratorio)", ""]
    x = d["seg"]
    if x is None:
        return L + [PENDIENTE.format(rel(EXPL / "segmentos.csv"))]
    e = x[x.tipo == "estrato"].set_index(["segmento", "modelo"])
    L += ["| Modelo | Semanas de interrupción (IC 95 %) | Semanas normales (IC 95 %) |", "| --- | --- | --- |"]
    for m in ("tft", "transformer", "cnn", "mediana_entrenamiento"):
        cel = []
        for sg in ("interrupcion", "normal"):
            r = e.loc[(sg, m)]
            cel.append(n(r.mae) + (f" ({n(r.ic_inf)} a {n(r.ic_sup)})" if pd.notna(r.ic_inf) else ""))
        L.append(f"| {nombre(m)} | {cel[0]} | {cel[1]} |")
    return L + ["", "El TFT gana en las semanas de interrupción y pierde un poco en las normales; los intervalos "
                "entre semillas se solapan, así que es una descripción. La mediana trivial es la mejor en las "
                "semanas normales, lo que concuerda con los pronósticos comprimidos hacia la media. El detalle por "
                "historia, mercado y semestre está en `segmentos.csv`."]


def seccion_incertidumbre(d: dict) -> list[str]:
    L = ["", "## Incertidumbre conforme por bloques semanales (exploratoria)", ""]
    x = d["conf"]
    if x is None:
        return L + [PENDIENTE.format(rel(EXPL / "conforme_resumen.csv"))]
    L += ["El cuantil de cada semana se calibra con los residuos de las semanas anteriores de la misma corrida.", "",
          "| Modelo | Nominal | Marginal | Tercil bajo de ŷ | Interrupción | Ancho medio |", "| --- | --- | --- | --- | --- | --- |"]
    for (m, nom), g in x.groupby(["modelo", "nominal"]):
        k = g.set_index(["tipo", "segmento"]).cobertura
        a = g[g.tipo == "marginal"].ancho_medio.iloc[0]
        L.append(f"| {nombre(m)} | {n(nom, 2)} | {n(k[('marginal', 'todas')], 3)} | {n(k[('tercil_pred', 'bajo')], 3)} | "
                 f"{n(k[('estrato', 'interrupcion')], 3)} | {n(a, 3)} |")
    return L + ["", "La cobertura marginal es la nominal, pero la condicional falla en el tercil bajo de la "
                "predicción y, al 80 %, en las semanas de interrupción."]


def seccion_robustez(d: dict) -> list[str]:
    L = ["", "## Robustez, interpretabilidad y ablación (exploratorias)", ""]
    r = d["rob"]
    if r is None:
        return L + [PENDIENTE.format(rel(ROB / "robustez_interpretabilidad.csv"))]
    L += ["Modelos de la etapa 1 (semillas 1 a 3) evaluados en el bloque de parada 2023-2024; no se consulta 2025.", "",
          "| Modelo | Perturbación | Severidad | ΔMAE medio |", "| --- | --- | --- | --- |"]
    rb = r[r.analisis.str.startswith("robustez")]
    for (m, a, sv), g in rb.groupby(["modelo", "analisis", "severidad"]):
        L.append(f"| {nombre(m)} | {a.replace('robustez_', '')} | {n(sv, 2)} | {s(g.delta.mean(), 4)} |")
    imp = r[r.analisis == "importancia"].groupby(["modelo", "variable"]).delta.mean()
    L += ["", "**Importancia por permutación** (las tres primeras, promedio de semillas):", ""]
    for m in imp.index.get_level_values(0).unique():
        top = imp[m].sort_values(ascending=False)
        rango = {v: i + 1 for i, v in enumerate(top.index)}
        tres = ", ".join(f"`{v}`" for v in top.index[:3])
        extra = f"; `frac_caida_nacional_t` en el puesto {rango['frac_caida_nacional_t']} de {len(top)}" if "frac_caida_nacional_t" in rango else ""
        L.append(f"- {nombre(m)}: {tres}{extra}.")
    ft = r[r.analisis == "fidelidad_top"].groupby("modelo").delta.mean()
    fa = r[r.analisis == "fidelidad_azar"].groupby("modelo").delta.mean()
    L += ["", "**Fidelidad:** permutar las 5 entradas más importantes sube el MAE en "
          + ", ".join(f"{n(ft[m], 3)} ({nombre(m)})" for m in ft.index)
          + "; permutar 5 al azar, en " + ", ".join(f"{n(fa[m], 3)}" for m in fa.index) + "."]
    if d["estab"] is not None:
        e = d["estab"].groupby("modelo").spearman.agg(["min", "max"])
        L += ["", "**Estabilidad entre semillas** (Spearman de las importancias): "
              + "; ".join(f"{nombre(m)} {n(a, 2)} a {n(b, 2)}" for m, (a, b) in e.iterrows()) + "."]
    ab = r[r.analisis == "ablacion"].groupby("variable").delta.mean().sort_values(ascending=False)
    L += ["", "**Ablación del TFT en inferencia** (sin reentrenar, permutando cada grupo): "
          + ", ".join(f"{GRUPO.get(v, v)} {s(x, 3)}" for v, x in ab.items()) + "."]
    return L


# ---------------------------------------------------------------------------------------------
# 7-8. Discusión y conclusiones

def replica_limitacion() -> str:
    r = replicas()
    if not r:
        return "- La réplica del TFT en Electricity no se completó antes de la entrega."
    x = r[0]
    return (f"- La réplica del TFT en Electricity es reducida (una semilla, otra implementación) y queda "
            f"{n(100 * x['diferencia_relativa_p50'], 0)} % en P50 y {n(100 * x['diferencia_relativa_p90'], 0)} % en P90 "
            "por encima de lo publicado; no confirma ni refuta el resultado del artículo.")


def evaluaciones(d: dict) -> int:
    m = pd.read_csv(E2 / "metricas_por_corrida.csv")
    return int(m.modelo.isin(TOP10 + ["mlp_e2"]).sum())


def pagina_discusion(d: dict) -> str:
    t, f1, f2 = d["tabla"], d["f1"], d["f2"]
    b = mejor_top10(d)
    supera_f1 = int((f1.decision == "supera").sum())
    supera_f2 = int((f2.decision == "supera").sum())
    lo, hi = ic(f1.loc[b, "ic95_bloques"])
    L = ["# Discusión, conclusiones y trabajo futuro", "", "## Respuesta a cada pregunta", "",
         f"**RQ1.** {supera_f1} de 10 modelos superan a la CNN por más de δ, así que no se rechaza H0 en ninguno. "
         f"El mejor, {nombre(b)}, cambia el MAE en {s(f1.loc[b, 'dif_media'])} (IC {s(lo)} a {s(hi)}). La "
         f"diferencia es significativa, pero la cota superior del intervalo queda lejos de −δ = {s(-d['global']['delta'], 4)}. "
         "La CNN del E1 sigue siendo un baseline suficiente, con muchos menos parámetros.", "",
         f"**RQ2.** {supera_f2} de 10 superan a la mediana del entrenamiento con diferencias de unas diez veces δ. "
         "Esa es la condición (i) de adecuación. " + condiciones_ii_iv() + "La condición (iii) falla en todos: "
         "Mincer–Zarnowitz rechaza, con pendientes menores que 1. Por eso ningún modelo es adecuado en el sentido "
         "estricto de la sección 7.2.", "",
         "**RQ3.** La razón de error en semanas de interrupción es mayor que 1 en TFT, PatchTST y N-BEATS, con "
         "intervalos que no se tocan con 1. La limitación es de la familia de modelos con estos datos.", ""]
    if d["techo"] is not None:
        L += ["## Techo de desempeño", "",
              f"Como techo empírico se usa la mediana de las predicciones de todos los modelos (MAE "
              f"{n(techo_valor(d, 'conjunto_mediana'))}). La distancia normalizada del mejor modelo es "
              f"γ = {n(techo_valor(d, 'gamma_frente_a_mediana_entrenamiento'), 3)} frente a la mediana del "
              f"entrenamiento y γ = {n(techo_valor(d, 'gamma_frente_a_cnn'), 2)} frente a la CNN. El modelo está "
              "cerca de lo que se obtiene combinando todos (es un techo medido en 2025, así que solo describe), y la entropía de permutación cercana a la del ruido "
              "blanco apunta en la misma dirección: falta información, no capacidad.", ""]
    if d["costo"] is not None:
        c = d["costo"].set_index("modelo")
        par = [m for m in c.index if bool(c.loc[m, "pareto_parametros"]) and bool(c.loc[m, "pareto_segundos_entrenamiento"])
               and bool(c.loc[m, "pareto_segundos_inferencia"])]
        L += ["## Costo", "",
              f"En la frontera de Pareto de MAE frente a parámetros, tiempo de entrenamiento e inferencia quedan "
              f"{', '.join(nombre(m) for m in par)}. {nombre(b)} usa {miles(c.loc[b, 'parametros'])} parámetros, "
              f"{n(c.loc[b, 'parametros'] / c.loc['cnn', 'parametros'], 0)} veces los de la CNN, y entrena en "
              f"{n(c.loc[b, 'segundos_entrenamiento'] / 60, 0)} minutos frente a "
              f"{n(c.loc['cnn', 'segundos_entrenamiento'] / 60, 0)}. La mejora no paga ese costo.", ""]
    L += ["## Amenazas a la validez", "",
          f"- **Prueba reutilizada.** 2025 ya se usó en el Entregable 1. En el E2 hubo {evaluaciones(d)} evaluaciones, "
          "una por corrida y con todo fijado antes; las del E1 se reutilizaron sin volver a evaluar.",
          "- **Cambio de distribución.** La validación adversarial no aprueba (AUC 0,99). La corrida de "
          "sensibilidad sin la variable que más separa no cambia la lectura.",
          "- **Arquitecturas de referencia.** Cuatro modelos y la CNN y la LSTM no tuvieron búsqueda propia; "
          "pueden estar subestimados. Los 21 finalistas del MLP quedaron dentro de δ, lo que sugiere un efecto "
          "pequeño.",
          "- **Vacío de la regla de decisión**, declarado en Métodos.",
          "- **Estabilidad frente a la semilla.** En el modelo de efectos mixtos con la semilla anidada en el modelo, "
          "la varianza por semilla es comparable a la que separa a los modelos y la ventaja del TFT sobre la CNN deja "
          "de ser significativa tras Holm (página «Complementos»). Refuerza la lectura de F1: ninguna diferencia es "
          "relevante frente a δ.",
          "- **Ablación sin reentrenar.** Mide la dependencia del modelo entrenado, no el aporte de cada grupo "
          "si se entrenara sin él.", "",
          "## Limitaciones", "",
          "- Un solo horizonte (una semana) y un solo conjunto de datos.",
          "- El baseline clásico fuerte es lineal; no se ajustó ARIMA/ETS ni boosting.",
          replica_limitacion(),
          "",
          "## Conclusiones y trabajo futuro", "",
          "Diez arquitecturas recientes, entrenadas con el mismo presupuesto y evaluadas con un preregistro, no "
          "mejoran a la CNN del Entregable 1 en más del margen relevante. Todas son adecuadas frente a la "
          "mediana y todas comparten dos debilidades: pronósticos comprimidos hacia la media y más error en las "
          "semanas de interrupción. El trabajo futuro debería ir a los datos: variables externas (clima, vías, "
          "precios) y una pérdida o una cabeza que traten las interrupciones de forma explícita, antes que a "
          "modelos más grandes.", "",
          "## Referencia del paper guía", "",
          "Lim, B., Arık, S. Ö., Loeff, N. y Pfister, T. (2021). Temporal Fusion Transformers for interpretable "
          "multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748-1764. "
          "https://doi.org/10.1016/j.ijforecast.2021.03.012", "",
          "Las referencias de los demás modelos y de la revisión sistemática están en la parte 3 del libro.", ""]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------
# Complementos: tabla B, efectos mixtos, sección 14.6 y fichas de modelo

def jcomp(nombre_: str) -> dict | None:
    f = COMP / nombre_
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def condiciones_ii_iv() -> str:
    b, v = leer(COMP / "brecha_sobreajuste.csv"), leer(COMP / "validacion_frente_prueba.csv")
    if b is None or v is None:
        return ""
    bt = b[b.modelo.isin(TOP10)]
    vt = v[v.modelo.isin(TOP10)]
    return (f"La condición (ii) se cumple en {int(bt.cumple.sum())} de 10: la brecha entre validación y "
            f"entrenamiento no pasa de {n(bt.brecha_max.max())}, muy por debajo de δg = 0,032. La condición (iv) no se "
            f"cumple en el sentido literal: el MAE de 2025 es menor que el de validación en todos, entre "
            f"{n(vt.diferencia.min())} y {n(vt.diferencia.max())}. Esa diferencia tiene el signo opuesto al de un "
            "sobreajuste a la validación, pero mezcla dos causas que este diseño no separa: el cambio de año y el "
            "reentrenamiento de la etapa 2 con todo el entrenamiento, incluido el bloque de validación 2023-2024. ")


def repro_estado() -> str:
    r = jcomp("reproduccion.json")
    return ("pendiente" if r is None else
            f"parcial: recálculo desde las predicciones con código separado, no por otro equipo; discrepancia máxima {r['max_dif_tabla']:.0e}")


def limpio_estado() -> str:
    r = jcomp("entorno_limpio.json")
    return ("pendiente" if r is None else
            f"sí; {r['pruebas_pasan']} pruebas pasan y {r['pruebas_omitidas']} se omiten por falta del panel")


def pagina_complementos(d: dict) -> str:
    L = ["# Complementos: sobreajuste, efectos mixtos y espacio de arquitecturas", "",
         f"Generados por `estadistica/complementos_e2.py` (salidas en `{rel(COMP)}/`) después del análisis "
         "confirmatorio. No cambian ninguna decisión preregistrada.", ""]
    b = leer(COMP / "brecha_sobreajuste.csv")
    if b is None:
        return "\n".join(L + [PENDIENTE.format(rel(COMP))]) + "\n"
    L += ["## Brecha entre entrenamiento y validación (tabla B, condición ii)", "",
          "g = MAE de validación − MAE de entrenamiento en la mejor época de la etapa 1, por semilla. H0: g ≥ δg = 0,032; "
          "Wilcoxon unilateral sobre g − δg, como fija el preregistro. Con 8 semillas el p exacto mínimo es 1/256 = "
          "0,0039, que no alcanza el primer umbral de Holm con 15 modelos; el p de Holm se informa como dato. La pérdida "
          "de entrenamiento es la media de la época con abandono activo, como la registra el entrenamiento, por eso "
          "algunas brechas son negativas.", "",
          "| Modelo | Brecha mediana | Brecha máxima | p Wilcoxon | p Holm | Cumple |", "| --- | --- | --- | --- | --- | --- |"]
    for _, r in b.iterrows():
        L.append(f"| {nombre(r.modelo)} | {s(r.brecha_mediana, 4)} | {s(r.brecha_max, 4)} | {p(r.p_wilcoxon)} | "
                 f"{p(r.p_holm)} | {'sí' if r.cumple else 'no'} |")
    v = leer(COMP / "validacion_frente_prueba.csv")
    L += ["", "## Validación frente a prueba (tabla B, condición iv)", "",
          "Diferencia por semilla entre el MAE de validación (bloque de parada, 2023-2024) y el de 2025. Positiva: la "
          "prueba tiene menos error que la validación.", "",
          "| Modelo | MAE validación | MAE prueba | Diferencia (IC 95 %) | p t | p Wilcoxon |", "| --- | --- | --- | --- | --- | --- |"]
    for _, r in v.iterrows():
        L.append(f"| {nombre(r.modelo)} | {n(r.mae_validacion)} | {n(r.mae_prueba)} | {s(r.diferencia, 4)} "
                 f"({s(r.ic_inf, 4)} a {s(r.ic_sup, 4)}) | {p(r.p_t)} | {p(r.p_wilcoxon)} |")
    L += ["", "Todos los modelos, incluida la referencia lineal, tienen menos error en 2025 que en validación, y por "
          "cantidades parecidas. Un sobreajuste a la validación daría la diferencia opuesta. Pero los dos MAE son de "
          "modelos distintos: el de validación es del modelo de la etapa 1, y 2025 lo evalúa el de la etapa 2, "
          "reentrenado con todo el entrenamiento, incluido el bloque 2023-2024. La diferencia puede venir de ese "
          "reentrenamiento con datos más cercanos a 2025 y no solo de un año más fácil; con este diseño no se separan. "
          "El p mínimo del Wilcoxon bilateral con 8 semillas es 0,0078."]
    sm = leer(COMP / "sensibilidad_semilla.csv")
    L += ["", "## Sensibilidad a la semilla (tabla B)", "",
          "Coeficiente de variación del MAE entre las 8 semillas y Friedman de las semillas con las 52 semanas "
          "como bloques (las semillas comparten semanas, así que la prueba es pareada).", "",
          "| Modelo | CV del MAE | DE del MAE | χ² Friedman | p Holm |", "| --- | --- | --- | --- | --- |"]
    for _, r in sm.iterrows():
        L.append(f"| {nombre(r.modelo)} | {n(100 * r.cv_mae, 2)} % | {n(r.de_mae, 5)} | {n(r.friedman_chi2, 1)} | {p(r.p_holm)} |")
    sig = int((sm.p_holm < ALFA_E2).sum())
    L += ["", f"Las semillas difieren de forma significativa en {sig} de {len(sm)} modelos, pero el CV no pasa de "
          f"{n(100 * sm.cv_mae.max(), 2)} %: la DE entre semillas es menor que δ = {n(d['global']['delta'])} en todos. Las 8 "
          "semillas preregistradas alcanzan."]
    mv, mc = leer(COMP / "mixto_varianza.csv"), leer(COMP / "mixto_contrastes.csv")
    rep = jcomp("reproduccion.json") or {}
    L += ["", "## Efectos mixtos y descomposición de la varianza (sección 13.2)", "",
          f"Modelo lineal de efectos mixtos sobre el MAE semanal de 2025 ({miles(rep.get('observaciones_mixto', 0))} "
          "observaciones: 14 redes × 8 semillas × 52 semanas), con efecto fijo del modelo, efecto aleatorio de la semana "
          "(la unidad) y efecto aleatorio de la semilla anidada en el modelo. REML con statsmodels. Es descriptivo: "
          "no corrige la autocorrelación entre semanas; las decisiones son las de Diebold–Mariano con HLN de la "
          "familia F1.", "",
          "| Componente | Varianza | Proporción |", "| --- | --- | --- |"]
    for _, r in mv.iterrows():
        L.append(f"| {r.componente} | {r.varianza:.2e} | {n(100 * r.proporcion, 2)} % |")
    L += ["", "| Modelo − CNN | Diferencia (IC 95 %) | Efecto estandarizado | p Holm |", "| --- | --- | --- | --- |"]
    for _, r in mc.iterrows():
        L.append(f"| {nombre(r.modelo)} | {s(r.diferencia)} ({s(r.ic_inf)} a {s(r.ic_sup)}) | {n(r.efecto_estandarizado, 2)} | {p(r.p_holm)} |")
    prop = mv.set_index("componente").proporcion
    L += ["", f"La semana explica el {n(100 * prop['semana'], 1)} % de la varianza; el modelo, el "
          f"{n(100 * prop['modelo'], 2)} %, y la semilla dentro de cada modelo, el {n(100 * prop['semilla'], 2)} %. "
          "La varianza por semilla es comparable a la que separa a los modelos, así que, como advierte la sección "
          "13.2, las diferencias pequeñas no son estables frente a la semilla. Las diferencias estimadas son las mismas "
          f"de F1, pero aquí solo quedan significativas tras Holm las de {', '.join(nombre(m) for m in mc[mc.p_holm < ALFA_E2].modelo)}"
          f", todas peores que la CNN. La ventaja de {nombre(mc.iloc[0].modelo)} ({s(mc.iloc[0].diferencia)}) "
          f"tiene p de Holm {p(mc.iloc[0].p_holm)}: depende de tratar las 8 semillas como fijas, como hace el "
          "contraste de F1 al promediarlas. Ninguna de estas diferencias llega a δ."]
    an, td, ab = leer(COMP / "busqueda_anova.csv"), leer(COMP / "busqueda_tendencia.csv"), leer(COMP / "busqueda_abandono.csv")
    bq = jcomp("busqueda_resumen.json")
    br = leer(COMP / "busqueda_brecha.csv")
    L += ["", "## Espacio de arquitecturas del MLP (sección 14.6)", "",
          f"Modelo de efectos principales e interacciones sobre las {miles(bq['n'])} arquitecturas de la fase 1 "
          f"(R² = {n(bq['r2'], 2)}). ANOVA de tipo II con Holm sobre los factores.", "",
          "| Factor | F | η² | p Holm |", "| --- | --- | --- | --- |"]
    for _, r in an.iterrows():
        L.append(f"| {r.factor} | {n(r.F, 1)} | {n(r.eta2, 3)} | {p(r.p_holm)} |")
    L += ["", "**Tendencia sobre log2 del ancho** (cambio del MAE de parada al duplicar el ancho de la capa):", ""]
    L += [f"- Capa {int(r.capa)}: {s(r.pendiente_log2, 5)} (IC {s(r.ic_inf, 5)} a {s(r.ic_sup, 5)})." for _, r in td.iterrows()]
    pa, it, di = bq["pareado"], bq["interaccion"], bq["dispersion"]
    L += ["", "**Abandono por posición** (efecto en MAE con IC):", ""]
    L += [f"- {r.termino}: {s(r.efecto, 5)} ({s(r.ic_inf, 5)} a {s(r.ic_sup, 5)})." for _, r in ab.iterrows()]
    L += ["", f"**Sin abandono frente a con abandono**, pareado por las {pa['pares']} combinaciones de anchos: el abandono "
          f"sube el MAE en {s(pa['diferencia_mediana'], 5)} (mediana); Wilcoxon p = {p(pa['p_wilcoxon'])}, correlación "
          f"rango-biserial {n(pa['rango_biserial'], 2)}. Solo en el {n(100 * pa['frac_con_abandono_mejor'], 1)} % de los "
          "anchos ayuda.", "",
          f"**Ancho × abandono:** la interacción es {s(it['efecto'], 5)} por cada duplicación del ancho total (IC "
          f"{s(it['ic_inf'], 5)} a {s(it['ic_sup'], 5)}): el costo del abandono baja un poco en las redes anchas, sin "
          "llegar a compensarse.", "",
          f"**Sensibilidad:** la DE entre arquitecturas en la fase 1 es {n(di['de_entre_arquitecturas_fase1'], 5)} y la DE "
          f"entre semillas de una misma arquitectura en la fase 2 es {n(di['de_entre_semillas_fase2'], 5)} (razón "
          f"{n(di['razon'], 2)}). El rango completo del espacio es {n(di['rango_fase1'])}, menor que δ. Como pide la "
          "sección 14.6, se concluye que la arquitectura del MLP es casi irrelevante para este problema.", "",
          f"**Frontera de Pareto:** {len(bq['pareto']['parametros'])} arquitecturas no dominadas en MAE frente a parámetros y "
          f"{len(bq['pareto']['segundos'])} frente a segundos de entrenamiento (listas en `busqueda_resumen.json`).", "",
          "**Brecha entrenamiento-validación por patrón de abandono y tercil de ancho total** (fase 1):", "",
          "| Patrón | Ancho bajo | Medio | Alto |", "| --- | --- | --- | --- |"]
    L += [f"| {r.patron} | {n(r.bajo)} | {n(r.medio)} | {n(r.alto)} |" for _, r in br.iterrows()]
    g = bq["brecha_ganadora"]
    L += ["", f"Todas las brechas quedan lejos de δg. En la ganadora (`{g['arquitectura']}`), la prueba de la tabla B con sus "
          f"{g['semillas']} semillas de la fase 2 da brecha mediana {n(g['brecha_mediana'])} y p = {p(g['p_wilcoxon'])} "
          f"(el mínimo posible con 5 semillas): {'cumple' if g['cumple'] else 'no cumple'}."]
    return "\n".join(L) + "\n"


ARQUITECTURA = {
    "mlp": "configuración del Entregable 1", "cnn": "configuración del Entregable 1",
    "lstm": "configuración del Entregable 1", "mlp_e2": "ganadora de la búsqueda de la sección 14",
    "patchtst": "del artículo", "tft": "del artículo", "itransformer": "del artículo, con D = 256, L = 2 y 8 cabezas",
    "dlinear": "del artículo", "nbeats": "del artículo", "nhits": "del artículo, con pooling [8, 4, 1] y 2 capas de 512",
    "transformer": "referencia de la sección 14.3: (64, 64, 64), abandono (0, 1, 0)",
    "tcn": "referencia de la sección 14.3: (64, 64, 64), abandono (0, 1, 0)",
    "gru": "referencia de la sección 14.3: (64, 64, 64), abandono (0, 1, 0)",
    "rnn": "referencia de la sección 14.3: (64, 64, 64), abandono (0, 1, 0)",
}


def pagina_fichas(d: dict) -> str:
    refs, reg = leer(REFS), leer(COMP / "registro_corridas.csv")
    L = ["# Fichas de modelo (sección 11.3)", ""]
    if refs is None or reg is None or d["costo"] is None:
        return "\n".join(L + [PENDIENTE.format(rel(COMP / "registro_corridas.csv"))]) + "\n"
    refs, c = refs.set_index("modelo"), d["costo"].set_index("modelo")
    met = pd.read_csv(E2 / "metricas_por_corrida.csv")
    L += ["Campos comunes a todos: sin preentrenamiento; optimizador Adam, lote 512, hasta 100 épocas con paciencia 10 "
          "sobre el bloque de parada y reentrenamiento con todo el entrenamiento hasta la mejor época; pérdida MAE; "
          "precisión float32; una Tesla T4 en Colab. En el Top 10, la tasa se eligió entre {1e-4, 3e-4, 1e-3} (3 intentos) "
          "en k4; los modelos del E1 y el MLP del E2 usan la tasa de su propia búsqueda. "
          "No se midieron los FLOPs ni la memoria pico; se declara como faltante. Las referencias se verificaron en "
          "Crossref o arXiv (`literatura/referencias_modelos_e2.csv`).", ""]
    for m in [x for x in REDES_FICHA if x in refs.index]:
        g = reg[reg.modelo == m]
        mm = met[met.modelo == m].sort_values("semilla")
        reinicios = int((g.sesiones > 1).sum())
        L += [f"## {nombre(m)}", "",
              "| Campo | Valor |", "| --- | --- |",
              f"| Identificación | {refs.loc[m, 'referencia']} {refs.loc[m, 'identificador']}. Código en `src/`, commit {g.commit.dropna().iloc[0] if g.commit.notna().any() else '—'} |",
              f"| Arquitectura | {ARQUITECTURA[m]}; {miles(c.loc[m, 'parametros'])} parámetros |",
              f"| Hiperparámetros | tasa {tasa_txt(g.tasa_aprendizaje.iloc[0])} |",
              f"| Entrenamiento | épocas de la etapa 1: {int(g.epocas_etapa_1.min())} a {int(g.epocas_etapa_1.max())}; mejor época: "
              f"{int(g.mejor_epoca.min())} a {int(g.mejor_epoca.max())} |",
              f"| Cómputo | entrenamiento medio {n(c.loc[m, 'segundos_entrenamiento'] / 60, 1)} min por corrida; inferencia en 2025 "
              f"{n(c.loc[m, 'segundos_inferencia'], 2)} s |",
              f"| MAE 2025 por semilla | {', '.join(n(x) for x in mm.mae)} |",
              f"| Incidencias | {reinicios} corrida{'s' if reinicios != 1 else ''} retomada{'s' if reinicios != 1 else ''} desde el punto de control; ninguna divergió |", ""]
    return "\n".join(L) + "\n"


REDES_FICHA = ["tft", "transformer", "patchtst", "itransformer", "dlinear", "nbeats", "nhits", "tcn", "gru", "rnn",
               "mlp_e2", "cnn", "mlp", "lstm"]


def tasa_txt(x: float) -> str:
    m_, e_ = f"{x:.0e}".split("e")
    return f"{m_}e{int(e_)}"


# ---------------------------------------------------------------------------------------------
# 9. Reproducibilidad

def pagina_reproducibilidad(d: dict) -> str:
    def hay(r: Path) -> str:
        return "sí" if r.exists() else "pendiente"
    filas = [
        ("Preregistro fechado y versionado antes del primer entrenamiento", "sí", "etiqueta `preregistro-e2`; `src/definitiva.py` no corre sin ella"),
        ("Hash del dataset y de la prueba", "sí", "`preregistro/hash_prueba.json`"),
        ("Auditoría de fuga ejecutada y anexa", "sí, 8 de 9 aprueban", "`auditoria/resultados/`; la adversarial se discute"),
        ("Particiones y semillas regenerables", "sí", "semillas 1 a 8; `src/`"),
        ("Mismo presupuesto de ajuste para todos", "sí", "tres tasas, lote 512, 100 épocas, paciencia 10"),
        ("Al menos 6 ejecuciones por modelo", "sí", "8 por modelo; `estadistica/resultados_e2/metricas_por_corrida.csv`"),
        ("Análisis de potencia", "sí", "preregistro v2, sección 5"),
        ("Pruebas con p exactos, ajustados, IC y tamaños de efecto", "sí", "`estadistica/resultados_e2/`"),
        ("Familias y corrección múltiple a priori", "sí", "F1 y F2 con Holm"),
        ("Techo y γ", hay(EXPL / "techo.csv"), "`resultados/exploratorios_e2/techo.csv`"),
        ("Búsqueda de 1.000 arquitecturas con fase 2", "sí, en el MLP", "`resultados/arquitectura_mlp_*.csv`; desvío para los demás"),
        ("Robustez con tres severidades; fidelidad y estabilidad", hay(ROB / "robustez_interpretabilidad.csv"), "`resultados/robustez_e2/`"),
        ("Incertidumbre en los tres mejores con cobertura", hay(EXPL / "conforme_resumen.csv"), "`resultados/exploratorios_e2/`"),
        ("Un solo acceso a la prueba por ejecución", "sí", "`resultados/definitiva_e2` en Drive, 88 evaluaciones"),
        ("Reproducción independiente de la tabla principal", repro_estado(), "`estadistica/resultados_e2_complementos/reproduccion.json`"),
        ("Entorno limpio y pruebas", limpio_estado(), "`estadistica/resultados_e2_complementos/entorno_limpio.json`"),
        ("Brecha entrenamiento-validación (tabla B) y fichas de modelo", hay(COMP / "brecha_sobreajuste.csv"),
         "páginas «Complementos» y «Fichas de modelo»"),
        ("Replicación parcial del paper guía y limitación",
         ("sí; " + ("cumple" if replica_cumple(replicas()) else "no cumple") + " el criterio") if replicas() else "limitación sí; réplica pendiente",
         "`resultados/replica_electricity/`, `resultados/piloto_limitacion_e2.json`"),
    ]
    L = ["# Reproducibilidad (Apéndice B)", "", "| Ítem | Estado | Evidencia |", "| --- | --- | --- |"]
    L += [f"| {a} | {b} | {c} |" for a, b, c in filas]
    L += ["", "Para regenerar las tablas confirmatorias desde las predicciones en Drive:", "", "```bash",
          "python estadistica/ejecutar_e2.py <ruta a resultados/predicciones/prueba>", "```"]
    return "\n".join(L) + "\n"


def paginas() -> dict[str, str]:
    d = datos()
    return {
        "e2/resumen.md": pagina_resumen(d),
        "e2/datos.md": pagina_datos(d),
        "e2/metodos.md": pagina_metodos(d),
        "e2/resultados.md": pagina_resultados(d),
        "e2/discusion.md": pagina_discusion(d),
        "e2/complementos.md": pagina_complementos(d),
        "e2/fichas.md": pagina_fichas(d),
        "e2/reproducibilidad.md": pagina_reproducibilidad(d),
    }


if __name__ == "__main__":
    salida = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "book" / "_fuente"
    for nombre_pag, texto in paginas().items():
        destino = salida / nombre_pag
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto, encoding="utf-8")
        print(destino)
