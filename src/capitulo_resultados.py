"""Escribe la sección confirmatoria del capítulo 5 a partir de los archivos de resultados.

Uso, desde la raíz del repositorio:
    python3 src/capitulo_resultados.py

Lee `resultados/comparacion_definitiva/` (salida de `estadistica/ejecutar_comparacion.py`),
`resultados/definitiva_metricas_por_corrida.csv` y `resultados/evaluaciones_prueba.csv`, y escribe
`resultados/capitulo5_resultados_definitivos.md`. Ninguna cifra del texto se escribe a mano: todas
salen de esos archivos, así que si la comparación se repite, el capítulo se regenera igual.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "resultados"
COMPARACION = RESULTADOS / "comparacion_definitiva"
SALIDA = RESULTADOS / "capitulo5_resultados_definitivos.md"

REDES = ["cnn", "mlp", "lstm"]
REFERENCIAS = ["lineal", "mediana_entrenamiento", "persistencia", "ingenuo_estacional"]
NOMBRES = {"cnn": "CNN", "mlp": "MLP", "lstm": "LSTM", "lineal": "Lineal",
           "mediana_entrenamiento": "Mediana del entrenamiento", "persistencia": "Persistencia",
           "ingenuo_estacional": "Ingenuo estacional"}


def num(x: float, d: int = 4) -> str:
    """Número con coma decimal, como en el resto del libro."""
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def pval(p: float) -> str:
    """p exacto con tres decimales, o una cota cuando es muy pequeño."""
    if p < 0.0001:
        return "< 0,0001"
    return num(p, 4 if p < 0.001 else 3)


def intervalo(texto: str, d: int = 4) -> str:
    a, b = ast.literal_eval(texto)
    return f"[{num(a, d)}; {num(b, d)}]"


def entero(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", ".")


def cargar() -> dict:
    return {
        "tabla": pd.read_csv(COMPARACION / "tabla_comparativa.csv").set_index("modelo"),
        "pares": pd.read_csv(COMPARACION / "comparaciones_pareadas.csv"),
        "refs": pd.read_csv(COMPARACION / "frente_a_referencias.csv"),
        "friedman": json.loads((COMPARACION / "friedman.json").read_text(encoding="utf-8")),
        "residuos": json.loads((COMPARACION / "residuos.json").read_text(encoding="utf-8")),
        "varianza": json.loads((COMPARACION / "varianza.json").read_text(encoding="utf-8")),
        "baseline": json.loads((COMPARACION / "baseline.json").read_text(encoding="utf-8")),
        "corridas": pd.read_csv(RESULTADOS / "definitiva_metricas_por_corrida.csv"),
        "evaluaciones": pd.read_csv(RESULTADOS / "evaluaciones_prueba.csv"),
    }


def seccion_corrida(d: dict) -> str:
    c, e = d["corridas"], d["evaluaciones"]
    hashes, commits = e["hash_prueba"].unique(), e["commit"].unique()
    assert len(hashes) == 1 and len(commits) == 1, "las evaluaciones no comparten hash y commit"
    assert set(c["corrida"]) == set(e["corrida"]), "hay evaluaciones sin métricas o al revés"
    por_modelo = c.groupby("modelo").size()
    semillas = sorted(c["semilla"].unique())
    return f"""## Corrida definitiva

Se entrenaron {len(c)} modelos: {len(por_modelo)} familias ({', '.join(NOMBRES[m] for m in ['lineal'] + REDES)})
con las semillas {semillas[0]} a {semillas[-1]}, cada una con la configuración que eligió la búsqueda. Cada corrida
siguió las dos etapas preregistradas: primero fijó la mejor época E con parada temprana, y después
reentrenó desde cero con todo el entrenamiento (hasta 2024-10-21) durante E épocas. Ese segundo modelo
evaluó 2025 una sola vez.

Las {len(e)} evaluaciones quedaron registradas en `resultados/evaluaciones_prueba.csv` antes de ocurrir.
Todas citan el mismo conjunto de prueba (hash `{hashes[0][:12]}…`) y el mismo commit, `{commits[0]}`, el del
cierre del preregistro. Ninguna corrida falló y ninguna se repitió. Las referencias ingenuas se
calcularon sobre las mismas filas de 2025 con `src/referencias.py --prueba`.
"""


def seccion_tabla(d: dict) -> str:
    t = d["tabla"]
    filas = ["| Modelo | Corridas | MAE (media ± DE) | IC 95 % del MAE | RMSE | MASE | AUC de interrupción | "
             "Parámetros | Entrenamiento (s) | Inferencia (s) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m in REDES + REFERENCIAS:
        r = t.loc[m]
        if r.corridas > 1:
            mae = f"{num(r.mae_media)} ± {num(r.mae_de)}"
            ic = f"[{num(r.mae_ic_inf)}; {num(r.mae_ic_sup)}]"
            costo = f"{entero(r.parametros)} | {entero(r.seg_entrenamiento)} | {num(r.seg_inferencia, 2)}"
        else:
            mae, ic, costo = num(r.mae_media), "—", "— | — | —"
        filas.append(f"| {NOMBRES[m]} | {int(r.corridas)} | {mae} | {ic} | {num(r.rmse_media)} | "
                     f"{num(r.mase_media)} | {num(r.auc_interrupcion_media)} | {costo} |")
    return f"""## Tabla de resultados en 2025

Media y desviación estándar entre semillas; el intervalo es t al 95 % entre las 8 semillas. Las
referencias ingenuas son deterministas y tienen una sola corrida. El tiempo de entrenamiento es el de la
segunda etapa en una Tesla T4. Fuente: `resultados/comparacion_definitiva/tabla_comparativa.csv`.

{chr(10).join(filas)}
"""


def seccion_redes(d: dict) -> str:
    p, f, v = d["pares"], d["friedman"], d["varianza"]
    filas = ["| Par (a − b) | Diferencia de MAE | IC 95 % (t) | Wilcoxon p | Wilcoxon p Holm | t p Holm | "
             "DM-HLN p Holm | TOST p | P(dentro de ±δ) | δ de Cliff |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in p.itertuples():
        filas.append(f"| {NOMBRES[r.a]} − {NOMBRES[r.b]} | {num(r.semillas_dif_media)} | {intervalo(r.semillas_ic_t)} | "
                     f"{pval(r.semillas_wilcoxon_p)} | {pval(r.semillas_wilcoxon_p_holm)} | {pval(r.semillas_t_p_holm)} | "
                     f"{pval(r.dm_p_holm)} | {pval(r.semillas_tost_p)} | {num(r.semillas_rope_p_rope, 3)} | "
                     f"{num(r.semillas_cliff_delta, 3)} |")
    fs, fw, an = f["bloques_semillas"], f["bloques_semanas"], f["anova_medidas_repetidas"]
    rangos = ", ".join(f"{NOMBRES[m]} {num(x, 3)}" for m, x in sorted(fs["rangos_medios"].items(), key=lambda kv: kv[1]))
    max_dif = p["semillas_dif_media"].abs().max()
    delta = d["baseline"]["delta"]
    mde = p["semillas_mde"].max()
    pot = p["semillas_potencia_para_delta"].min()
    dm_crudo = p.loc[p["dm_p"].idxmin()]
    return f"""## Pregunta 1: ¿difieren las tres redes entre sí?

**No.** Ninguna diferencia es significativa con la prueba principal, y las tres son equivalentes dentro
del margen preregistrado δ = {num(delta)}.

{chr(10).join(filas)}

Diferencia `a − b` del MAE medio; negativa si `a` tiene menor error. La prueba principal es el Wilcoxon de
rangos con signo sobre las 8 semillas, con Holm sobre los 3 pares; la t pareada es la sensibilidad y el
Diebold-Mariano con la corrección HLN compara la pérdida de las 52 semanas. Fuente:
`resultados/comparacion_definitiva/comparaciones_pareadas.csv`.

- **Diferencias mínimas.** La mayor diferencia media entre dos redes es {num(max_dif)}, el
  {max_dif / delta * 100:.0f} % de δ. Ningún p ajustado baja de 0,05 con ninguna de las tres pruebas. El menor p sin
  ajustar es el del Diebold-Mariano {NOMBRES[dm_crudo.a]} − {NOMBRES[dm_crudo.b]} ({pval(dm_crudo.dm_p)}), que con Holm
  sube a {pval(dm_crudo.dm_p_holm)}.
- **Prueba global.** El Friedman con las semillas como bloques da χ² = {num(fs['chi2'], 2)} y p = {pval(fs['p'])}
  (W de Kendall = {num(fs['kendall_W'], 3)}; rangos medios: {rangos}). Con las semanas como bloques da
  p = {pval(fw['p'])}, y ningún par del Nemenyi es significativo. El ANOVA de medidas repetidas da
  F = {num(an['F'], 2)} y p = {pval(an['p'])}.
- **Equivalencia.** El TOST rechaza en los tres pares que la diferencia salga de ±δ, y la probabilidad
  posterior de quedar dentro de ±δ es prácticamente 1 (la menor es {num(p['semillas_rope_p_rope'].min(), 5)}). No es solo falta de
  evidencia: el diseño detecta diferencias desde {num(mde)} de MAE, el {mde / delta * 100:.0f} % de δ, con una
  potencia para δ de {num(pot, 2)} en los tres pares.
- **Semillas frente a modelos.** La varianza entre semillas es {num(v['var_entre_semillas'] / v['var_entre_modelos'], 1)} veces la
  varianza entre modelos; elegir la red explica el {v['frac_entre_modelos'] * 100:.0f} % de la variación del MAE
  (`varianza.json`).
"""


def seccion_referencias(d: dict) -> str:
    r, t = d["refs"].rename(columns={"delta_mae_%": "reduccion"}), d["tabla"]
    delta = d["baseline"]["delta"]
    filas = ["| Red | Referencia | Diferencia de MAE | IC 95 % (bootstrap por bloques) | Reducción del MAE | p Holm |",
             "| --- | --- | --- | --- | --- | --- |"]
    orden = {m: i for i, m in enumerate(REFERENCIAS)}
    for x in sorted(r.itertuples(), key=lambda x: (orden[x.referencia], REDES.index(x.red))):
        filas.append(f"| {NOMBRES[x.red]} | {NOMBRES[x.referencia]} | {num(x.dif_media)} | {intervalo(x.ic_dif_bloques)} | "
                     f"{num(x.reduccion, 1)} % | {pval(x.p_holm)} |")

    def rango(ref: str, col: str) -> tuple[float, float]:
        s = r[r.referencia == ref][col]
        return s.min(), s.max()

    pct = {ref: rango(ref, "reduccion") for ref in REFERENCIAS}
    dif = {ref: (-r[r.referencia == ref].dif_media).agg(["min", "max"]) for ref in REFERENCIAS}
    return f"""## Pregunta 2: ¿superan las redes a las referencias?

**Sí, a las cuatro.** Las doce comparaciones de las tres redes contra las cuatro referencias son
significativas con Holm, y todas las mejoras superan δ.

{chr(10).join(filas)}

Diebold-Mariano con la corrección HLN sobre la pérdida semanal de 2025 (52 semanas), promediando las 8
semillas de cada red; Holm sobre las doce comparaciones. Fuente:
`resultados/comparacion_definitiva/frente_a_referencias.csv`.

- **Frente a la mediana del entrenamiento**, el piso de MAE preregistrado, el error baja entre
  {num(dif['mediana_entrenamiento']['min'])} y {num(dif['mediana_entrenamiento']['max'])}, unas
  {dif['mediana_entrenamiento']['min'] / delta:.0f} veces δ ({num(pct['mediana_entrenamiento'][0], 1)} % a
  {num(pct['mediana_entrenamiento'][1], 1)} %).
- **Frente a la persistencia y el ingenuo estacional** las reducciones son de {num(pct['persistencia'][0], 1)} % a
  {num(pct['persistencia'][1], 1)} % y de {num(pct['ingenuo_estacional'][0], 1)} % a
  {num(pct['ingenuo_estacional'][1], 1)} %.
- **Frente a la referencia lineal**, que usa las mismas entradas sin capas ocultas, la mejora es menor
  pero clara: {num(dif['lineal']['min'])} a {num(dif['lineal']['max'])} de MAE
  ({num(pct['lineal'][0], 1)} % a {num(pct['lineal'][1], 1)} %), entre {num(dif['lineal']['min'] / delta, 1)} y
  {num(dif['lineal']['max'] / delta, 1)} veces δ. Es lo que aporta la no linealidad con las mismas variables.
"""


def seccion_secundarias(d: dict) -> str:
    t, res = d["tabla"], d["residuos"]
    lb = {m: min(x["p"] for x in res[m]["ljung_box"]) for m in REDES + ["lineal"]}
    bds = {m: min(x["p"] for x in res[m]["bds"]) for m in REDES + ["lineal"]}
    auc = t.loc[REDES + ["lineal"], "auc_interrupcion_media"]
    rmse = t.loc[REDES + ["lineal"], "rmse_media"]
    sesgo = t.loc[REDES, "sesgo_media"]
    return f"""## Métricas secundarias y diagnóstico de residuos

Las métricas secundarias no sustentan conclusiones confirmatorias; se reportan para describir el
resultado.

- **La ventaja de las redes está en el MAE, no en el RMSE ni en el AUC.** En RMSE las cuatro quedan entre
  {num(rmse.min())} y {num(rmse.max())}, y la lineal ({num(rmse['lineal'])}) a la par de las redes. En AUC de
  interrupción la lineal tiene la media más alta ({num(auc['lineal'])}) y las redes van de
  {num(auc[REDES].min())} a {num(auc[REDES].max())}. El piloto ya mostraba ese patrón.
- **Sesgo.** El error medio `y − ŷ` de las redes es positivo, de {num(sesgo.min(), 3)} a {num(sesgo.max(), 3)}:
  en promedio subestiman la tasa. No es un error de nivel: el MAE lleva el pronóstico hacia la mediana
  condicional, así que el residuo típico queda cerca de cero, y la media sube por la cola derecha de los
  residuos: corredores y semanas con tasas mucho más altas de lo pronosticado.
- **Residuos.** Sobre el residuo medio de cada semana de 2025, el Ljung-Box no rechaza independencia en ningún rezago
  (menor p entre 1, 4, 8 y 13 semanas: {', '.join(f'{NOMBRES[m]} {pval(lb[m])}' for m in lb)}), y el BDS
  tampoco encuentra dependencia no lineal (menor p: {', '.join(f'{NOMBRES[m]} {pval(bds[m])}' for m in bds)}).
  No queda estructura temporal evidente en el residuo semanal (`residuos.json`).
"""


def seccion_lectura(d: dict) -> str:
    t = d["tabla"]
    costo = t.loc[REDES, ["seg_entrenamiento", "parametros"]]
    rapida = costo.seg_entrenamiento.idxmin()
    lenta = costo.seg_entrenamiento.idxmax()
    mejor_modelo = t.loc[REDES, "mae_media"].idxmin()
    med, lin, mejor = t.loc["mediana_entrenamiento", "mae_media"], t.loc["lineal", "mae_media"], t.loc[REDES, "mae_media"].min()
    fraccion_lineal = (med - lin) / (med - mejor)
    return f"""## Lectura del resultado

1. **Las redes sirven, pero ninguna arquitectura gana.** Las tres reducen el error frente a todas las
   referencias por bastante más que δ, y entre ellas son equivalentes. Para este problema importa usar
   una red no lineal con la historia de 52 semanas, no qué tipo de red.
2. **Baseline y costo.** El baseline es el mejor modelo según la métrica primaria: la {NOMBRES[mejor_modelo]}, con
   un MAE de {num(t.loc[mejor_modelo, 'mae_media'])} (IC 95 % [{num(t.loc[mejor_modelo, 'mae_ic_inf'])}; {num(t.loc[mejor_modelo, 'mae_ic_sup'])}]).
   Como las tres redes son equivalentes dentro de δ, el costo sirve para elegir una referencia práctica: la
   {NOMBRES[rapida]} entrena en {entero(costo.loc[rapida, 'seg_entrenamiento'])} s con {entero(costo.loc[rapida, 'parametros'])} parámetros,
   frente a {entero(costo.loc[lenta, 'seg_entrenamiento'])} s y {entero(costo.loc[lenta, 'parametros'])} de la {NOMBRES[lenta]}.
   Es la opción barata, no el baseline.
3. **El margen que queda parece pequeño.** De la reducción del MAE que logra la mejor red frente a la
   mediana del entrenamiento, la lineal ya consigue el {fraccion_lineal * 100:.0f} %. Que tres arquitecturas
   tan distintas lleguen al mismo error sugiere que el límite está en la información de las entradas, no
   en la capacidad del modelo; es una interpretación, no una prueba.

## Amenazas a la validez

- **Un solo año de prueba.** 2025 es un único período de 52 semanas; el resultado vale para ese año.
- **2025 no era una prueba ciega.** Ya se había usado en el curso de Machine Learning y el EDA comparó sus
  distribuciones (preregistro, sección 9). Ninguna decisión de modelado usó esas cifras.
- **El espacio de búsqueda quedó corto por arriba.** La búsqueda eligió la configuración más grande en las
  tres redes, así que pueden existir configuraciones mejores; está declarado como limitación.
- **Alcance de la inferencia.** Las pruebas por semanas trabajan con la pérdida semanal, que ya agrega la
  correlación entre corredores dentro de cada semana. Pero la inferencia vale para los corredores de este
  panel; no dice cómo le iría a un corredor nuevo.
"""


def armar(d: dict | None = None) -> str:
    d = d or cargar()
    partes = ["# 5. Resultados confirmatorios en 2025",
              "*Generado por `src/capitulo_resultados.py` desde `resultados/`; no se edita a mano.*",
              seccion_corrida(d), seccion_tabla(d), seccion_redes(d), seccion_referencias(d),
              seccion_secundarias(d), seccion_lectura(d)]
    return "\n\n".join(p.strip() for p in partes) + "\n"


def main() -> int:
    SALIDA.write_text(armar(), encoding="utf-8")
    print(f"escrito {SALIDA.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
