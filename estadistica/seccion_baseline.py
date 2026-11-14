"""Secciones 5.2 y 5.3 del enunciado: ranking, baseline y margen de mejora para modelos avanzados.

Uso (desde la raíz del repositorio):
    python estadistica/seccion_baseline.py

Lee `resultados/comparacion_definitiva/` (la comparación preregistrada sobre 2025) y escribe
`estadistica/baseline_y_margen.md`. Ninguna cifra se escribe a mano: cada una sale de esos archivos.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
ENTRADA = RAIZ / "resultados" / "comparacion_definitiva"
SALIDA = RAIZ / "estadistica" / "baseline_y_margen.md"
REDES = ["cnn", "mlp", "lstm"]
NOMBRE = {"cnn": "CNN", "mlp": "MLP", "lstm": "LSTM", "lineal": "Lineal",
          "mediana_entrenamiento": "Mediana del entrenamiento", "persistencia": "Persistencia",
          "ingenuo_estacional": "Ingenuo estacional"}


def n(x: float, d: int = 4) -> str:
    """Número con coma decimal y punto de miles."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def generar() -> str:
    t = pd.read_csv(ENTRADA / "tabla_comparativa.csv").set_index("modelo")
    c = pd.read_csv(ENTRADA / "comparaciones_pareadas.csv")
    b = json.load(open(ENTRADA / "baseline.json", encoding="utf-8"))
    red = pd.DataFrame(b["reducciones"]).set_index("modelo")
    delta, mde = b["delta"], b["mde_entre_semillas"]
    base = b["modelo"]
    orden = t.loc[REDES].sort_values("mae_media").index.tolist()
    peor = orden[-1]

    def par(x: str, y: str) -> pd.Series:
        f = c[((c.a == x) & (c.b == y)) | ((c.a == y) & (c.b == x))].iloc[0]
        return f

    filas = ["| Puesto | Modelo | MAE (media ± DE) | IC 95 % | ΔMAE vs. mejor | ΔMAE vs. peor | ΔRMSE vs. mejor | "
             "ΔRMSE vs. peor | Parámetros | Entrenamiento (s) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for i, m in enumerate(orden, 1):
        r, rr = t.loc[m], red.loc[m]
        filas.append(f"| {i} | {NOMBRE[m]} | {n(r.mae_media)} ± {n(r.mae_de)} | [{n(r.mae_ic_inf)}; {n(r.mae_ic_sup)}] | "
                     f"{n(rr['delta_mae_vs_mejor_%'], 2)} % | {n(rr['delta_mae_vs_peor_%'], 2)} % | "
                     f"{n(rr['delta_rmse_vs_mejor_%'], 2)} % | {n(rr['delta_rmse_vs_peor_%'], 2)} % | "
                     f"{n(r.parametros, 0)} | {n(r.seg_entrenamiento, 0)} |")
    ranking = "\n".join(filas)

    efectos = ["| Par | Diferencia de MAE | d de Cohen pareada | r rango-biserial | δ de Cliff | Wilcoxon p (Holm) |",
               "| --- | --- | --- | --- | --- | --- |"]
    for m in orden[1:]:
        f = par(base, m)
        signo = 1 if f.a == base else -1
        efectos.append(f"| {NOMBRE[base]} − {NOMBRE[m]} | {n(signo * f.semillas_dif_media)} | {n(signo * f.semillas_cohen_dz, 2)} | "
                       f"{n(signo * f.semillas_rango_biserial, 2)} | {n(signo * f.semillas_cliff_delta, 2)} | "
                       f"{n(f.semillas_wilcoxon_p_holm, 2)} |")
    efectos = "\n".join(efectos)

    mae_b = b["mae_media"]
    umbral_detectable, umbral_relevante = mae_b - mde, mae_b - delta
    mlp, cnn, lstm = t.loc["mlp"], t.loc["cnn"], t.loc["lstm"]
    med, lin = t.loc["mediana_entrenamiento"], t.loc["lineal"]
    fraccion_lineal = (med.mae_media - lin.mae_media) / (med.mae_media - mae_b)

    return f"""# 5.2-5.3 Ranking, baseline y margen de mejora

*Generado por `estadistica/seccion_baseline.py` desde `resultados/comparacion_definitiva/`; no se edita a
mano. Cubre las secciones 5.2 y 5.3 del enunciado; las pruebas están en el capítulo anterior.*

## Ranking de los tres modelos base

Orden por la métrica primaria, el MAE medio de 2025 entre las 8 semillas. Las reducciones relativas son
(ref − modelo)/ref × 100, frente al mejor y al peor de los tres; un valor negativo indica más error que la
referencia. El tiempo es el de entrenar la segunda etapa en una Tesla T4.

{ranking}

El orden no tiene respaldo estadístico. Entre la primera y la última red hay {n(red.loc[base, 'delta_mae_vs_peor_%'], 2)} % de
MAE, y ninguna comparación es significativa (capítulo anterior). Los tamaños de efecto frente al mejor
modelo son pequeños y van en sentidos que el Wilcoxon no distingue de cero:

{efectos}

**Precisión frente a costo y complejidad.** El aumento de complejidad no compra precisión:

- La MLP queda a {n(abs(red.loc['mlp', 'delta_mae_vs_mejor_%']), 2)} % del MAE de la CNN, con {n(mlp.parametros / cnn.parametros * 100, 0)} % de sus
  parámetros y {n(mlp.seg_entrenamiento / cnn.seg_entrenamiento * 100, 0)} % de su tiempo de entrenamiento.
- La LSTM tiene {n(lstm.parametros / mlp.parametros, 1)} veces los parámetros de la MLP y entrena
  {n(lstm.seg_entrenamiento / mlp.seg_entrenamiento, 1)} veces más lento, sin mejorar el MAE.
- En RMSE el orden se invierte: la LSTM tiene el menor RMSE. La diferencia también es menor que 1 %.

## Baseline

**El baseline es la {NOMBRE[base]}: MAE de {n(mae_b)} ± {n(b['mae_de'])} en 2025, con IC 95 % de
{n(b['mae_ic95_t'][0])} a {n(b['mae_ic95_t'][1])}** (t entre 8 semillas). Es el mejor modelo base por la
métrica primaria, como pide la sección 5.3 del enunciado.

La MLP y la LSTM son equivalentes a la CNN dentro de δ (TOST), así que el nivel de error del baseline no
depende de la arquitectura: cualquiera de las tres lo reproduce. Para un modelo de referencia barato en
el Entregable 2, la MLP alcanza el mismo nivel con una fracción del costo. El umbral de abajo se mide
siempre contra el MAE de la CNN.

## Umbral de mejora para modelos avanzados

Un modelo avanzado, evaluado con el mismo protocolo (8 semillas, misma partición y la misma prueba de
2025), debe cumplir dos umbrales frente al baseline:

| Criterio | Diferencia de MAE | MAE que debe alcanzar | Reducción relativa |
| --- | --- | --- | --- |
| Estadísticamente distinguible | {n(mde)} | ≤ {n(umbral_detectable)} | {n(mde / mae_b * 100, 2)} % |
| Prácticamente relevante (δ) | {n(delta)} | ≤ {n(umbral_relevante)} | {n(delta / mae_b * 100, 2)} % |

- **Distinguible.** {n(mde)} es la diferencia mínima detectable con 8 semillas, con α = 0,05 y potencia
  0,80, a partir de la mayor desviación de las diferencias pareadas entre los modelos base
  (`baseline.json`). Por debajo, una mejora no se distinguiría del ruido entre semillas.
- **Relevante.** δ = {n(delta)} es el margen preregistrado: el 1 % del MAE de la mejor referencia ingenua en
  validación. El criterio que manda es este, porque es {n(delta / mde, 1)} veces mayor que el detectable.
  Un modelo avanzado es una contribución si su MAE en 2025 queda en {n(umbral_relevante)} o menos y la
  diferencia con la CNN es significativa con la misma inferencia del capítulo 4.

## Contraste con una cota de referencia

Para este panel no hay una estimación de ruido irreducible ni un pronóstico operativo con el que
comparar. El contraste disponible son las referencias:

- Sin usar ninguna variable, la mediana del entrenamiento logra un MAE de {n(med.mae_media)}. El baseline baja
  {n(med.mae_media - mae_b)} desde ahí.
- La referencia lineal, con las mismas entradas y sin capas ocultas, logra {n(lin.mae_media)}. Ya recorre el
  {n(fraccion_lineal * 100, 0)} % del camino entre la mediana y el baseline.

Lo que queda por ganar con más capacidad sobre las mismas entradas parece pequeño frente a lo que ya
ganó la no linealidad. Un modelo avanzado probablemente necesite información nueva (otras variables, otra
escala espacial) más que una arquitectura más grande. Esto es una interpretación, no una prueba.

## Conclusión

- **Significativo frente a relevante.** Frente a las cuatro referencias, las tres redes mejoran de forma
  significativa y relevante (más que δ). Entre ellas no hay una diferencia significativa ni relevante, y el
  TOST las da por equivalentes.
- **Complejidad.** Pasar de {n(mlp.parametros, 0)} a {n(lstm.parametros, 0)} parámetros y de {n(mlp.seg_entrenamiento, 0)} s a
  {n(lstm.seg_entrenamiento, 0)} s de entrenamiento no reduce el error.
- **Baseline y margen.** El baseline es la CNN, con un MAE de {n(mae_b)} en 2025. Un modelo avanzado debe
  llegar a un MAE de {n(umbral_relevante)} o menos ({n(delta / mae_b * 100, 2)} % menos error) para representar una
  mejora relevante.
"""


def main() -> None:
    SALIDA.write_text(generar(), encoding="utf-8")
    print(SALIDA)


if __name__ == "__main__":
    main()
