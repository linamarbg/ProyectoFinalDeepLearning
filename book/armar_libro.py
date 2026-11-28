"""Reúne las páginas del informe en `book/_fuente/` y construye el Jupyter Book en `book/_build/html`.

Uso (desde la raíz del repositorio, con el venv del proyecto):
    python book/armar_libro.py            # arma y construye
    python book/armar_libro.py --publicar # además sube el HTML a la rama gh-pages del repositorio del sitio

El libro no copia texto a mano: toma cada página de su archivo en el repositorio, en la rama que esté
en el árbol de trabajo (normalmente `main`). La página de inicio termina con el commit del que salió.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
LIBRO = RAIZ / "book"
FUENTE = LIBRO / "_fuente"
SITIO = "https://github.com/camilomolinaguerrero-sudo/proyecto-final-dl-libro.git"

# destino en el libro -> archivo en el repositorio
PAGINAS = {
    "intro.md": "book/paginas/intro.md",
    "eda/01_problema_dataset.ipynb": "eda/01_problema_dataset.ipynb",
    "eda/02_eda_general.ipynb": "eda/02_eda_general.ipynb",
    "eda/03_eda_series.ipynb": "eda/03_eda_series.ipynb",
    "eda/decisiones_para_modelos.md": "eda/decisiones_para_modelos.md",
    "estado_arte/busqueda.md": "book/paginas/busqueda.md",
    "estado_arte/modelos_seleccionados.md": "literatura/modelos_seleccionados.md",
    "estado_arte/sintesis_y_equivalencia.md": "literatura/sintesis_y_equivalencia_camilo.md",
    "estado_arte/analisis_por_modelo.md": "literatura/analisis_por_modelo_lina.md",
    "resultados/capitulo5.md": "resultados/capitulo5_resultados_definitivos.md",
    "resultados/baseline.md": "estadistica/baseline_y_margen.md",
    "diseno/decisiones.md": "DECISIONES.md",
    "diseno/preregistro.md": "preregistro/borrador_preregistro.md",
    "diseno/estadistica.md": "estadistica/README.md",
    "anexos/reproducir.md": "book/paginas/reproducir.md",
    "anexos/protocolo_camilo.md": "literatura/protocolo_tamizaje_camilo.md",
    "anexos/protocolo_lina.md": "literatura/protocolo_tamizaje_lina.md",
    "figuras/diagrama_prisma.png": "literatura/diagrama_prisma.png",
    "e2/trazabilidad.md": "eda/resultados/trazabilidad_hallazgo_decision.md",
    "e2/top10.md": "literatura/top10_e2.md",
    "e2/preregistro.md": "preregistro/preregistro_e2.md",
    "e3/estandar.md": "experiments/estandar.md",
    "e3/protocolo.md": "experiments/protocolo.md",
    "e3/procedencia.md": "experiments/procedencia.md",
    "e3/design_log.md": "experiments/design_log.md",
    "e3/lipschitz.md": "experiments/lipschitz.md",
    "e3/novedad.md": "experiments/novedad.md",
    "e3/tabla_maestra.md": "experiments/tabla_maestra.md",
    "e3/determinismo.md": "experiments/determinismo.md",
    "e3/declaracion.md": "book/paginas/declaracion_e3.md",
    "e3/conjuntos_adicionales.md": "preregistro/conjuntos_adicionales.md",
    "e3/semillas_10.md": "resultados/semillas_e3/comparacion_10/resumen.md",
    "e3/model_card.md": "MODEL_CARD.md",
    "e3/data_statement.md": "DATA_STATEMENT.md",
    "e3/artefactos.md": "artifacts/README.md",
    "e3/dashboard.md": "dashboard/README.md",
}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=RAIZ, text=True).strip()


def traer(origen: str, destino: Path) -> str:
    """Copia un archivo del árbol de trabajo. Devuelve su procedencia."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RAIZ / origen, destino)
    return f"`{git('rev-parse', '--abbrev-ref', 'HEAD')}` @ {git('log', '-1', '--format=%h', '--', origen)}"


def leer_csv(ruta: str) -> pd.DataFrame:
    return pd.read_csv(RAIZ / ruta)


def numero(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def tasa(x: float) -> str:
    """Tasa de aprendizaje como en el resto del libro: 1e-4, 3e-4, 1e-3."""
    m, e = f"{x:.0e}".split("e")
    return f"{m}e{int(e)}"


def pagina_piloto(r: pd.DataFrame) -> str:
    """Resumen del piloto desde los CSV de Lina; las referencias son las del mismo bloque (k4)."""
    m = leer_csv("resultados/piloto_metricas_por_corrida.csv")
    e = leer_csv("resultados/busqueda_elegidas.csv").set_index("modelo")
    orden = ["cnn", "mlp", "lstm", "lineal"]
    filas = ["| Modelo | Configuración | Parámetros | MAE | RMSE | MASE | AUC | Entrenamiento (s) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mod in orden:
        g = m[m.modelo == mod]
        c = e.loc[mod]
        conf = (f"{int(c.unidades)} unid., {int(c.capas)} capas, dropout {numero(c.abandono, 1)}, "
                f"tasa {tasa(c.tasa_aprendizaje)}" if mod != "lineal" else f"tasa {tasa(c.tasa_aprendizaje)}")
        celdas = [f"{numero(g[x].mean())} ± {numero(g[x].std(ddof=1))}" for x in ("mae", "rmse", "mase", "auc")]
        n = f"{int(g.parametros.iloc[0]):,}".replace(",", ".")
        filas.append(f"| {mod} | {conf} | {n} | " + " | ".join(celdas) + f" | {g.segundos_entrenamiento.mean():.0f} |")
    k4 = r[r.pliegue == "k4"].set_index("modelo")
    med = m.groupby("modelo").mae.mean()
    mejor = med[["cnn", "mlp", "lstm"]].min()
    return f"""## Piloto

Configuraciones elegidas por la búsqueda (`resultados/busqueda_elegidas.csv`) y métricas de las
5 semillas en el bloque externo de k4 (`resultados/piloto_metricas_por_corrida.csv`), media ± desviación
estándar entre semillas. GPU Tesla T4.

{chr(10).join(filas)}

En el mismo bloque, la mediana del entrenamiento tiene un MAE de {numero(k4.loc['mediana_entrenamiento'].mae)} y la
persistencia de {numero(k4.loc['persistencia'].mae)} (`resultados/referencias_validacion.csv`, pliegue k4).

**Lo que muestra el piloto.**

- Las tres redes quedan muy cerca entre sí: entre la mejor y la peor hay
  {numero(med[['cnn', 'mlp', 'lstm']].max() - mejor)} de MAE, menos que el margen δ = 0,0032.
- Las tres superan a la referencia lineal, por {numero(med['lineal'] - med[['cnn', 'mlp', 'lstm']].max())} a
  {numero(med['lineal'] - mejor)} de MAE, y a la mediana del entrenamiento por
  {numero(k4.loc['mediana_entrenamiento'].mae - med[['cnn', 'mlp', 'lstm']].max())} a {numero(k4.loc['mediana_entrenamiento'].mae - mejor)}.
- La ventaja no se repite en RMSE ni en AUC, donde la lineal queda a la par de las redes.
- La búsqueda eligió en las tres redes la configuración más grande del espacio (128 unidades o filtros y
  el máximo de capas). El espacio quedó corto por arriba, y así se declara como limitación; el
  Entregable 2 puede ampliarlo.
"""


def pagina_resultados() -> str:
    r = leer_csv("resultados/referencias_validacion.csv")
    r = r[r["modelo"].isin(["persistencia", "ingenuo_estacional", "mediana_entrenamiento"])]
    filas = ["| Referencia | Pliegue | Filas | MAE | RMSE | MASE | AUC de interrupción |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for f in r.itertuples():
        auc = numero(f.auc)
        n = f"{f.filas:,}".replace(",", ".")
        filas.append(f"| {f.modelo} | {f.pliegue} | {n} | {numero(f.mae)} | {numero(f.rmse)} | "
                     f"{numero(f.mase)} | {auc} |")
    tabla = "\n".join(filas)

    def mae(modelo: str) -> str:
        return numero(r[(r.modelo == modelo) & (r.pliegue == "todos")].mae.iloc[0])

    auc_mediana = numero(r[(r.modelo == "mediana_entrenamiento") & (r.pliegue == "todos")].auc.iloc[0])
    piloto = pagina_piloto(r)
    return f"""# Piloto y referencias en validación

Estas cifras son anteriores a la corrida definitiva y no son confirmatorias. El piloto fijó el número
de ejecuciones (8 semillas), y las referencias en validación fijaron el margen δ. Los resultados
confirmatorios sobre 2025 están en las dos secciones anteriores.

{piloto}

## Referencias ingenuas en validación

Son el piso que cualquier red debe superar. Se calculan sobre los cuatro bloques de validación de
origen móvil (k1 a k4); ninguna lee la prueba de 2025.

- **persistencia:** la tasa de la semana siguiente repite la de la semana actual.
- **ingenuo_estacional:** repite el objetivo de hace 52 semanas; si no existe, usa la persistencia.
- **mediana_entrenamiento:** un pronóstico constante, la mediana del entrenamiento de cada bloque.
  Sirve de contexto para el margen δ.

{tabla}

Fuente: `resultados/referencias_validacion.csv`, que escribe `src/referencias.py`. El MASE usa la
escala de cada pliegue, y «todos» junta los cuatro bloques.

**Lo que muestra la tabla.** Con todos los bloques, la persistencia tiene un MAE de {mae('persistencia')}
y el ingenuo estacional de {mae('ingenuo_estacional')}: repetir la semana actual pronostica mejor que
repetir la del año anterior. Pero el menor MAE no es de ninguna de las dos. Es de la mediana del
entrenamiento, con {mae('mediana_entrenamiento')}, un pronóstico constante que no usa ninguna
variable. Como el MAE premia acercarse a la mediana, una red que no supere ese valor no aporta
información útil sobre el nivel, aunque supere a la persistencia.

La mediana no sirve para detectar interrupciones. Da el mismo pronóstico a todas las filas de un
bloque, así que su AUC es 0,5 por construcción. Al juntar los bloques baja a {auc_mediana}, porque
cada bloque tiene su propia mediana. En AUC, la referencia es la persistencia, con
{numero(r[(r.modelo == 'persistencia') & (r.pliegue == 'todos')].auc.iloc[0])}.
"""


def armar() -> None:
    # La tabla maestra se recalcula con los archivos de la rama antes de copiarla.
    subprocess.run([sys.executable, str(RAIZ / "experiments" / "tabla_maestra.py")], check=True, capture_output=True)
    if FUENTE.exists():
        shutil.rmtree(FUENTE)
    FUENTE.mkdir()
    for nombre in ("_config.yml", "_toc.yml"):
        shutil.copyfile(LIBRO / nombre, FUENTE / nombre)
    procedencia = {}
    for destino, origen in PAGINAS.items():
        procedencia[origen] = traer(origen, FUENTE / destino)
    if (RAIZ / "eda" / "figuras").exists():
        shutil.copytree(RAIZ / "eda" / "figuras", FUENTE / "eda" / "figuras")
    (FUENTE / "resultados").mkdir(exist_ok=True)
    (FUENTE / "resultados" / "resultados.md").write_text(pagina_resultados(), encoding="utf-8")
    sys.path.insert(0, str(LIBRO))
    import capitulo_e2  # las páginas del Entregable 2 se generan desde sus archivos de resultados
    import capitulo_e3  # y las del Entregable 3, con las secciones sin resultados marcadas como pendientes
    for destino, texto in {**capitulo_e2.paginas(), **capitulo_e3.paginas()}.items():
        (FUENTE / destino).parent.mkdir(parents=True, exist_ok=True)
        (FUENTE / destino).write_text(texto, encoding="utf-8")
    for csv in ("resultados/referencias_validacion.csv", "resultados/piloto_metricas_por_corrida.csv",
                "resultados/busqueda_elegidas.csv"):
        procedencia[csv] = f"`{git('rev-parse', '--abbrev-ref', 'HEAD')}` @ {git('log', '-1', '--format=%h', '--', csv)}"
    lineas = ["", "## Procedencia de esta versión", "",
              f"Construida desde la rama `{git('rev-parse', '--abbrev-ref', 'HEAD')}` "
              f"@ {git('rev-parse', '--short', 'HEAD')}.", "",
              "| Archivo | Tomado de |", "| --- | --- |"]
    lineas += [f"| `{o}` | {p} |" for o, p in procedencia.items() if not o.startswith("book/")]
    with open(FUENTE / "intro.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


def construir() -> None:
    jb = Path(sys.executable).with_name("jupyter-book")
    subprocess.run([str(jb), "build", str(FUENTE), "--path-output", str(LIBRO)], check=True)


def publicar() -> None:
    ghp = shutil.which("ghp-import") or str(Path(sys.executable).with_name("ghp-import"))
    html = LIBRO / "_build" / "html"
    subprocess.run(["git", "-C", str(RAIZ), "remote", "remove", "sitio"], capture_output=True)
    subprocess.run(["git", "-C", str(RAIZ), "remote", "add", "sitio", SITIO], check=True)
    subprocess.run([ghp, "-n", "-p", "-f", "-r", "sitio", "-b", "gh-pages",
                    "-m", f"Libro desde {git('rev-parse', '--short', 'HEAD')}", str(html)], cwd=RAIZ, check=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--publicar", action="store_true")
    args = a.parse_args()
    armar()
    construir()
    if args.publicar:
        publicar()
