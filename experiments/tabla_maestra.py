"""Tabla maestra de experimentos: qué se corrió, con qué y dónde está cada resultado.

Uso:
    python experiments/tabla_maestra.py     # escribe experiments/tabla_maestra.md y .csv

Las columnas de conteo (filas, modelos, semillas, GPU, commits) se leen de los archivos de resultados
del árbol de trabajo; no se escriben a mano. Si un archivo no está en la rama, el experimento queda
como pendiente. La lista de experimentos sí es manual: agregar uno es agregar una entrada a
`EXPERIMENTOS`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Experimento:
    id: str
    entregable: str
    pregunta: str
    archivo: str
    datos: str = "SIPSA-A"


EXPERIMENTOS = [
    Experimento("E1-1", "E1", "Búsqueda de hiperparámetros de MLP, LSTM y CNN", "resultados/busqueda_resultados.csv"),
    Experimento("E1-2", "E1", "Arquitectura del MLP, fase 1 (anchos y profundidades)", "resultados/arquitectura_mlp_fase1.csv"),
    Experimento("E1-3", "E1", "Arquitectura del MLP, fase 2", "resultados/arquitectura_mlp_fase2.csv"),
    Experimento("E1-4", "E1", "Tasa de aprendizaje del MLP elegido", "resultados/arquitectura_mlp_tasa.csv"),
    Experimento("E1-5", "E1", "Piloto: varianza entre semillas y número de ejecuciones", "resultados/piloto_metricas_por_corrida.csv"),
    Experimento("E1-6", "E1", "Referencias ingenuas en validación", "resultados/referencias_validacion.csv"),
    Experimento("E1-7", "E1", "Corrida definitiva en 2025 de los modelos del E1", "resultados/definitiva_metricas_por_corrida.csv"),
    Experimento("E2-1", "E2", "Tasa de aprendizaje de los modelos publicados", "resultados/publicados_tasa.csv"),
    Experimento("E2-2", "E2", "Corrida definitiva en 2025 de los 15 modelos", "estadistica/resultados_e2/metricas_por_corrida.csv"),
    Experimento("E2-3", "E2", "Error por segmentos (mercado, régimen, corredores nuevos)", "resultados/exploratorios_e2/segmentos.csv"),
    Experimento("E2-4", "E2", "Intervalos conformales por bloques semanales", "resultados/exploratorios_e2/conforme_por_corrida.csv"),
    Experimento("E2-5", "E2", "Costo y frente de Pareto", "resultados/exploratorios_e2/costo_pareto.csv"),
    Experimento("E2-6", "E2", "Robustez a perturbaciones e importancia de variables", "resultados/robustez_e2/robustez_interpretabilidad.csv"),
    Experimento("E2-7", "E2", "Sensibilidad sin la variable nacional", "resultados/sensibilidad_sin_nacional/metricas_por_corrida.csv"),
    Experimento("E2-8", "E2", "Réplica del TFT en Electricity", "resultados/replica_electricity/replica_s1.json", "Electricity"),
    Experimento("E2-9", "E2", "Limitación: error en semanas de interrupción frente al resto", "resultados/piloto_limitacion_e2.json"),
    Experimento("E3-1", "E3", "Desarrollo del modelo original y ablaciones (k1 a k3)", "resultados/original_desarrollo.csv"),
    Experimento("E3-2", "E3", "Tasa de aprendizaje del modelo original (k4, semilla 0)", "resultados/original_tasa.csv"),
    Experimento("E3-3", "E3", "Corrida definitiva del modelo original en 2025", "estadistica/resultados_e3/metricas_por_corrida.csv"),
    Experimento("E3-4", "E3", "Conjunto adicional ILINet", "resultados/conjuntos_adicionales/ilinet/metricas_por_corrida.csv", "ILINet"),
    Experimento("E3-5", "E3", "Conjunto adicional M4", "resultados/conjuntos_adicionales/m4/metricas_por_corrida.csv", "M4"),
    Experimento("E3-6", "E3", "Conjunto adicional Dominick", "resultados/conjuntos_adicionales/dominick/metricas_por_corrida.csv", "Dominick"),
    Experimento("E3-7", "E3", "Conformal adaptativo y calibración de los intervalos", "estadistica/resultados_e3_incertidumbre/conformal_por_corrida.csv"),
]


def _unicos(t: pd.DataFrame, columna: str) -> str:
    if columna not in t:
        return ""
    v = sorted({str(x) for x in t[columna].dropna()})
    return ", ".join(v) if len(v) <= 3 else f"{len(v)} distintos"


def resumir(e: Experimento, raiz: Path = RAIZ) -> dict:
    """Cuenta lo que hay en el archivo del experimento; si no existe, lo marca como pendiente."""
    ruta = raiz / e.archivo
    fila = {"id": e.id, "entregable": e.entregable, "pregunta": e.pregunta, "datos": e.datos,
            "archivo": e.archivo}
    if not ruta.exists():
        return {**fila, "estado": "pendiente"}
    if ruta.suffix == ".json":
        d = json.loads(ruta.read_text(encoding="utf-8"))
        t = pd.DataFrame([d]) if isinstance(d, dict) and "semilla" in d else pd.DataFrame()
    else:
        t = pd.read_csv(ruta)
    modelos = t["modelo"].nunique() if "modelo" in t else ""
    semillas = t["semilla"].nunique() if "semilla" in t else ""
    return {**fila, "estado": "hecho", "filas": len(t) if len(t) else "", "modelos": modelos,
            "semillas": semillas, "gpu": _unicos(t, "gpu"), "commits": _unicos(t, "commit")}


def tabla(raiz: Path = RAIZ) -> pd.DataFrame:
    return pd.DataFrame([resumir(e, raiz) for e in EXPERIMENTOS]).fillna("")


def a_markdown(t: pd.DataFrame) -> str:
    columnas = ["id", "pregunta", "datos", "estado", "filas", "modelos", "semillas", "gpu", "commits", "archivo"]
    cab = ["Id", "Pregunta", "Datos", "Estado", "Filas", "Modelos", "Semillas", "GPU", "Commits", "Archivo"]
    lineas = ["# Tabla maestra de experimentos", "",
              "Generada por `experiments/tabla_maestra.py` con los archivos de resultados de la rama. "
              "Las cifras se cuentan de cada archivo, así que los modelos y las semillas incluyen las referencias "
              "ingenuas cuando el archivo las trae. Pendiente quiere decir que el archivo todavía no está en la rama.", "",
              "| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
    for _, r in t.iterrows():
        celdas = [str(r[c]) if c != "archivo" else f"`{r[c]}`" for c in columnas]
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


def main() -> int:
    t = tabla()
    t.to_csv(RAIZ / "experiments" / "tabla_maestra.csv", index=False)
    (RAIZ / "experiments" / "tabla_maestra.md").write_text(a_markdown(t), encoding="utf-8")
    print(t[["id", "estado"]].value_counts("estado").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
