"""Exporta los modelos de la corrida definitiva a `artifacts/` y los vuelve a cargar.

Uso, después de la definitiva de cada modelo:
    python src/exportar.py --raices R1 R2 ... --modelos original tft cnn ... --semillas 1

`--raices` son las carpetas de salida de las definitivas (la del E1, las dos del E2 y la del original).
Cada modelo se busca en todas y debe estar en una sola. Se exporta la semilla 1 de cada modelo, fijada
de antemano para no elegirla mirando 2025; `--semillas` permite exportar otras. No entrena nada. Por
cada modelo y semilla:

1. toma los pesos del checkpoint de la segunda etapa (`checkpoints/reentrenamiento/<modelo>_p0_s<s>.pt`).
   Esa etapa no tiene parada temprana, así que los pesos de la última época son los del modelo que
   evaluó 2025;
2. arma el modelo con la misma fábrica de la definitiva (`fabricas_proyecto`, que lee la configuración
   elegida en validación de los archivos del repositorio);
3. vuelve a ajustar el `Transformador` con las filas de entrenamiento hasta FIN_TRAIN, igual que
   `correr.preparar_reentrenamiento`. El ajuste es determinista: medianas, medias, desvíos y
   vocabularios ordenados;
4. escribe `artifacts/<modelo>_s<s>/` con `pesos.pt`, `transformador.json` y `metadata.json`;
5. hace la ida y vuelta: carga la carpeta con `cargar`, pronostica las filas de 2025 y compara con las
   predicciones que la corrida ya guardó en `resultados/predicciones/prueba/<modelo>_s<s>.parquet`. Si
   la diferencia pasa de `TOLERANCIA`, borra la carpeta y falla. Como pide el bloque B, también
   reporta el MAE del modelo exportado y su diferencia con el registrado. Es un control de la
   exportación, no una evaluación nueva: 2025 ya se evaluó en la definitiva.

`cargar` es lo que usa cualquier otro código (el dashboard, la reproducción) para pronosticar con un
artefacto sin el checkpoint ni el panel de entrenamiento.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from config import (CANALES, CATEGORICAS, CON_INDICADOR, COVARIABLES, COVARIABLES_LOG, FIN_TRAIN,
                    OBJETIVO, RAIZ, SALIDA, UMBRAL_Y, VENTANA)
from entrenamiento import TensoresVentanas, contar_parametros, entorno, predecir
from modelo_original import NOMBRE, construir_original
from ventanas import ConjuntoVentanas, Transformador, construir_conjunto

ARTEFACTOS = RAIZ / "artifacts"
FORMATO = 1
TOLERANCIA = 1e-4   # en y_reg; la corrida fue en GPU y la ida y vuelta puede ser en CPU
def fabricas_proyecto() -> dict:
    """Las fábricas de la definitiva de cada modelo: E1, E2 y el original."""
    from robustez_interpretabilidad import fabricas
    return {**fabricas(), NOMBRE: construir_original}


def _desde_proyecto(dimensiones: dict, modelo: str) -> nn.Module:
    return fabricas_proyecto()[modelo](dimensiones)


CONSTRUCTORES = {"modelo_original.construir_original": construir_original, "proyecto": _desde_proyecto}


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def transformador_a_dict(t: Transformador) -> dict:
    """Pasa el transformador a tipos de JSON. Los vocabularios conservan su orden."""
    return {"mediana": t.mediana.tolist(), "media": t.media.tolist(), "desvio": t.desvio.tolist(),
            "vocabulario": {c: t.vocabulario[c] for c in CATEGORICAS}}


def transformador_desde_dict(d: dict) -> Transformador:
    t = Transformador()
    t.mediana, t.media, t.desvio = (np.asarray(d[k], dtype=np.float64) for k in ("mediana", "media", "desvio"))
    t.vocabulario = {c: {str(k): int(v) for k, v in d["vocabulario"][c].items()} for c in CATEGORICAS}
    return t


@dataclass
class Artefacto:
    """Un modelo cargado de `artifacts/`, listo para pronosticar."""

    modelo: nn.Module
    transformador: Transformador
    metadata: dict

    def conjunto(self, p: pd.DataFrame, filas: np.ndarray) -> ConjuntoVentanas:
        """Arma las entradas de las filas `filas` del panel `p`, que debe traer su historia."""
        return construir_conjunto(p, filas, self.transformador, self.metadata["entrada"]["ventana"])

    def predecir(self, p: pd.DataFrame, filas: np.ndarray, dispositivo: str = "cpu") -> pd.DataFrame:
        """Pronostica y_reg y la razón tasa_t1/base8 = expm1(y_reg) de esas filas."""
        c = self.conjunto(p, filas)
        self.modelo.to(dispositivo)
        y = predecir(self.modelo, TensoresVentanas(c, dispositivo)).astype(np.float64)
        return pd.DataFrame({"fila": c.fila, "semana_t1": c.semana_t1, "y_pred": y,
                             "razon_pred": np.expm1(y), "interrupcion_pred": y < UMBRAL_Y})


def exportar(modelo: nn.Module, transformador: Transformador, dimensiones: dict, carpeta: Path,
             constructor: str, argumentos: dict, extra: dict | None = None) -> Path:
    """Escribe pesos, transformador y metadatos en `carpeta`, que no debe existir."""
    if constructor not in CONSTRUCTORES:
        raise ValueError(f"Constructor desconocido: {constructor}.")
    carpeta = Path(carpeta)
    if carpeta.exists():
        raise FileExistsError(f"{carpeta} ya existe; bórrala a mano si quieres reemplazarla.")
    carpeta.mkdir(parents=True)
    pesos = {k: v.detach().cpu().contiguous() for k, v in modelo.state_dict().items()}
    torch.save(pesos, carpeta / "pesos.pt")
    (carpeta / "transformador.json").write_text(
        json.dumps(transformador_a_dict(transformador), ensure_ascii=False), encoding="utf-8")
    metadata = {
        "formato": FORMATO,
        "fecha_exportacion": str(date.today()),
        "constructor": constructor,
        "argumentos": argumentos,
        "dimensiones": dimensiones,
        "parametros": contar_parametros(modelo),
        "entrada": {
            "ventana": dimensiones["ventana"], "canales": CANALES,
            "covariables_log1p": COVARIABLES_LOG, "covariables": COVARIABLES,
            "indicadores_de_ausencia": CON_INDICADOR, "categoricas": CATEGORICAS,
            "categoria_nueva": 0,
        },
        "salida": {
            "objetivo": OBJETIVO, "definicion": "log1p(tasa_t1 / base8)",
            "inversa": "razon = expm1(y_reg)", "umbral_interrupcion_y": UMBRAL_Y,
            "umbral_interrupcion_razon": 0.5,
        },
        "sha256": {"pesos.pt": _sha256(carpeta / "pesos.pt"),
                   "transformador.json": _sha256(carpeta / "transformador.json")},
        "entorno_exportacion": entorno(),
        **(extra or {}),
    }
    (carpeta / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    return carpeta


def cargar(carpeta: Path) -> Artefacto:
    """Carga un artefacto, verifica sus hashes y deja el modelo en modo evaluación.

    Raises
    ------
    ValueError
        Si un archivo no coincide con su hash o el formato no es el que conoce este código.
    """
    carpeta = Path(carpeta)
    metadata = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("formato") != FORMATO:
        raise ValueError(f"Formato {metadata.get('formato')} desconocido; este código lee el {FORMATO}.")
    for nombre, esperado in metadata["sha256"].items():
        if _sha256(carpeta / nombre) != esperado:
            raise ValueError(f"{carpeta / nombre} no coincide con el hash de metadata.json.")
    modelo = CONSTRUCTORES[metadata["constructor"]](metadata["dimensiones"], **metadata["argumentos"])
    modelo.load_state_dict(torch.load(carpeta / "pesos.pt", map_location="cpu", weights_only=True))
    modelo.eval()
    transformador = transformador_desde_dict(
        json.loads((carpeta / "transformador.json").read_text(encoding="utf-8")))
    return Artefacto(modelo, transformador, metadata)


def diferencia_maxima(artefacto: Artefacto, p: pd.DataFrame, filas: np.ndarray,
                      referencia: pd.DataFrame) -> float:
    """Mayor |y_pred del artefacto − y_pred de referencia| en las filas de la referencia."""
    nueva = artefacto.predecir(p, filas).set_index("fila")["y_pred"]
    ref = referencia.set_index("fila")["y_pred"]
    if set(ref.index) != set(nueva.index):
        raise ValueError("El artefacto y la referencia no pronostican las mismas filas.")
    return float(np.max(np.abs(nueva.loc[ref.index].to_numpy() - ref.to_numpy())))


def _unico(raices: list[Path], relativa: str) -> Path:
    candidatos = [Path(r) / relativa for r in raices if (Path(r) / relativa).exists()]
    if len(candidatos) != 1:
        raise FileNotFoundError(f"{relativa}: se esperaba en una sola raíz y está en {candidatos}.")
    return candidatos[0]


def exportar_semilla(raices: list[Path], modelo: str, semilla: int, p: pd.DataFrame,
                     destino: Path = ARTEFACTOS, ventana: int = VENTANA) -> dict:
    """Exporta un modelo y una semilla de la definitiva y hace la ida y vuelta contra sus predicciones."""
    from correr import _filas_prueba

    raices = [Path(r) for r in raices]
    corrida = f"{modelo}_p0_s{semilla}"
    checkpoint = _unico(raices, f"checkpoints/reentrenamiento/{corrida}.pt")
    # Las predicciones se toman de la misma raíz que el checkpoint: otras carpetas pueden tener copias.
    ruta_ref = checkpoint.parents[2] / "resultados" / "predicciones" / "prueba" / f"{modelo}_s{semilla}.parquet"
    guardado = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not guardado["estado"]["terminado"]:
        raise RuntimeError(f"{checkpoint} no terminó: la definitiva de {modelo}, semilla {semilla}, sigue a medias.")
    referencia = pd.read_parquet(ruta_ref)

    todo_tr, prueba = _filas_prueba(p)
    transformador = Transformador().ajustar(p, todo_tr)
    dimensiones = {"ventana": ventana, "n_canales": len(CANALES),
                   "n_covariables": transformador.covariables(p.iloc[:1]).shape[1],
                   "cardinalidades": transformador.cardinalidades()}
    red = _desde_proyecto(dimensiones, modelo)
    red.load_state_dict(guardado["modelo"])
    estado = guardado["estado"]
    extra = {
        "modelo": modelo, "corrida": corrida, "semilla": semilla,
        "entrenamiento": {"config": guardado["config"], "epocas": estado["epoca"],
                          "segundos": estado["segundos"], "sesiones": estado["sesiones"],
                          "filas": len(todo_tr), "semana_objetivo_final": str(FIN_TRAIN.date())},
        "checkpoint": {"ruta": f"checkpoints/reentrenamiento/{corrida}.pt", "sha256": _sha256(checkpoint)},
        "predicciones_referencia_sha256": _sha256(ruta_ref),
    }
    from congelar_prueba import RUTA_HASH
    if RUTA_HASH.exists():
        extra["hash_prueba"] = json.loads(RUTA_HASH.read_text(encoding="utf-8"))["sha256"]

    carpeta = exportar(red, transformador, dimensiones, Path(destino) / f"{modelo}_s{semilla}",
                       "proyecto", {"modelo": modelo}, extra)
    try:
        art = cargar(carpeta)
        nueva = art.predecir(p, prueba).set_index("fila")["y_pred"]
        ref = referencia.set_index("fila")
        if set(ref.index) != set(nueva.index):
            raise ValueError("El artefacto y la referencia no pronostican las mismas filas.")
        nueva = nueva.loc[ref.index].to_numpy()
        diferencia = float(np.max(np.abs(nueva - ref["y_pred"].to_numpy())))
        if not diferencia <= TOLERANCIA:
            raise RuntimeError(f"Ida y vuelta de {corrida}: diferencia {diferencia:.2e} > {TOLERANCIA}.")
    except Exception:
        shutil.rmtree(carpeta)
        raise
    y = ref["y_real"].to_numpy()
    mae_exportado = float(np.mean(np.abs(y - nueva)))
    mae_registrado = float(np.mean(np.abs(y - ref["y_pred"].to_numpy())))
    metadata = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
    metadata["ida_y_vuelta"] = {"filas": len(referencia), "diferencia_maxima_y": diferencia,
                                "tolerancia": TOLERANCIA, "mae_exportado": mae_exportado,
                                "mae_registrado": mae_registrado,
                                "diferencia_mae": mae_exportado - mae_registrado}
    (carpeta / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    return metadata["ida_y_vuelta"]


def _semillas(texto: str) -> list[int]:
    if "-" in texto:
        a, b = texto.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in texto.split(",")]


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--raices", type=Path, nargs="+", default=[SALIDA], help="carpetas de las definitivas")
    a.add_argument("--modelos", nargs="+", default=[NOMBRE])
    a.add_argument("--semillas", type=_semillas, default=[1])
    a.add_argument("--destino", type=Path, default=ARTEFACTOS)
    args = a.parse_args()

    from congelar_prueba import verificar_hash
    from datos import cargar_panel
    verificar_hash()
    p = cargar_panel(incluir_prueba=True)
    for modelo in args.modelos:
        for s in args.semillas:
            r = exportar_semilla(args.raices, modelo, s, p, args.destino)
            print(f"{modelo} s{s}: diferencia máxima {r['diferencia_maxima_y']:.2e}, "
                  f"MAE exportado − registrado {r['diferencia_mae']:+.2e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
