"""Prueba de humo: verifica la cadena completa con datos reales y un modelo trivial.

Uso:
    python3 src/prueba_humo.py

`ModeloHumo` NO es un candidato y sus métricas no se reportan: solo existe para ejercitar el código.
La prueba mide el tiempo por época, entrena una vez sin cortes y otra con un corte simulado, y
compara los pesos finales de las dos. Todo queda en `<salida>/checkpoints/humo`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from torch import nn

from config import SALIDA
from correr import correr_pliegue, preparar_pliegue
from datos import cargar_panel
from entrenamiento import ConfigEntrenamiento, elegir_dispositivo, entorno, entrenar, fijar_semillas
from ventanas import agregar_rezago


class ModeloHumo(nn.Module):
    """Capa lineal sobre la ventana aplanada, con dropout para ejercitar el generador aleatorio."""

    def __init__(self, d: dict) -> None:
        super().__init__()
        self.abandono = nn.Dropout(0.1)
        self.lineal = nn.Linear(d["ventana"] * d["n_dinamicas"] + d["n_estaticas"], 1)

    def forward(self, lote) -> torch.Tensor:
        plano = torch.cat([lote.x.flatten(1), lote.estaticas], dim=1)
        return self.lineal(self.abandono(plano)).squeeze(-1)


class _CorteSimulado(Exception):
    pass


def _cortar_tras_primera_epoca(epoca: int, fila: dict) -> None:
    raise _CorteSimulado


def main() -> int:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--epocas", type=int, default=3)
    epocas = args.parse_args().epocas

    salida = Path(SALIDA) / "checkpoints" / "humo"
    shutil.rmtree(salida, ignore_errors=True)   # solo esta subcarpeta de la prueba
    dispositivo = elegir_dispositivo()
    print("Dispositivo:", dispositivo, "| GPU:", entorno()["gpu"], "| salida:", salida)

    p = agregar_rezago(cargar_panel())
    datos = preparar_pliegue(p, pliegue=1)
    base = dict(modelo="humo", semilla=0, pliegue=1, tasa_aprendizaje=1e-3, tamano_lote=1024,
                max_epocas=epocas, paciencia=epocas)

    # Sin cortes.
    cfg = ConfigEntrenamiento(**base)
    fijar_semillas(0)
    seguido = ModeloHumo(datos.dimensiones)
    resultado = entrenar(seguido, cfg, datos.entrenamiento, datos.parada, salida / "seguido", dispositivo)
    print(f"Sin cortes: {resultado.epocas} épocas en {resultado.segundos:.1f} s "
          f"({resultado.segundos / resultado.epocas:.1f} s por época, {len(datos.entrenamiento)} filas)")

    # Con un corte al terminar la primera época y una reanudación desde el checkpoint.
    fijar_semillas(0)
    cortado = ModeloHumo(datos.dimensiones)
    try:
        entrenar(cortado, cfg, datos.entrenamiento, datos.parada, salida / "cortado", dispositivo,
                 al_terminar_epoca=_cortar_tras_primera_epoca)
    except _CorteSimulado:
        print("Corte simulado tras la primera época.")
    fijar_semillas(0)
    retomado = ModeloHumo(datos.dimensiones)
    entrenar(retomado, cfg, datos.entrenamiento, datos.parada, salida / "cortado", dispositivo)

    a, b = seguido.state_dict(), retomado.state_dict()
    iguales = all(torch.equal(a[k], b[k]) for k in a)
    print("Reanudar da los mismos pesos:", iguales)

    # De los datos al registro.
    metricas = correr_pliegue(ModeloHumo, ConfigEntrenamiento(**base), p, salida=salida,
                              dispositivo=dispositivo)
    registro = json.loads((salida / "resultados" / "corridas" / "humo_p1_s0.json").read_text("utf-8"))
    print("Cadena completa: registro escrito, parámetros:", registro["parametros"],
          "| métricas calculadas:", sorted(metricas))
    print("HUMO:", "OK" if iguales else "FALLA")
    return 0 if iguales else 1


if __name__ == "__main__":
    sys.exit(main())
