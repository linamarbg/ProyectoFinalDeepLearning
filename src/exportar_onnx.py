"""Exporta un artefacto de `artifacts/` a ONNX y mide su costo: latencia y FLOPs.

Uso, después de `src/exportar.py`:
    python src/exportar_onnx.py artifacts/original_s1 [artifacts/original_s2 ...]

Por cada carpeta:

1. carga el artefacto con `exportar.cargar`, que verifica los hashes;
2. escribe `modelo.onnx` con el lote como eje dinámico. Las entradas son `x` (lote, ventana, 3),
   `covariables` (lote, n) y `categoricas` (lote, 4, int64); la salida es `y_reg` (lote,). Los
   metadatos del ONNX llevan el constructor, la definición del objetivo y el hash de los pesos;
3. compara ONNX Runtime con PyTorch en `N_VERIFICACION` entradas sintéticas con la forma real.
   Si la diferencia pasa de `TOLERANCIA`, borra el ONNX y falla;
4. mide:
   * los FLOPs de una observación con `torch.utils.flop_counter`, que cuenta las convoluciones y
     las capas lineales; las activaciones y los embeddings no suman;
   * la latencia en CPU de PyTorch y de ONNX Runtime con lotes de 1 y de 512, como mediana y
     percentil 95 de `REPETICIONES` llamadas después de `CALENTAMIENTO`;
   * la memoria pico de inferir un lote de 512 con ONNX Runtime: el máximo de memoria residente de un
     proceso aparte que carga la sesión y pronostica, menos el de un proceso igual que solo importa
     onnxruntime y numpy;
5. agrega todo a `metadata.json`, en la clave `onnx`.

Las entradas son sintéticas: la latencia y los FLOPs no dependen de los valores, y así no hace falta
el panel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from entrenamiento import Lote
from exportar import cargar

OPSET = 18
TOLERANCIA = 1e-4
N_VERIFICACION = 256
LOTES_LATENCIA = (1, 512)
CALENTAMIENTO = 20
REPETICIONES = 200


class EntradasSeparadas(nn.Module):
    """Pasa de tres tensores a un `Lote`, que es lo que reciben los modelos del proyecto."""

    def __init__(self, modelo: nn.Module) -> None:
        super().__init__()
        self.modelo = modelo

    def forward(self, x: torch.Tensor, covariables: torch.Tensor, categoricas: torch.Tensor) -> torch.Tensor:
        return self.modelo(Lote(x, covariables, categoricas, x.new_zeros(x.shape[0])))


def entradas_sinteticas(dimensiones: dict, n: int, semilla: int = 0) -> tuple[torch.Tensor, ...]:
    """Entradas con la forma y los rangos reales: categorías entre 0 y su cardinalidad − 1."""
    g = torch.Generator().manual_seed(semilla)
    x = torch.randn(n, dimensiones["ventana"], dimensiones["n_canales"], generator=g)
    c = torch.randn(n, dimensiones["n_covariables"], generator=g)
    k = torch.stack([torch.randint(0, m, (n,), generator=g) for m in dimensiones["cardinalidades"]], dim=1)
    return x, c, k


def a_onnx(modelo: nn.Module, dimensiones: dict, ruta: Path, metadatos: dict[str, str]) -> Path:
    """Escribe el ONNX con el lote dinámico y le pone `metadatos` como metadata_props."""
    import onnx

    envuelto = EntradasSeparadas(modelo).eval()
    lote = torch.export.Dim("lote", min=1, max=1 << 20)
    torch.onnx.export(envuelto, entradas_sinteticas(dimensiones, 4), str(ruta),
                      input_names=["x", "covariables", "categoricas"], output_names=["y_reg"],
                      dynamic_shapes={"x": {0: lote}, "covariables": {0: lote}, "categoricas": {0: lote}},
                      opset_version=OPSET, verbose=False)
    m = onnx.load(str(ruta))
    del m.metadata_props[:]
    for k, v in metadatos.items():
        m.metadata_props.add(key=k, value=str(v))
    onnx.checker.check_model(m)
    # El exportador deja los pesos en `<ruta>.data`; onnx.load ya los trajo, así que se guardan dentro
    # del .onnx y se borra ese archivo para no tener los pesos dos veces.
    onnx.save(m, str(ruta))
    externo = ruta.with_name(ruta.name + ".data")
    if externo.exists():
        externo.unlink()
    onnx.checker.check_model(str(ruta))
    return ruta


def _sesion(ruta: Path):
    import onnxruntime as ort

    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = 1   # latencia comparable entre equipos
    return ort.InferenceSession(str(ruta), opciones, providers=["CPUExecutionProvider"])


def diferencia_onnx(modelo: nn.Module, ruta: Path, dimensiones: dict, n: int = N_VERIFICACION) -> float:
    """Mayor |ONNX Runtime − PyTorch| en n entradas sintéticas."""
    x, c, k = entradas_sinteticas(dimensiones, n, semilla=1)
    with torch.no_grad():
        esperado = EntradasSeparadas(modelo).eval()(x, c, k).numpy()
    obtenido = _sesion(ruta).run(None, {"x": x.numpy(), "covariables": c.numpy(), "categoricas": k.numpy()})[0]
    return float(np.max(np.abs(obtenido - esperado)))


def flops_por_observacion(modelo: nn.Module, dimensiones: dict) -> int:
    """FLOPs de un forward con una observación (multiplicación y suma cuentan como 2)."""
    envuelto = EntradasSeparadas(modelo).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as contador:
        envuelto(*entradas_sinteticas(dimensiones, 1))
    return int(contador.get_total_flops())


def _cronometrar(llamada, calentamiento: int, repeticiones: int) -> dict:
    for _ in range(calentamiento):
        llamada()
    tiempos = []
    for _ in range(repeticiones):
        t = time.perf_counter()
        llamada()
        tiempos.append((time.perf_counter() - t) * 1e3)
    return {"mediana_ms": float(np.median(tiempos)), "p95_ms": float(np.percentile(tiempos, 95))}


def latencias(modelo: nn.Module, ruta: Path, dimensiones: dict, lotes=LOTES_LATENCIA,
              calentamiento: int = CALENTAMIENTO, repeticiones: int = REPETICIONES) -> list[dict]:
    """Latencia en CPU, con un hilo, de PyTorch y de ONNX Runtime para cada tamaño de lote."""
    envuelto = EntradasSeparadas(modelo).eval().cpu()
    sesion = _sesion(ruta)
    filas = []
    hilos = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for n in lotes:
            x, c, k = entradas_sinteticas(dimensiones, n)
            feed = {"x": x.numpy(), "covariables": c.numpy(), "categoricas": k.numpy()}
            with torch.no_grad():
                filas.append({"motor": "pytorch", "lote": n,
                              **_cronometrar(lambda: envuelto(x, c, k), calentamiento, repeticiones)})
            filas.append({"motor": "onnxruntime", "lote": n,
                          **_cronometrar(lambda: sesion.run(None, feed), calentamiento, repeticiones)})
    finally:
        torch.set_num_threads(hilos)
    return filas


_PROCESO_MEMORIA = """
import resource, sys, numpy as np
import onnxruntime as ort
if sys.argv[1] != "-":
    s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
    d = np.load(sys.argv[2])
    s.run(None, {k: d[k] for k in ("x", "covariables", "categoricas")})
r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(r * (1 if sys.platform == "darwin" else 1024))
"""


def memoria_pico_mb(ruta: Path, dimensiones: dict, lote: int = 512) -> float:
    """MB de memoria residente pico que agrega cargar el ONNX e inferir un lote, en un proceso aparte."""
    import subprocess
    import tempfile

    x, c, k = entradas_sinteticas(dimensiones, lote)
    with tempfile.TemporaryDirectory() as tmp:
        entradas = Path(tmp) / "entradas.npz"
        np.savez(entradas, x=x.numpy(), covariables=c.numpy(), categoricas=k.numpy())

        def medir(*args: str) -> int:
            out = subprocess.run([sys.executable, "-c", _PROCESO_MEMORIA, *args], capture_output=True,
                                 text=True, check=True)
            return int(out.stdout.strip().splitlines()[-1])

        return (medir(str(ruta), str(entradas)) - medir("-", "-")) / 2**20


def exportar_carpeta(carpeta: Path, **kw) -> dict:
    """Escribe `modelo.onnx` en la carpeta del artefacto y devuelve lo que agregó a metadata.json."""
    import onnxruntime as ort

    carpeta = Path(carpeta)
    art = cargar(carpeta)
    meta, d = art.metadata, art.metadata["dimensiones"]
    ruta = carpeta / "modelo.onnx"
    a_onnx(art.modelo, d, ruta, {
        "constructor": meta["constructor"], "objetivo": meta["salida"]["definicion"],
        "inversa": meta["salida"]["inversa"], "umbral_interrupcion_y": meta["salida"]["umbral_interrupcion_y"],
        "pesos_sha256": meta["sha256"]["pesos.pt"], "corrida": meta.get("corrida", ""),
    })
    diferencia = diferencia_onnx(art.modelo, ruta, d)
    if not diferencia <= TOLERANCIA:
        ruta.unlink()
        raise RuntimeError(f"{ruta}: ONNX Runtime difiere de PyTorch en {diferencia:.2e} > {TOLERANCIA}.")
    import onnx
    info = {
        "archivo": ruta.name,
        "sha256": hashlib.sha256(ruta.read_bytes()).hexdigest(),
        "opset": OPSET, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
        "verificacion": {"entradas": N_VERIFICACION, "diferencia_maxima_y": diferencia, "tolerancia": TOLERANCIA},
        "flops_por_observacion": flops_por_observacion(art.modelo, d),
        "latencia_cpu_un_hilo": latencias(art.modelo, ruta, d, **kw),
        "memoria_pico_mb_lote_512": memoria_pico_mb(ruta, d),
        "equipo": {"procesador": platform.processor() or platform.machine(), "sistema": platform.platform()},
    }
    meta["onnx"] = info
    (carpeta / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    return info


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("carpetas", type=Path, nargs="+")
    for carpeta in a.parse_args().carpetas:
        info = exportar_carpeta(carpeta)
        lat = {(f["motor"], f["lote"]): f["mediana_ms"] for f in info["latencia_cpu_un_hilo"]}
        print(f"{carpeta}: diferencia {info['verificacion']['diferencia_maxima_y']:.1e}, "
              f"{info['flops_por_observacion'] / 1e6:.2f} MFLOPs, "
              f"ONNX lote 1 {lat[('onnxruntime', 1)]:.2f} ms, lote 512 {lat[('onnxruntime', 512)]:.1f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
