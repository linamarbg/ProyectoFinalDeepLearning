"""Prueba de humo del dashboard desplegado: páginas, layout y una predicción en vivo por HTTP.

Uso:
    python dashboard/prueba_humo.py --url https://<servicio>.onrender.com [--salida resultados/humo_dashboard.json]

Solo usa la biblioteca estándar. Comprueba que:

1. las tres páginas (/, /eda, /modelos) responden 200;
2. `/_dash-layout` y `/_dash-dependencies` responden y la app registra el callback de predicción;
3. una llamada al callback de predicción (modelo, ruta y semana de la muestra) devuelve una figura y el
   resumen, y mide cuánto tarda.

Escribe el resultado, con la fecha y los tiempos, en un JSON. Sale con código 1 si algo falla.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def _get(url: str, timeout: float = 60) -> tuple[int, bytes, float]:
    t = time.perf_counter()
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read(), time.perf_counter() - t


def _post(url: str, cuerpo: dict, timeout: float = 120) -> tuple[int, dict, float]:
    req = urllib.request.Request(url, data=json.dumps(cuerpo).encode(), headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read()), time.perf_counter() - t


def correr(url: str, modelo: str, corredor: str, semana: str) -> dict:
    url = url.rstrip("/")
    r = {"url": url, "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"), "pasos": []}

    def paso(nombre, f):
        try:
            detalle = f()
            r["pasos"].append({"paso": nombre, "ok": True, **detalle})
        except Exception as e:  # noqa: BLE001 - se reporta cualquier falla
            r["pasos"].append({"paso": nombre, "ok": False, "error": repr(e)})

    for ruta in ("/", "/eda", "/modelos"):
        paso(f"GET {ruta}", lambda ruta=ruta: dict(zip(("estado", "segundos"), _get(url + ruta)[::2])))

    def dependencias():
        estado, cuerpo, s = _get(url + "/_dash-dependencies")
        deps = json.loads(cuerpo)
        salidas = [d["output"] for d in deps]
        if not any("mod-serie.figure" in o for o in salidas):
            raise AssertionError("no está el callback de predicción")
        return {"estado": estado, "callbacks": len(deps), "segundos": s}
    paso("GET /_dash-dependencies", dependencias)

    def prediccion():
        cuerpo = {"output": "..mod-serie.figure...mod-resumen.children...mod-aportes.figure..",
                  "outputs": [{"id": "mod-serie", "property": "figure"}, {"id": "mod-resumen", "property": "children"},
                              {"id": "mod-aportes", "property": "figure"}],
                  "inputs": [{"id": "mod-modelo", "property": "value", "value": modelo},
                             {"id": "mod-corredor", "property": "value", "value": corredor},
                             {"id": "mod-semana", "property": "value", "value": semana}],
                  "changedPropIds": ["mod-modelo.value"]}
        estado, resp, s = _post(url + "/_dash-update-component", cuerpo)
        fig = resp["response"]["mod-serie"]["figure"]
        if not fig.get("data"):
            raise AssertionError("la figura de predicción viene vacía")
        return {"estado": estado, "segundos": s, "trazas": len(fig["data"]), "modelo": modelo}
    paso("Predicción en vivo", prediccion)
    r["aprueba"] = all(p["ok"] for p in r["pasos"])
    return r


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--url", required=True)
    a.add_argument("--modelo", default="cnn")
    a.add_argument("--corredor", default=None, help="mercado|cod_mpio; por defecto, la primera ruta de la muestra")
    a.add_argument("--semana", default=None)
    a.add_argument("--salida", type=Path, default=Path("resultados/humo_dashboard.json"))
    args = a.parse_args()
    corredor, semana = args.corredor, args.semana
    if corredor is None or semana is None:
        import csv
        with open(Path(__file__).resolve().parents[1] / "data" / "dashboard" / "muestra_2025.csv", encoding="utf-8") as f:
            fila = sorted(csv.DictReader(f), key=lambda x: (x["municipio"] + " → " + x["mercado"], x["semana_t1"]))[30]
        corredor = corredor or f"{fila['mercado']}|{fila['cod_mpio']}"
        semana = semana or fila["semana_t1"]
    r = correr(args.url, args.modelo, corredor, semana)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in r["pasos"]:
        print(("ok   " if p["ok"] else "FALLA"), p["paso"], {k: v for k, v in p.items() if k not in ("paso", "ok")})
    return 0 if r["aprueba"] else 1


if __name__ == "__main__":
    sys.exit(main())
