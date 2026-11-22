"""Réplica reducida del paper guía: TFT en Electricity (preregistro v2, sección 8).

Lim, Arık, Loeff y Pfister, «Temporal Fusion Transformers for Interpretable Multi-horizon Time Series
Forecasting», arXiv 1912.09363. Valor publicado (tabla 2): P50 = 0,055 y P90 = 0,027.
Criterio de éxito preregistrado: el valor publicado cae dentro del IC 95 % de las semillas, o la
diferencia relativa es menor del 10 %.

Lo que sigue al artículo (sección 6.1, tabla 1 y apéndice A):
* 370 clientes de UCI Electricity Load Diagrams, agregados por hora; entrenamiento entre 2014-01-01 y
  2014-09-01, con el último 10 % como validación; prueba en los 7 días siguientes.
* Ventana de 168 horas y horizonte de 24. Entradas: consumo, día de la semana, hora del día e índice
  temporal como reales; el cliente como categórica. Normalización z por cliente.
* Estado 160, abandono 0,1, 4 cabezas, lote 64, tasa 0,001, norma máxima del gradiente 0,01.
  Pérdida por cuantiles 0,1, 0,5 y 0,9. Métrica: q-Risk normalizado (ecuación 26).

Desvíos, declarados por ser una réplica reducida:
* Una implementación ajena al artículo: `pytorch-forecasting` (no el código original en TensorFlow).
* Una semilla y un tope de tiempo de entrenamiento (3 horas por defecto); el artículo no fija épocas
  y reporta unas 6 horas.
* Cada época recorre 500.000 ventanas de entrenamiento (el artículo usa 500 mil muestras) y la
  validación usa las primeras 50.000 ventanas del bloque de validación. Parada temprana con
  paciencia 5 sobre esa validación (el artículo no la describe).
* Agregación horaria por media de los registros de 15 minutos.

Uso (en Colab, con GPU):
    pip install pytorch-forecasting==1.4.0
    python src/replica_electricity.py --datos RUTA/LD2011_2014.txt --salida RUTA/replica_electricity
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

INICIO = pd.Timestamp("2014-01-01")
FIN_ENTRENAMIENTO = pd.Timestamp("2014-09-01")
DIAS_PRUEBA = 7
VENTANA, HORIZONTE = 168, 24
CUANTILES = [0.1, 0.5, 0.9]
PUBLICADO = {"p50": 0.055, "p90": 0.027}
CONFIG = {"hidden_size": 160, "dropout": 0.1, "attention_head_size": 4, "batch_size": 64,
          "learning_rate": 0.001, "gradient_clip_val": 0.01}
MUESTRAS_EPOCA = 500_000
MUESTRAS_VALIDACION = 50_000
PACIENCIA = 5


def leer_uci(ruta: Path) -> pd.DataFrame:
    """Lee LD2011_2014.txt: una columna por cliente, registros cada 15 minutos, coma decimal."""
    return pd.read_csv(ruta, sep=";", decimal=",", index_col=0, parse_dates=True, low_memory=False)


def preparar(crudo: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Formato largo y horario desde 2014-01-01 hasta el fin de la prueba.

    Returns
    -------
    (datos, primer índice de validación, primer índice de prueba)
    """
    fin = FIN_ENTRENAMIENTO + pd.Timedelta(days=DIAS_PRUEBA)
    horario = crudo.loc[(crudo.index >= INICIO) & (crudo.index < fin)].astype(float).resample("1h").mean()
    largo = horario.reset_index(names="fecha").melt(id_vars="fecha", var_name="cliente", value_name="consumo")
    largo["time_idx"] = ((largo["fecha"] - INICIO) / pd.Timedelta(hours=1)).astype(int)
    largo["hora"] = largo["fecha"].dt.hour.astype(float)
    largo["dia_semana"] = largo["fecha"].dt.dayofweek.astype(float)
    largo["indice"] = largo["time_idx"].astype(float)
    largo["cliente"] = largo["cliente"].astype(str)
    largo = largo.dropna(subset=["consumo"]).sort_values(["cliente", "time_idx"]).reset_index(drop=True)
    inicio_prueba = int((FIN_ENTRENAMIENTO - INICIO) / pd.Timedelta(hours=1))
    inicio_validacion = int(0.9 * inicio_prueba)
    return largo, inicio_validacion, inicio_prueba


def q_risk(y: np.ndarray, pred: np.ndarray, q: float) -> float:
    """Ecuación 26: 2 · Σ QL(y, ŷ, q) / Σ |y| sobre todas las ventanas y horizontes."""
    e = y - pred
    return float(2 * np.sum(np.maximum(q * e, (q - 1) * e)) / np.sum(np.abs(y)))


def conjuntos(datos: pd.DataFrame, inicio_validacion: int, inicio_prueba: int):
    from pytorch_forecasting import TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer

    entrenamiento = TimeSeriesDataSet(
        datos[datos["time_idx"] < inicio_validacion], time_idx="time_idx", target="consumo",
        group_ids=["cliente"], min_encoder_length=VENTANA, max_encoder_length=VENTANA,
        min_prediction_length=HORIZONTE, max_prediction_length=HORIZONTE,
        static_categoricals=["cliente"], time_varying_known_reals=["hora", "dia_semana", "indice"],
        time_varying_unknown_reals=["consumo"],
        target_normalizer=GroupNormalizer(groups=["cliente"], transformation=None),
        add_relative_time_idx=False, add_target_scales=False, add_encoder_length=False,
        allow_missing_timesteps=True)
    validacion = TimeSeriesDataSet.from_dataset(entrenamiento, datos[datos["time_idx"] < inicio_prueba],
                                                min_prediction_idx=inicio_validacion, stop_randomization=True)
    prueba = TimeSeriesDataSet.from_dataset(entrenamiento, datos, min_prediction_idx=inicio_prueba,
                                            stop_randomization=True)
    return entrenamiento, validacion, prueba


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--datos", type=Path, required=True, help="LD2011_2014.txt")
    a.add_argument("--salida", type=Path, required=True)
    a.add_argument("--semilla", type=int, default=1)
    a.add_argument("--horas", type=float, default=3.0, help="tope de entrenamiento")
    a.add_argument("--clientes", type=int, default=None, help="solo para probar el script")
    a.add_argument("--pequeno", action="store_true", help="solo para probar el script")
    a.add_argument("--trabajadores", type=int, default=2)
    a.add_argument("--acelerador", default="auto")
    args = a.parse_args()

    import lightning.pytorch as pl
    import torch
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, Timer
    from pytorch_forecasting import TemporalFusionTransformer
    from pytorch_forecasting.metrics import QuantileLoss

    crudo = leer_uci(args.datos)
    if args.clientes:
        crudo = crudo.iloc[:, :args.clientes]
    datos, inicio_validacion, inicio_prueba = preparar(crudo)
    print(f"{datos['cliente'].nunique()} clientes, {len(datos)} filas horarias; validación desde el índice "
          f"{inicio_validacion}, prueba desde {inicio_prueba}.", flush=True)

    pl.seed_everything(args.semilla, workers=True)
    entrenamiento, validacion, prueba = conjuntos(datos, inicio_validacion, inicio_prueba)
    cfg = dict(CONFIG)
    muestras, muestras_val = MUESTRAS_EPOCA, MUESTRAS_VALIDACION
    if args.pequeno:
        cfg.update(hidden_size=8, attention_head_size=1)
        muestras, muestras_val = 640, 640
    lote = cfg["batch_size"]
    dl_tr = entrenamiento.to_dataloader(train=True, batch_size=lote, num_workers=args.trabajadores)
    dl_va = validacion.to_dataloader(train=False, batch_size=lote * 4, num_workers=args.trabajadores)
    dl_pr = prueba.to_dataloader(train=False, batch_size=lote * 4, num_workers=args.trabajadores)
    print(f"Ventanas: entrenamiento {len(entrenamiento)}, validación {len(validacion)}, prueba {len(prueba)}.",
          flush=True)

    modelo = TemporalFusionTransformer.from_dataset(
        entrenamiento, hidden_size=cfg["hidden_size"], hidden_continuous_size=cfg["hidden_size"],
        attention_head_size=cfg["attention_head_size"], dropout=cfg["dropout"],
        learning_rate=cfg["learning_rate"], loss=QuantileLoss(CUANTILES), optimizer="adam",
        reduce_on_plateau_patience=1000)
    args.salida.mkdir(parents=True, exist_ok=True)
    puntos = ModelCheckpoint(dirpath=args.salida / f"checkpoints_s{args.semilla}", monitor="val_loss",
                             save_top_k=1, save_last=True)
    entrenador = pl.Trainer(
        accelerator=args.acelerador, max_epochs=1 if args.pequeno else 1000, gradient_clip_val=cfg["gradient_clip_val"],
        max_time={"hours": args.horas}, limit_train_batches=max(1, muestras // lote),
        limit_val_batches=max(1, muestras_val // (lote * 4)), callbacks=[EarlyStopping("val_loss", patience=PACIENCIA), puntos],
        enable_progress_bar=False, logger=False, deterministic=False)
    ultimo = args.salida / f"checkpoints_s{args.semilla}" / "last.ckpt"
    retomada = ultimo.exists()
    inicio = time.perf_counter()
    entrenador.fit(modelo, dl_tr, dl_va, ckpt_path=str(ultimo) if retomada else None,
                   weights_only=False)  # checkpoints propios de esta corrida
    segundos_sesion = time.perf_counter() - inicio
    # El Timer de Lightning (lo crea max_time) guarda en el checkpoint el tiempo ya entrenado; al retomar desde
    # last.ckpt lo restaura, así que su cuenta incluye las sesiones anteriores.
    timer = next((c for c in entrenador.callbacks if isinstance(c, Timer)), None)
    segundos = timer.time_elapsed("train") if timer is not None else segundos_sesion

    mejor = TemporalFusionTransformer.load_from_checkpoint(puntos.best_model_path or str(ultimo),
                                                         weights_only=False)
    p = mejor.predict(dl_pr, mode="quantiles", return_y=True,
                      trainer_kwargs={"accelerator": args.acelerador, "logger": False, "enable_progress_bar": False})
    pred = p.output.detach().cpu().numpy()          # (ventanas, 24, 3)
    y = p.y[0].detach().cpu().numpy()               # (ventanas, 24)
    r = {"semilla": args.semilla, "p50": q_risk(y, pred[..., 1], 0.5), "p90": q_risk(y, pred[..., 2], 0.9),
         "publicado": PUBLICADO, "ventanas_prueba": int(len(y)), "clientes": int(datos["cliente"].nunique()),
         "epocas": int(entrenador.current_epoch), "mejor_val_loss": float(puntos.best_model_score or np.nan),
         "segundos_entrenamiento": segundos, "segundos_ultima_sesion": segundos_sesion, "retomada": retomada,
         "tope_horas": args.horas, "config": cfg,
         "muestras_epoca": muestras, "muestras_validacion": muestras_val, "paciencia": PACIENCIA,
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
         "pytorch_forecasting": __import__("pytorch_forecasting").__version__, "pequeno": args.pequeno}
    for k in ("p50", "p90"):
        r[f"diferencia_relativa_{k}"] = (r[k] - PUBLICADO[k]) / PUBLICADO[k]
    (args.salida / f"replica_s{args.semilla}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(json.dumps({k: r[k] for k in ("p50", "p90", "diferencia_relativa_p50", "diferencia_relativa_p90",
                                        "epocas", "segundos_entrenamiento")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
