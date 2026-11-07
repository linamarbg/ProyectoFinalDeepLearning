"""Verificación auxiliar con los envíos consolidados de SIPSA-A (DANE).

El repositorio no descarga el archivo de envíos (15,5 millones de registros), así que este script
es opcional y su salida queda en eda/resultados/aux_cobertura_envios.json para que los cuadernos la
lean. Responde dos preguntas que el panel solo no puede responder:

1. ¿Qué hay en las semanas en que el corredor salió de la población en riesgo? (¿ceros o envíos
   positivos que el panel no ve?)
2. ¿El número de días encuestados en t+1 cambia la distribución de y_reg? (ruido de medición del
   objetivo)

Solo usa semanas del entrenamiento (semana <= 2024-10-21).

Uso:
    python eda/fuentes/aux_cobertura_envios.py RUTA/sipsa_a_envios.parquet
El archivo se genera con scripts/sipsa/01_descarga_consolidacion.py del proyecto anterior
(Entregable1DeepLearningProject de Camilo).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comun as C  # noqa: E402

ALIAS_MERCADO = {"Cali, Santa Helena": "Cali, Santa Elena", "Pereira, La 41-Impala": "Pereira, La 41"}


def main(ruta_envios: Path) -> None:
    p = C.cargar()
    tr = p[p["particion"] == "entrenamiento"].copy()
    T, corredores, semanas = C.matriz_tasa(tr, hasta=C.FIN_TRAIN)

    # Mismas reglas que scripts/sipsa/02_construir_panel.py del proyecto anterior
    env = pd.read_parquet(ruta_envios, columns=["mercado", "cod_mpio", "fecha", "kg"])
    env = env[env["kg"].notna() & (env["kg"] > 0) & env["fecha"].notna()].copy()
    env["mercado"] = env["mercado"].astype(str).replace(ALIAS_MERCADO)
    env["cod_mpio"] = env["cod_mpio"].astype(str)
    divi = pd.read_csv(C.RAW / "divipola_municipios.csv", dtype=str)
    env = env[env["cod_mpio"].isin(set(divi["cod_mpio"].str.zfill(5)))]
    env["semana"] = env["fecha"].dt.to_period("W-SUN").dt.start_time
    env = env[env["semana"] <= C.FIN_TRAIN]
    dias = env.groupby(["mercado", "semana"])["fecha"].nunique()
    kg = env.groupby(["mercado", "cod_mpio", "semana"])["kg"].sum()

    kg_w = kg.unstack("semana").reindex(index=corredores, columns=semanas)
    primera = kg_w.notna().to_numpy().argmax(axis=1)
    iniciado = np.arange(len(semanas))[None, :] >= primera[:, None]
    mercados = corredores.get_level_values(0)
    d = dias.unstack("semana").reindex(index=mercados, columns=semanas).fillna(0).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        F = np.where(d > 0, kg_w.fillna(0.0).to_numpy() / d, np.nan)
    F[~iniciado] = np.nan

    con_panel = ~np.isnan(T)
    ambos = con_panel & ~np.isnan(F)
    sin_panel = ~con_panel & ~np.isnan(F)
    dif = np.abs(T[ambos] - F[ambos]) / np.maximum(F[ambos], 1e-9)

    # Ruido de medición: días encuestados del mercado en t+1
    dias_t1 = dias.rename("dias_t1").reset_index().rename(columns={"semana": "semana_t1"})
    tr = tr.merge(dias_t1, on=["mercado", "semana_t1"], how="left")
    por_dias = tr.groupby(tr["dias_t1"].clip(upper=7)).agg(
        filas=(C.OBJ, "size"), y_media=(C.OBJ, "mean"), y_de=(C.OBJ, "std"),
        frac_y_cero=(C.OBJ, lambda s: float((s == 0).mean())),
        frac_interrupcion=("interrupcion_t1", "mean"))

    out = {
        "archivo": ruta_envios.name,
        "registros_usados": int(len(env)),
        "max_dif_relativa_panel_vs_envios": float(dif.max()),
        "celdas_con_dato_en_envios_y_no_en_panel": int(sin_panel.sum()),
        "frac_cero_sin_panel": float(np.mean(F[sin_panel] == 0)),
        "mediana_razon_sin_panel_positiva": float(np.median(F[sin_panel][F[sin_panel] > 0] /
                                                            np.nanmean(F, axis=1, keepdims=True).repeat(F.shape[1], 1)[sin_panel][F[sin_panel] > 0])),
        "frac_cero_con_panel": float(np.mean(T[con_panel] == 0)),
        "por_dias_encuestados_t1": por_dias.reset_index().to_dict("records"),
        "frac_filas_dias_t1": tr["dias_t1"].clip(upper=7).value_counts(normalize=True).sort_index().to_dict(),
    }
    # Cobertura de una ventana de 52 semanas: panel frente a envíos
    c = corredores.get_indexer(pd.MultiIndex.from_frame(tr[C.CLAVE]))
    s = semanas.get_indexer(tr["semana"])
    cols = s[:, None] + np.arange(-51, 1)[None, :]
    ok = cols >= 0
    cc = np.clip(cols, 0, None)
    kp = ~np.isnan(T[c[:, None], cc]) & ok
    kf = ~np.isnan(F[c[:, None], cc]) & ok
    out["ventana_52"] = {"frac_con_dato_panel": float(kp.mean()), "frac_con_dato_envios": float(kf.mean()),
                         "panel_sobre_envios": float(kp.sum() / kf.sum()),
                         "frac_cero_en_semanas_solo_envios": float(np.mean(F[c[:, None], cc][kf & ~kp] == 0))}
    ruta = C.guardar("aux_cobertura_envios", out)
    print({k: v for k, v in out.items() if not isinstance(v, (list, dict))})
    print(out["ventana_52"])
    print(por_dias.round(3).to_string())
    print("guardado en", ruta)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
