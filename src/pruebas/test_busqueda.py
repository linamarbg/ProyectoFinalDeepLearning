"""La búsqueda sortea una lista fija, solo usa el entrenamiento interno de k4 y se puede retomar."""
import numpy as np
import pandas as pd
import pytest

import busqueda as B
import correr
import modelos as M


def _panel_largo(p: pd.DataFrame, repeticiones: int = 4) -> pd.DataFrame:
    """Repite el panel sintético hacia adelante para que quepan cuatro bloques de 52 semanas."""
    partes = []
    for i in range(repeticiones):
        parte = p.copy()
        desplazamiento = pd.Timedelta(weeks=80 * i)
        parte["semana"] += desplazamiento
        parte["semana_t1"] += desplazamiento
        parte["numero"] += 80 * i
        partes.append(parte)
    largo = pd.concat(partes).sort_values(["semana_t1", "mercado", "cod_mpio"]).reset_index(drop=True)
    largo["fila"] = np.arange(len(largo))
    return largo


def test_cada_espacio_tiene_54_combinaciones():
    assert {m: len(B.combinaciones(m)) for m in B.ESPACIOS} == {"mlp": 54, "lstm": 54, "cnn": 54}


def test_el_sorteo_es_fijo_y_sin_repetidos():
    a, b = B.sortear(), B.sortear()
    assert a.equals(b)
    assert a.groupby("modelo").size().to_dict() == {"cnn": 20, "lineal": 3, "lstm": 20, "mlp": 20}
    redes = a[a["modelo"] != "lineal"]
    assert not redes.duplicated(["modelo", "unidades", "capas", "abandono", "tasa_aprendizaje"]).any()
    assert sorted(a.loc[a["modelo"] == "lineal", "tasa_aprendizaje"]) == B.TASAS


def test_la_lista_guardada_no_se_reemplaza(tmp_path):
    ruta = tmp_path / "lista.csv"
    B.fijar_lista(ruta)
    B.fijar_lista(ruta)  # igual: se acepta
    alterada = pd.read_csv(ruta)
    alterada.loc[0, "tasa_aprendizaje"] = 0.5
    alterada.to_csv(ruta, index=False)
    with pytest.raises(ValueError, match="no se cambia"):
        B.fijar_lista(ruta)


def test_la_referencia_lineal_es_una_sola_capa():
    d = {"ventana": 52, "n_canales": 3, "n_covariables": 33, "cardinalidades": [33, 31, 913, 9]}
    modelo = M.construir("lineal", d)
    assert sum(p.numel() for p in modelo.parameters()) == (156 + 33 + 53 + 1) + 15_677
    assert not any(isinstance(m, (__import__("torch").nn.Dropout)) for m in modelo.modules())


def test_correr_retoma_y_no_toca_el_bloque_externo(tmp_path, panel_sintetico, monkeypatch):
    p = _panel_largo(panel_sintetico)
    monkeypatch.setitem(B.ENTRENAMIENTO, "max_epocas", 1)
    monkeypatch.setitem(B.ENTRENAMIENTO, "tamano_lote", 16)

    def prohibido(*args, **kwargs):
        raise AssertionError("La búsqueda no debe predecir el bloque externo.")

    monkeypatch.setattr(correr, "predecir", prohibido)
    lista = B.sortear()
    lista = pd.concat([lista[lista["modelo"] == m].head(1) for m in ["mlp", "lstm", "cnn", "lineal"]])
    r = B.correr(lista, p, tmp_path)
    assert len(r) == 4 and r["mae_parada"].notna().all()
    assert (r["epocas"] == 1).all()

    # Una segunda llamada no vuelve a entrenar.
    monkeypatch.setattr(B, "entrenar", lambda *a, **k: (_ for _ in ()).throw(AssertionError("reentrenó")))
    assert len(B.correr(lista, p, tmp_path)) == 4

    elegidas = B.elegir(r, lista)
    assert sorted(elegidas["modelo"]) == ["cnn", "lineal", "lstm", "mlp"]


def test_elegir_exige_todas_las_configuraciones():
    lista = B.sortear()
    parcial = lista.head(5).assign(mae_parada=0.3, parametros=100)
    with pytest.raises(ValueError, match="Faltan"):
        B.elegir(parcial, lista)


def test_elegir_desempata_por_parametros():
    lista = pd.DataFrame({"modelo": ["mlp", "mlp"], "configuracion": ["c01", "c02"]})
    r = lista.assign(mae_parada=[0.3, 0.3], parametros=[500, 100])
    assert B.elegir(r, lista)["configuracion"].tolist() == ["c02"]


def test_el_piloto_usa_la_configuracion_elegida(tmp_path, panel_sintetico, monkeypatch):
    from piloto import correr_piloto, desde_busqueda

    lista = B.sortear()
    elegidas = pd.concat([lista[lista["modelo"] == m].head(1) for m in ["mlp", "lstm", "cnn", "lineal"]])
    fabricas, configuraciones = desde_busqueda(elegidas)
    d = {"ventana": 52, "n_canales": 3, "n_covariables": 33, "cardinalidades": [33, 31, 913, 9]}
    for f in elegidas.itertuples():
        esperado = M.construir(f.modelo, d, B._entero(f.unidades), B._entero(f.capas), float(f.abandono))
        assert sum(p.numel() for p in fabricas[f.modelo](d).parameters()) == sum(p.numel() for p in esperado.parameters())
        assert configuraciones[f.modelo]["tasa_aprendizaje"] == f.tasa_aprendizaje
    with pytest.raises(ValueError, match="una sola"):
        desde_busqueda(pd.concat([elegidas, elegidas.head(1)]))

    # Corre de punta a punta con épocas mínimas y deja una fila por modelo y semilla.
    for c in configuraciones.values():
        c.update(max_epocas=1, tamano_lote=16)
    correr_piloto(fabricas, configuraciones, [1, 2, 3, 4, 5], 4, _panel_largo(panel_sintetico), tmp_path)
    metricas = pd.read_csv(tmp_path / "resultados" / "metricas_por_corrida.csv")
    assert metricas.groupby("modelo")["semilla"].nunique().to_dict() == {"cnn": 5, "lineal": 5, "lstm": 5, "mlp": 5}
