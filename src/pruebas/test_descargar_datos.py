"""Las dos rutas de datos verifican el hash y no dejan archivos a medias."""
import hashlib
import re

import pytest

import descargar_datos as dd


def _hash(texto: bytes) -> str:
    return hashlib.sha256(texto).hexdigest()


def test_instalar_copia_solo_con_el_hash_correcto(tmp_path):
    origen = tmp_path / "origen.bin"
    origen.write_bytes(b"panel")
    destino = tmp_path / "datos"
    final = dd.instalar(origen, "panel.bin", _hash(b"panel"), destino)
    assert final.read_bytes() == b"panel"
    # Si ya está con el hash correcto, no lo vuelve a copiar.
    origen.unlink()
    assert dd.instalar(origen, "panel.bin", _hash(b"panel"), destino) == final


def test_instalar_rechaza_un_hash_distinto_sin_dejar_nada(tmp_path):
    origen = tmp_path / "origen.bin"
    origen.write_bytes(b"otro panel")
    destino = tmp_path / "datos"
    with pytest.raises(ValueError, match="hash incorrecto"):
        dd.instalar(origen, "panel.bin", _hash(b"panel"), destino)
    assert list(destino.iterdir()) == []


def test_instalar_avisa_si_falta_el_archivo(tmp_path):
    with pytest.raises(FileNotFoundError):
        dd.instalar(tmp_path / "no_existe.bin", "panel.bin", _hash(b"panel"), tmp_path / "datos")


def test_desde_carpeta_copia_los_dos_archivos(tmp_path, monkeypatch):
    carpeta = tmp_path / "drive"
    carpeta.mkdir()
    contenidos = {"a.parquet": b"uno", "b.csv": b"dos"}
    for nombre, texto in contenidos.items():
        (carpeta / nombre).write_bytes(texto)
    monkeypatch.setattr(dd, "ARCHIVOS", {n: _hash(t) for n, t in contenidos.items()})
    dd.desde_carpeta(carpeta, tmp_path / "datos")
    assert {p.name: p.read_bytes() for p in (tmp_path / "datos").iterdir()} == contenidos


def test_las_descargas_son_las_del_entregable_1():
    script = (dd.ARMADO / "01_descarga_consolidacion.py").read_text(encoding="utf-8")
    bloque = script.split("DESCARGAS = {", 1)[1].split("}", 1)[0]
    assert [int(i) for i in re.findall(r"(\d{5}):", bloque)] == dd.DESCARGAS_DANE


def test_las_tablas_del_armado_son_las_esperadas():
    assert dd.sha256(dd.ARMADO / "raw" / "divipola_municipios.csv") == dd.ARCHIVOS["divipola_municipios.csv"]


def test_preparar_armado_reproduce_la_estructura_del_entregable_1(tmp_path):
    trabajo = tmp_path / "trabajo"
    dd.preparar_armado(trabajo)
    for script in ("01_descarga_consolidacion.py", "02_construir_panel.py"):
        assert (trabajo / "src" / script).read_bytes() == (dd.ARMADO / script).read_bytes()
    assert sorted(p.name for p in (trabajo / "data" / "raw").iterdir()) == ["divipola_municipios.csv",
                                                                         "pdet_municipios.csv"]
