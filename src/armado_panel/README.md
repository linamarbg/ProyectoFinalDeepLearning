# Armado del panel desde el DANE

Copia sin cambios de los scripts que arman el panel en el Entregable 1 del curso de Machine Learning (repositorio `ml-sipsa-abastecimiento`, commit `7478ac9`, de Camilo Molina Guerrero y Lina Margarita Buelvas). `src/descargar_datos.py --dane` los corre.

| Archivo | Qué hace |
| --- | --- |
| `01_descarga_consolidacion.py` | Lee los 18 ZIP de SIPSA-A y los consolida en un registro por envío |
| `02_construir_panel.py` | Arma el panel semanal de corredores, el objetivo y las variables |
| `raw/divipola_municipios.csv` | Códigos y coordenadas de los municipios |
| `raw/pdet_municipios.csv` | Municipios PDET |
| `requirements.txt` | Versiones con las que el panel sale idéntico byte a byte |

## Fuentes

- **SIPSA-A 2018-2025:** Fuente: Departamento Administrativo Nacional de Estadística: www.dane.gov.co. Catálogo de microdatos 697 (<https://microdatos.dane.gov.co/index.php/catalog/697>). Los microdatos no están en este repositorio, y el panel que se arma con ellos tampoco.
- **DIVIPOLA con coordenadas** (<https://www.datos.gov.co/d/gdxc-w37w>) y **municipios PDET** (<https://www.datos.gov.co/d/idrk-ba8y>): datos.gov.co, licencia CC BY-SA 4.0. Se redistribuyen sin cambios, con la misma licencia.

## Verificación

El 2026-11-11 se descargaron los 18 ZIP del catálogo 697 (1,81 GB) y se corrieron estos scripts con las versiones de `requirements.txt` y Python 3.13. El panel salió idéntico al de los autores: SHA-256 `30ead68472fc5718bf4c2a308db8e854a3f1329923c6f55adb6194da6b54b93d`, 744.921 filas. El DANE había modificado el catálogo el 2026-10-15, después de armar el panel original, y eso no cambió los datos.

## Uso

```bash
python3 -m venv ~/.venvs/armado_panel
```

```bash
~/.venvs/armado_panel/bin/pip install -r src/armado_panel/requirements.txt
```

```bash
python3 src/descargar_datos.py --dane --python ~/.venvs/armado_panel/bin/python
```

Los ZIP quedan en `datos/dane_zips/`, que no se sube a git.
