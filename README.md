# Proyecto Final de Deep Learning

[![pruebas](https://github.com/linamarbg/ProyectoFinalDeepLearning/actions/workflows/pruebas.yml/badge.svg)](https://github.com/linamarbg/ProyectoFinalDeepLearning/actions/workflows/pruebas.yml)

Pronóstico del abastecimiento semanal de corredores de alimentos en Colombia (municipio de origen a central mayorista), con microdatos SIPSA-DANE de 2018 a 2025.

Autores: Lina Margarita Buelvas y Camilo Molina Guerrero.

Las decisiones del proyecto están en [DECISIONES.md](DECISIONES.md). Léelas antes de empezar.

## Datos

```bash
python3 src/descargar_datos.py --desde CARPETA
```

El script copia los archivos a `datos/` desde la carpeta privada de los autores y verifica su SHA-256. Cualquier otra persona puede armarlos desde los microdatos públicos del DANE con `--dane`; los pasos están en [src/armado_panel/README.md](src/armado_panel/README.md). El panel no se publica, y la carpeta `datos/` no se sube a git.

## Estructura

| Carpeta | Contenido | Responsable |
| --- | --- | --- |
| `src/` | Particiones, ventanas, modelos y entrenamiento | Lina |
| `preregistro/` | Piloto y preregistro fechado | Lina |
| `resultados/` | Métricas por corrida | Lina |
| `eda/` | Análisis exploratorio | Camilo |
| `estadistica/` | Comparación de modelos y pruebas de hipótesis | Camilo |
| `literatura/` | Búsquedas, tamizaje y selección de modelos | Ambos |
| `book/` | Informe en Jupyter Book | Ambos |

## Forma de trabajo

- Cada persona trabaja en su rama (`lina/...`, `camilo/...`) y solo en sus carpetas.
- La otra persona revisa cada pull request antes de fusionarla.
- Los checkpoints y las predicciones van en la carpeta compartida de Drive, no en git.

## Pruebas y entorno

Las pruebas corren en GitHub Actions con cada push a `main` y con cada pull request
([.github/workflows/pruebas.yml](.github/workflows/pruebas.yml)); el mismo flujo construye el libro.
Para correrlas en local en CPU, sin instalar nada fuera de Docker:

```bash
docker build -t proyecto-dl .
docker run --rm proyecto-dl
```

La imagen trae las versiones de `requirements.txt`, con torch para CPU. El panel no viene en ella;
para la prueba de humo con datos reales hay que montarlo:

```bash
docker run --rm -v "$PWD/datos:/proyecto/datos" proyecto-dl python3 src/prueba_humo.py
```

## Licencia y cita

El código está bajo licencia MIT ([LICENSE](LICENSE)); los microdatos de SIPSA-A siguen las
condiciones del DANE. Para citar el repositorio, ver [CITATION.cff](CITATION.cff). Las referencias
que citan el código, los documentos y el libro están en [references.bib](references.bib).
