# Informe en Jupyter Book

El libro no tiene copias del contenido. `armar_libro.py` toma cada página de su archivo en el
repositorio (los cuadernos de `eda/`, los documentos de `literatura/`, `DECISIONES.md`, el
preregistro y el README de `estadistica/`) y la reúne en `book/_fuente/`. Después construye el HTML
en `book/_build/html`. Las dos carpetas se generan y no se suben a git.

| Archivo | Contenido |
| --- | --- |
| `_config.yml`, `_toc.yml` | Configuración e índice (Jupyter Book 1) |
| `paginas/` | Las páginas que solo existen en el libro: inicio, estrategia de búsqueda y reproducción |
| `armar_libro.py` | Reúne, construye y publica |
| `capitulo_e2.py` | Genera las páginas del Entregable 2 (estructura A.4) desde los archivos de resultados; si falta uno, la página lo marca como pendiente |

Todo se lee de la rama que esté en el árbol de trabajo; para publicar, usar `main`.
La página de resultados se genera desde `resultados/referencias_validacion.csv`, así que sus cifras
no se escriben a mano. La página de inicio termina con el commit del que salió cada archivo.

## Construir y publicar

```bash
git fetch
python book/armar_libro.py              # construye
python book/armar_libro.py --publicar   # construye y sube el HTML a gh-pages del repositorio del sitio
```

El sitio se publica en el repositorio `camilomolinaguerrero-sudo/proyecto-final-dl-libro`, rama
`gh-pages`. Lina es colaboradora, así que cualquiera de los dos puede publicar. `--publicar`
necesita `ghp-import` (`pip install ghp-import`).
