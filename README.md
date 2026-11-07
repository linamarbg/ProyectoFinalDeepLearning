# Proyecto Final de Deep Learning

Pronóstico del abastecimiento semanal de corredores de alimentos en Colombia (municipio de origen a central mayorista), con microdatos SIPSA-DANE de 2018 a 2025.

Autores: Lina Margarita Buelvas y Camilo Molina Guerrero.

Las decisiones del proyecto están en [DECISIONES.md](DECISIONES.md). Léelas antes de empezar.

## Datos

```bash
python3 src/descargar_datos.py
```

El script descarga los archivos a `datos/`, desde el [repositorio público del proyecto anterior](https://github.com/linamarbg/Entregable3MachineLearningProject), y verifica su SHA-256. La carpeta `datos/` no se sube a git.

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
