# EDA (Camilo)

Secciones 1, 2.1 y 2.2-B del enunciado. Todo análisis que informa una decisión usa solo el
entrenamiento (semanas objetivo hasta el 2024-10-21). La prueba de 2025 solo entra en la comparación
entre particiones y en su huella (cuaderno 02).

| Archivo | Contenido |
| --- | --- |
| `01_problema_dataset.ipynb` | Definición formal, tipo de problema, pregunta, métricas, dataset y hash |
| `02_eda_general.ipynb` | Objetivo, calidad, sesgos, desplazamiento entre particiones, partición y huella de la prueba |
| `03_eda_series.ipynb` | STL, ADF/KPSS, ACF/PACF, longitud de la ventana, ARCH/BDS, faltantes, heterogeneidad, atípicos |
| `decisiones_para_modelos.md` | Ventana, política de faltantes y riesgos de fuga, para `src/` |
| `fuentes/*.py` | Fuente de cada cuaderno, en formato percent |
| `fuentes/aux_cobertura_envios.py` | Verificación opcional con los envíos de DANE, que no se descargan |
| `comun.py` | Rutas, partición de DECISIONES.md, huella y funciones de series |
| `datos_ml.py` | Copia de `src/datos.py` del proyecto de ML (commit `4632ab5`) |
| `resultados/*.json` | Toda cifra citada en los cuadernos sale de aquí |
| `figuras/*.png` | Figuras de los cuadernos |

## Reproducir

```bash
python3 src/descargar_datos.py
pip install pandas pyarrow numpy scipy scikit-learn statsmodels matplotlib nbformat nbclient ipykernel
python -m ipykernel install --user --name dl-sipsa
for n in 03_eda_series 02_eda_general 01_problema_dataset; do
  python eda/py2nb.py eda/fuentes/$n.py eda/$n.ipynb --ejecutar
done
```

El orden importa: el cuaderno 01 lee los resultados del 02 y del 03, y el 02 lee
`resultados/aux_cobertura_envios.json`. Ese archivo ya está en el repositorio; regenerarlo requiere
el archivo de envíos de DANE:
`python eda/fuentes/aux_cobertura_envios.py RUTA/sipsa_a_envios.parquet`.

Entorno usado: Python 3.11.16, pandas 3.0.6, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1,
statsmodels 0.15.0, matplotlib 3.11.2. Apple M5, macOS. Tiempo total de los tres cuadernos: menos de
un minuto.
