# Búsqueda de prueba en Web of Science

**Esta es una prueba para ajustar la cadena.** No es la búsqueda definitiva, no se exportó ningún registro y estos números no van al diagrama PRISMA.

- **Fecha de ejecución:** 2026-11-07
- **Base:** Web of Science Core Collection, ediciones: All
- **Acceso:** proxy de la Universidad del Norte
- **Ejecución:** Claude, desde la sesión de Lina

## Cadenas y número de resultados

### A. Borrador de `DECISIONES.md`: 255 documentos

```text
TS=(("deep learning" OR "neural network*" OR LSTM OR GRU OR "temporal convolutional") AND (forecast* OR predict*) AND ("food supply" OR "food market*" OR "agri-food" OR "agricultural supply chain*" OR "wholesale market*"))
```

### B. Borrador, con «wholesale market» solo para alimentos: 242 documentos

```text
TS=(("deep learning" OR "neural network*" OR LSTM OR GRU OR "temporal convolutional") AND (forecast* OR predict*) AND ("food supply" OR "food market*" OR "agri-food" OR "agricultural supply chain*" OR ("wholesale market*" AND (food OR agricultur* OR vegetable* OR fruit* OR crop*))))
```

### C. Cadena ampliada: 668 documentos

Agrega `transformer*`, cambia `predict*` por términos de pronóstico y amplía los términos de alimentos.

```text
TS=(("deep learning" OR "neural network*" OR LSTM OR GRU OR "temporal convolutional" OR transformer*) AND (forecast* OR "time series" OR "price prediction" OR "demand prediction" OR "supply prediction") AND ("food supply" OR "food market*" OR "food price*" OR "agri-food" OR "agricultural product*" OR "agricultural commodit*" OR "agricultural price*" OR "agricultural supply chain*" OR "vegetable price*" OR ("wholesale market*" AND (food OR agricultur* OR vegetable* OR fruit* OR crop*))))
```

### D. Cadena C, de 2018 a 2026: 636 documentos

```text
TS=(("deep learning" OR "neural network*" OR LSTM OR GRU OR "temporal convolutional" OR transformer*) AND (forecast* OR "time series" OR "price prediction" OR "demand prediction" OR "supply prediction") AND ("food supply" OR "food market*" OR "food price*" OR "agri-food" OR "agricultural product*" OR "agricultural commodit*" OR "agricultural price*" OR "agricultural supply chain*" OR "vegetable price*" OR ("wholesale market*" AND (food OR agricultur* OR vegetable* OR fruit* OR crop*)))) AND PY=(2018-2026)
```

## Lectura rápida de la primera página

Se leyeron solo los títulos de la primera página, ordenada por relevancia; algunos registros no cargaron. Esto no es tamizaje, y la proporción no se puede extender al resto de los resultados.

- **Cadena A:** unos 8 de 39 títulos tratan de pronosticar una variable de alimentos o agricultura en el tiempo.
- **Cadena C:** unos 28 de 44 títulos cumplen lo mismo. La mayoría pronostica precios, no abastecimiento.

## Uso previo de SIPSA

- `TS=(SIPSA AND Colombia*) OR ALL=(SIPSA AND DANE)`: 0 documentos.
- `TS=(SIPSA)`: 4 documentos. Dos de ellos, los únicos que cargaron, tratan de adhesivos de silicona.

Esta búsqueda mira sobre todo título, resumen y palabras clave. Un estudio que use SIPSA sin nombrarlo ahí no aparece, así que no demuestra que el dataset no se haya usado.

## Por decidir entre Lina y Camilo

1. La cadena definitiva.
2. Si los estudios de pronóstico de precios cuentan como relevantes para un problema de abastecimiento. Hay que fijarlo antes del tamizaje.
3. Cómo justificar el uso previo del dataset si tampoco aparece en las demás bases.
