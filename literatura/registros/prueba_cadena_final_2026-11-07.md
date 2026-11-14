# Segunda búsqueda de prueba: cadena candidata

**Esta es una prueba para cerrar la cadena.** No es la búsqueda definitiva, no se exportó ningún registro y estos números no van al diagrama PRISMA. Continúa `prueba_wos_2026-11-07.md` y responde a `literatura/respuesta_camilo_prueba_wos.md`, en la rama `camilo/eda`.

- **Fecha de ejecución:** 2026-11-07
- **Acceso:** proxy de la Universidad del Norte
- **Ejecución:** Claude, desde la sesión de Lina

## Web of Science Core Collection, ediciones: All

### E. Propuesta de Camilo: 672 documentos

Es la cadena C (668) con frases de volumen. Esas frases solo agregan 4 documentos.

```text
TS=(("deep learning" OR "neural network*" OR LSTM OR GRU OR "temporal convolutional" OR transformer*) AND (forecast* OR "time series" OR "price prediction" OR "demand prediction" OR "supply prediction") AND ("food supply" OR "food market*" OR "food price*" OR "agri-food" OR "agricultural product*" OR "agricultural commodit*" OR "agricultural price*" OR "agricultural supply chain*" OR "vegetable price*" OR "food arrival*" OR "market arrival*" OR "agricultural shipment*" OR "supply volume*" OR ("wholesale market*" AND (food OR agricultur* OR vegetable* OR fruit* OR crop*))))
```

### F. Candidata: E con MLP, de 2018 a 2026: 644 documentos

```text
TS=(("deep learning" OR "neural network*" OR LSTM OR GRU OR "temporal convolutional" OR transformer* OR "multilayer perceptron" OR MLP) AND (forecast* OR "time series" OR "price prediction" OR "demand prediction" OR "supply prediction") AND ("food supply" OR "food market*" OR "food price*" OR "agri-food" OR "agricultural product*" OR "agricultural commodit*" OR "agricultural price*" OR "agricultural supply chain*" OR "vegetable price*" OR "food arrival*" OR "market arrival*" OR "agricultural shipment*" OR "supply volume*" OR ("wholesale market*" AND (food OR agricultur* OR vegetable* OR fruit* OR crop*)))) AND PY=(2018-2026)
```

### H. F con términos de volumen menos estrictos: 990 documentos

Reemplaza las frases de volumen por `((supply OR arrival* OR shipment* OR volume*) AND (food OR agricultur* OR vegetable* OR fruit* OR crop*))`. Agrega 347 documentos frente a F.

Se leyeron 36 títulos de la primera página de esos 347, ordenada por relevancia; algunos registros no cargaron. Esto no es tamizaje. La mayoría no trata de alimentos: lluvia, aguas subterráneas, carbón, electricidad, motores. Por eso se descarta esta variante.

## IEEE Xplore

### F, traducida: 697 resultados

Búsqueda en todos los metadatos, sin campo, con el filtro de años 2018 a 2026. El índice no es igual al `TS` de Web of Science, así que los conteos no se comparan directamente. IEEE Xplore aceptó la cadena completa, incluidos los comodines dentro de comillas.

```text
("deep learning" OR "neural network*" OR LSTM OR GRU OR "temporal convolutional" OR transformer* OR "multilayer perceptron" OR MLP) AND (forecast* OR "time series" OR "price prediction" OR "demand prediction" OR "supply prediction") AND ("food supply" OR "food market*" OR "food price*" OR "agri-food" OR "agricultural product*" OR "agricultural commodit*" OR "agricultural price*" OR "agricultural supply chain*" OR "vegetable price*" OR "food arrival*" OR "market arrival*" OR "agricultural shipment*" OR "supply volume*" OR ("wholesale market*" AND (food OR agricultur* OR vegetable* OR fruit* OR crop*)))
```

## Qué sale de esta prueba

- La cadena F funciona en las dos bases de Lina. Falta traducirla y probarla en Scopus y arXiv, que son de Camilo.
- Los términos de volumen casi no cambian el resultado, así que el análisis de sensibilidad solo con estudios de volumen puede quedar con pocos estudios.
- WoS e IEEE Xplore suman 1.341 registros antes de quitar duplicados. Falta sumar Scopus y arXiv para estimar el trabajo de tamizaje.
