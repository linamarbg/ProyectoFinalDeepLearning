# Guion de la defensa (Entregable 3)

Sirve para ensayar. Lo que se dice en cada diapositiva está en las notas del orador de
`sustentacion_e3.pptx` (sale de `guion.json`). Aquí van el reparto, las ideas que hay que dejar
claras y las respuestas a las preguntas difíciles. Todas las cifras salen de los archivos de
resultados del repositorio.

## 1. Reparto y tiempos (20 minutos)

Es una propuesta; ajústenla entre los dos.

| Bloque | Diapositivas | Tiempo | Quién |
| --- | --- | --- | --- |
| Problema, datos y EDA | 1 a 5 | 2 min | Lina |
| Benchmark, costo y demo en vivo | 6 a 8 | 3 min | Lina |
| Modelo original: limitación, mecanismo, novedad, demostración, desarrollo | 9 a 13 | 5 min | Camilo |
| Validación: protocolo, lo que sí demuestra, veredicto, evaluación ampliada | 14 a 17 | 6 min | Camilo (17: Lina, por M4 e ILINet) |
| Conclusiones y cierre | 18 y 19 | 2 min | los dos |

Antes de empezar, abran el dashboard (https://abastecimiento-sipsa-dl.onrender.com) unos dos
minutos antes, porque Render tarda unos 30 a 50 segundos en despertar. Si no carga, usen la app en
local con `python app.py`.

## 2. Las tres ideas que el docente debe llevarse

1. **El problema es real y difícil.** Una de cada cuatro semanas una ruta se cae a la mitad
   (28,2 %), y los modelos publicados se equivocan entre 1,20 y 1,26 veces más justo en esas
   semanas.
2. **El modelo original es una idea trazable y con garantía.** Toma la mezcla de expertos de
   Jacobs et al. (1991) y le cambia la pérdida: la compuerta se supervisa con el régimen observado.
   Además, demostramos que la red completa es Lipschitz.
3. **El resultado es honesto y está bien medido.** El original queda 2.º de 16, empatado con TFT.
   Tiene menor error que 13 de las 14 redes, con significancia (Holm) en 11, y es 2,6 veces más
   estable que TFT entre semillas. No supera a las redes por más de δ, así que R3 no se verifica.
   Con potencia de 0,99, eso es un hallazgo, no falta de datos.

## 3. Cómo contar el veredicto sin que suene a fracaso

Digan el resultado de frente y en una sola frase, sin rodeos:

> «R3 no se verifica. El original empata con el mejor modelo publicado y supera con significancia
> estadística a once de las catorce redes, pero ninguna ventaja es mayor que δ, el margen que
> fijamos antes de ver los resultados como el mínimo relevante.»

Después, el porqué importa:

> «La regla se escribió antes, la potencia era de 0,99 y el TOST confirma equivalencia. Si
> hubiéramos movido δ después de ver los datos, cualquier modelo habría "ganado". Preferimos un
> no verificado bien medido a una superioridad que no resiste el protocolo.»

Nunca digan que el original «supera» a las redes sin añadir «por menos de δ».

## 4. Preguntas probables y respuestas

### Sobre el resultado

**¿Entonces el modelo original no sirve?**
Sirve: llega al nivel de TFT con una arquitectura mucho más sencilla, una CNN causal del E1 de
159.894 parámetros, frente a los 6,7 millones de TFT. Además, es más estable entre semillas (DE
0,00045 frente a 0,00117) y tiene una garantía formal. Lo que no demuestra es superioridad
relevante, y eso lo dice el protocolo, no nosotros.

**Si es significativo en 11 de 14, ¿por qué no dicen que es mejor?**
Porque significancia estadística no es relevancia. Con 10 semillas y casi un año de semanas, la
prueba detecta diferencias de 0,0017. El margen relevante preregistrado es δ = 0,0032 (1 % del MAE
de la mediana), y todas las ventajas frente a las redes son menores. El TOST las declara
equivalentes en la práctica.

**¿Por qué δ = 0,0032 y no otro valor?**
Se fijó en el protocolo del E3, antes de la corrida definitiva, como el 1 % del MAE de la
referencia mediana. Está escrito en `experiments/protocolo.md`, con la etiqueta de git
`protocolo-e3`, que es anterior a los resultados.

**¿No faltaron semillas?**
No. La potencia conjunta para detectar δ en los 15 contrastes es de 0,99. Si el original fuera
mejor por δ o más, lo habríamos visto.

**¿Por qué 10 semillas y no 12?**
El original corrió 12, pero los rivales tenían 10. Para comparar pares de semillas usamos las 10
comunes, y lo declaramos como desviación en la sección 10 del protocolo.

### Sobre el diseño y el sesgo de selección

**¿Cuántas variantes probaron (Nd)?**
Tres: el original y dos ablaciones preregistradas, la compuerta fija en 0,5 y λ = 0. Las tres se
evaluaron en los bloques k1 a k3 con 5 semillas. La tasa de aprendizaje se eligió en k4 con la
semilla 0, y 2025 se evaluó una sola vez por semilla.

**¿Cómo fijaron λ?**
Con una regla escrita antes de terminar el desarrollo: λ = 0,5 se mantiene si gana a ambas
ablaciones en promedio y en 2 de 3 bloques. Ganó en los tres. Declaramos que ya habíamos visto 2 de
las 5 semillas cuando escribimos la regla.

**¿Las ablaciones muestran que la supervisión ayuda?**
En desarrollo, el original tuvo menor MAE que ambas: −0,00077 frente a la compuerta fija y −0,00018
frente a la variante sin supervisión. Son ventajas menores que δ, así que no prometían superioridad
en 2025, y así lo dijimos.

### Sobre los conjuntos adicionales (Lina)

**¿Generaliza el modelo?**
En parte. En ILINet queda 3.º de 16 y no es significativamente peor que ningún rival. En M4 queda
4.º y es peor que PatchTST (+0,00062, p de Holm 0,0068). Por eso la condición 4 no se cumple.

**¿Por qué quitaron Dominick?**
Por cómputo, y lo decidimos antes de entrenar cualquier modelo en él. Con los tiempos medidos en
M4, Dominick habría necesitado unas 100 horas de GPU. Su prueba nunca se evaluó, y la exclusión
está registrada como desviación en la sección 9 del preregistro.

### Sobre la demostración

**¿Qué supuesto de la demostración se viola en los datos?**
La cota supone el modelo en modo de evaluación y entradas en una bola acotada de radio R_z. Las
entradas reales tienen colas, con atípicos en cerca del 2 % de las filas, y los embeddings no son
continuos. Que los canales observado e iniciado sean 0/1 no rompe la cota, porque se demuestra en ℝ.

**¿Para qué sirve una cota tan holgada?**
Garantiza continuidad: perturbaciones pequeñas de la entrada no producen saltos arbitrarios. No
promete robustez práctica. Las pruebas verifican numéricamente que la cota acota el cociente
empírico.

### Sobre la novedad

**¿Qué es nuevo, si la mezcla de expertos es de 1991?**
La función de pérdida y el esquema de entrenamiento: la compuerta se supervisa todo el tiempo con
el régimen definido por el problema (razón < 0,5 en t+1). El trabajo más cercano, WL-MoE (Wang et
al., 2026), usa etiquetas de clustering y solo en una primera etapa. La contribución es acotada, y
así lo decimos.

**¿Y EliMoE, que también cambia la pérdida?**
Apareció al repetir la búsqueda el 30 de noviembre (El Mahtout y Ziel, 2026). Suma una pérdida
por experto para que cada experto aprenda aunque la compuerta le dé poco peso. Es un motivo
parecido al nuestro, pero no supervisa la compuerta ni usa el régimen. Nuestro término es λ·BCE
entre la compuerta y el régimen observado de t+1, y ese no lo encontramos.

**¿Buscaron en Scopus o en Web of Science?**
Desde el script no fue posible. Consultamos OpenAlex, arXiv y OpenAIRE, más búsqueda por citación y
en GitHub, el 28 y otra vez el 30 de noviembre, y lo declaramos como limitación.

### Sobre reproducibilidad y limitaciones

**¿Se puede reproducir?**
El código, los datos de prueba con su hash, los artefactos ONNX y la imagen de Docker están en el
repositorio, archivado en Zenodo con DOI 10.5281/zenodo.24640997. El original corrió en la GPU de
la Mac (MPS), que no es reproducible bit a bit. Eso está declarado, y la variación entre semillas
es mucho mayor que esa diferencia.

**¿2025 no estaba ya visto?**
Sí: se usó como prueba en un curso anterior, y lo declaramos como limitación. Por eso todas las
elecciones se hicieron en validación (k1 a k4) y nunca en 2025.

**¿Qué tan útiles son los intervalos?**
Están bien calibrados: cubren el 90,2 % en los 15 modelos y entre 89,3 % y 92,4 % en las semanas de
interrupción. Pero son anchos (±0,65 en y), así que el modelo distingue regímenes, no volúmenes
exactos.

### Sobre el uso de IA

**¿Qué hizo la herramienta de IA?**
Está en la declaración firmada. Escribió buena parte del código y de los textos por encargo de cada
uno. Las decisiones, las reglas preregistradas, las aprobaciones y esta sustentación son nuestras.

## 5. Ensayo

- Cronometren dos pasadas completas. Si se pasan, recorten la tabla de costo (diapositiva 7) y la
  de novedad (diapositiva 11), no el veredicto.
- Practiquen en voz alta la frase del veredicto de la sección 3 hasta que salga sin dudar.
- Repartan las preguntas: las de resultados, diseño y demostración para Camilo; las de datos,
  conjuntos adicionales y cómputo para Lina.
