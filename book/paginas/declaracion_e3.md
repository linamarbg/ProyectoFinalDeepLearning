# Declaración de autoría, contribuciones y uso de herramientas (Entregable 3)

## Autores

Lina Margarita Buelvas y Camilo Molina Guerrero.

## Contribuciones

Según el historial de git, desde el 2026-11-24 hay 6 commits de Lina y 24 de Camilo, en ramas
distintas. Lo que sigue es lo que hay en el repositorio, por persona; cada uno lo corrige o lo
completa.

**Lina Margarita Buelvas** (ramas `lina/*`):
- semillas 9 y 10 de los 15 modelos, y el análisis del E2 repetido con diez semillas
  (`src/semillas_e3.py`, `resultados/semillas_e3/`);
- conjuntos adicionales: selección de M4, Dominick e ILINet antes de correr cualquier modelo,
  descarga con hash, adaptador al panel y prueba congelada (`src/conjuntos_adicionales.py`,
  `src/panel_adicional.py`), y su preregistro (`preregistro/conjuntos_adicionales.md`), aprobado
  por Lina el 2026-11-25;
- la exclusión de Dominick por cómputo, decidida antes de entrenar cualquier modelo en él y
  registrada como desviación en la sección 9 del preregistro;
- las corridas en GPU de Colab de la familia en ILINet y en M4, repartidas en cuatro partes y dos
  cuentas (`src/corridas_adicionales.py`), y la del modelo original en M4;
- referencias ingenuas y δ de cada conjunto adicional (`src/referencias_adicionales.py`);
- unión de las partes de M4, condición 4 de R3 y análisis entre conjuntos
  (`src/analisis_conjuntos_e3.py`, `resultados/conjuntos_adicionales/analisis_e3/`);
- correcciones del libro, de la ficha del modelo y de la presentación con M4, y publicación del libro
  del 2026-11-29.

**Camilo Molina Guerrero** (ramas `camilo/*`, PR #20 a #37):
- estándar, protocolo y análisis de potencia del E3 (`experiments/`);
- modelo original, demostración de la cota de Lipschitz y script de corridas
  (`src/modelo_original.py`, `experiments/lipschitz.md`, `src/original_e3.py`);
- análisis confirmatorio con la regla R3 (`estadistica/ejecutar_e3.py`);
- exportación de los 16 modelos a ONNX, con costo y cuantización (`src/exportar*.py`);
- incertidumbre y Pareto (`estadistica/incertidumbre_e3.py`);
- dashboard (`app.py`, `pages/`, `dashboard/`);
- infraestructura (CI, Docker, licencia, CITATION y referencias);
- fichas, tabla maestra, bloque A y bloque B, y capítulo del E3 en el libro;
- desarrollo, tasa y corrida definitiva del modelo original, y el original en ILINet, corridos en su
  computador;
- revisión de literatura y matriz de novedad (`experiments/novedad.md`);
- despliegue del dashboard en Render y publicación del libro;
- presentación de la sustentación (`presentacion/`).

## Uso de herramientas de inteligencia artificial

**Herramienta.** Claude (Anthropic), en la aplicación Claude Code, la misma que se declaró en los
entregables 1 y 2.

**Lado de Camilo.** En el Entregable 3, la herramienta hizo lo siguiente por encargo de Camilo:
- escribió el código, las pruebas y los documentos de las ramas `camilo/*` (PR #20 a #37), entre
  ellos el modelo original, la demostración, los análisis, el libro, el dashboard y la presentación;
- corrió en su computador las verificaciones, el desarrollo, la tasa y la definitiva del original y el
  original en ILINet, y desplegó el dashboard en Render;
- hizo la búsqueda de literatura en OpenAlex, arXiv y OpenAIRE para la matriz de novedad;
- redactó los correos de coordinación con Lina enviados desde su cuenta.

Las decisiones fueron de Camilo, y quedaron registradas en la conversación con la herramienta y en
los correos:
- mantener Dominick como tercer conjunto adicional y, el 2026-11-30, aceptar su exclusión por cómputo,
  que propuso Lina (sección 9 de `preregistro/conjuntos_adicionales.md`);
- correr la definitiva del original en su computador y no en el Colab de Lina;
- hacer el análisis R3 con las 10 semillas comunes, como desviación declarada, en lugar de correr las
  semillas 11 y 12 de los rivales;
- correr en su computador solo lo liviano (ILINet) y dejar a Lina M4 y Dominick;
- publicar el libro, desplegar el dashboard desde una rama del repositorio y reservar el DOI en Zenodo
  sin publicarlo hasta que Lina esté de acuerdo.

La herramienta no tomó decisiones de diseño ni de análisis por su cuenta. Las reglas de decisión, como
la de λ, la R3 y la selección en validación, quedaron escritas antes de ver los resultados que
deciden, y lo que se vio antes se declara.

Camilo revisó los resultados, las cifras y las decisiones que la herramienta le presentó durante el
trabajo, y aprobó cada desviación declarada, cada correo y cada publicación. Él mismo entró a las
cuentas de Render y de Zenodo. No revisó línea por línea el código que escribió la herramienta: su
revisión fue de resultados y de decisiones. Las correcciones de cifras y de redacción que la
herramienta hizo sobre su propio texto quedaron en el historial de git.

**Lado de Lina.** En el Entregable 3, la herramienta hizo lo siguiente por encargo de Lina:
- escribió el código, las pruebas y los textos de las ramas `lina/*` y de `lina/contrastes-m4`;
- preparó y lanzó los cuadernos de Colab, vigiló las corridas y las retomó tras los cortes;
- juntó los resultados de M4 y verificó que no hubiera corridas repetidas ni evaluaciones de la
  prueba sin constancia;
- redactó los correos de coordinación con Camilo, que Lina revisó antes de enviarlos desde su
  cuenta, y el guion de la sustentación.

Las decisiones fueron de Lina: el reparto de las corridas entre cuentas, la exclusión de Dominick, la
aprobación del preregistro de los conjuntos adicionales y el tamizaje de la literatura del E1.

Lina revisó el preregistro de los conjuntos adicionales antes de aprobarlo, el estado de cada corrida
en Colab y los resultados de M4 antes de unirlos, y leyó cada correo antes de autorizar su envío.
Corrigió o rechazó propuestas de la herramienta: mantuvo las corridas en Tesla T4 cuando la
herramienta propuso pasarlas a A100, pidió esperar una GPU en su cuenta en lugar de correr en CPU, y
dio el permiso de Drive de cada sesión de Colab ella misma.

**Lo que no hizo ninguna herramienta.** La elección del problema y de los datos (el abastecimiento de
los corredores con los microdatos SIPSA del DANE), las decisiones registradas en `DECISIONES.md`, la
decisión de tamizaje de cada registro de la literatura, la aprobación de los preregistros, la
exclusión de Dominick, la aprobación de cada envío y de cada publicación, la sustentación oral y
estas firmas.

## Archivo y cita

El repositorio de esta entrega está archivado en Zenodo con el DOI
[10.5281/zenodo.24640997](https://doi.org/10.5281/zenodo.24640997), versión `e3-2026-11-28`, licencia
MIT. Lo creó Camilo el 2026-11-28 como borrador con el DOI reservado, y se publica cuando los dos
autores lo aprueben. Hasta entonces, el enlace del DOI no resuelve. La forma de citarlo está en
`CITATION.cff`.

## Firmas

| Autor | Firma | Fecha |
| --- | --- | --- |
| Lina Margarita Buelvas | Lina Margarita Buelvas (firmado) | 2026-11-29 |
| Camilo Molina Guerrero | Camilo Molina Guerrero (firmado) | 2026-11-30 |
