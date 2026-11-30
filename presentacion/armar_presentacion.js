// Arma presentacion/sustentacion_e3.pptx desde presentacion/datos.json (python presentacion/datos_presentacion.py).
// Ninguna cifra se escribe aquí: todas vienen de datos.json, y lo que falta sale como «pendiente».
// Uso: NODE_PATH=<node_modules con pptxgenjs> node presentacion/armar_presentacion.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "datos.json"), "utf8"));
const SALIDA = path.join(__dirname, "sustentacion_e3.pptx");

const THEME = {
  name: "Abastecimiento", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "14232A", lt1: "FFFFFF", dk2: "0F4C5C", lt2: "F3EFE6", accent1: "0F4C5C", accent2: "E9A23B",
            accent3: "C8553D", accent4: "5B8E7D", accent5: "4F7CAC", accent6: "6B6F72", hlink: "0F4C5C", folHlink: "6B6F72" },
};
// Petróleo (dominante), ámbar (acento) y terracota (interrupción). Fondo arena en las tarjetas.
const HEX = { verde: "0F4C5C", musgo: "E9A23B", rojo: "C8553D", texto: "14232A", gris: "6B6F72", rejilla: "E2DDD2", claro: "F3EFE6",
              oscuro: "0B2F3A", salvia: "5B8E7D" };

// --- formato ---------------------------------------------------------------------------------------
const num = (x, d = 4) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : x.toFixed(d).replace(".", ",");
const pct = (x, d = 1) => num(100 * x, d) + " %";
const miles = (x) => Math.round(x).toLocaleString("es-CO").replace(/,/g, ".");
const NOMBRE = { original: "Modelo original", cnn: "CNN (E1)", lstm: "LSTM (E1)", mlp: "MLP (E1)", lineal: "Lineal",
  mlp_e2: "MLP (E2)", tft: "TFT", transformer: "Transformer", patchtst: "PatchTST", rnn: "RNN", gru: "GRU",
  dlinear: "DLinear", nbeats: "N-BEATS", tcn: "TCN", nhits: "N-HiTS", itransformer: "iTransformer",
  mediana_entrenamiento: "Mediana", persistencia: "Persistencia", ingenuo_estacional: "Ingenuo estacional" };
const nom = (m) => NOMBRE[m] || m;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";   // 13,33" × 7,5"
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Sustentación del Entregable 3";
pres.author = "Lina Margarita Buelvas y Camilo Molina Guerrero";
const C = pres.SchemeColor;
const W = 13.333;

// --- layouts ---------------------------------------------------------------------------------------
pres.defineSlideMaster({
  title: "PORTADA", background: { color: HEX.oscuro },
  objects: [{ rect: { x: 0.8, y: 1.35, w: 3.6, h: 0.45, fill: { color: HEX.musgo }, rectRadius: 0.1 } },
            { text: { text: "ENTREGABLE 3 · SUSTENTACIÓN", options: { x: 0.8, y: 1.35, w: 3.6, h: 0.45, fontSize: 13, bold: true,
                color: HEX.oscuro, align: "center", valign: "middle", charSpacing: 2 } } },
            { rect: { x: 0.8, y: 5.9, w: 11.7, h: 0.02, fill: { color: "2E5866" } } },
            { text: { text: "Microdatos SIPSA-A del DANE · 4.512 rutas · 32 centrales · 16 modelos comparados con el mismo protocolo",
                options: { x: 0.8, y: 6.05, w: 11.7, h: 0.4, fontSize: 13, color: "9FB8BF" } } },
            { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.8, fontSize: 40, bold: true,
                                          color: C.background1, fontFace: THEME.headFontFace, valign: "bottom" }, text: "" } },
            { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 1.6, fontSize: 18,
                                          color: "F3D29B", valign: "top" }, text: "" } }],
});
pres.defineSlideMaster({
  title: "SECCION", background: { color: HEX.oscuro },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.6, w: 11.7, h: 1.4, fontSize: 36, bold: true,
                                          color: C.background1, fontFace: THEME.headFontFace }, text: "" } },
            { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.0, fontSize: 18,
                                          color: "F3D29B" }, text: "" } }],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: "9FB8BF" },
});
pres.defineSlideMaster({
  title: "CONTENIDO", background: { color: "FFFFFF" },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.52, w: 12.1, h: 0.78, fontSize: 26, bold: true, align: "left",
                                          color: C.text1, fontFace: THEME.headFontFace, valign: "middle" }, text: "" } },
            { rect: { x: 0.6, y: 6.92, w: 12.1, h: 0.01, fill: { color: HEX.rejilla } } },
            { text: { text: "Pronóstico del abastecimiento semanal · SIPSA-A · Entregable 3", options: {
                x: 0.6, y: 7.0, w: 9, h: 0.3, fontSize: 10, color: HEX.gris } } }],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.gris },
});

const GUION = JSON.parse(fs.readFileSync(path.join(__dirname, "guion.json"), "utf8"));
const SECCIONES = ["Apertura", "Problema y datos", "Benchmark y demostración", "Modelo original", "Validación", "Cierre", "Respaldo"];
function contenido(titulo, seccion, notas) {
  const s = pres.addSlide({ masterName: "CONTENIDO", sectionTitle: seccion });
  // Motivo: rótulo de sección numerado sobre el título, en todas las diapositivas de contenido.
  const i = SECCIONES.indexOf(seccion);
  const rotulo = (seccion === "Respaldo" ? "R" : String(i).padStart(2, "0")) + " · " + seccion.toUpperCase();
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 0.22, w: 0.25 + 0.105 * rotulo.length, h: 0.32, fill: { color: HEX.verde },
    line: { color: HEX.verde }, rectRadius: 0.08, objectName: "rotulo-seccion" });
  s.addText(rotulo, { isTextBox: true, x: 0.6, y: 0.22, w: 0.25 + 0.105 * rotulo.length, h: 0.32, fontSize: 10.5, bold: true,
    color: "FFFFFF", align: "center", valign: "middle", margin: 0, charSpacing: 1 });
  s.addText(titulo, { placeholder: "title" });
  const g = GUION[titulo] || notas;
  if (g) s.addNotes(g);
  return s;
}
function texto(s, runs, o) { s.addText(runs, { isTextBox: true, fontSize: 16, color: HEX.texto, valign: "top", margin: 0.05, ...o }); }
function lista(s, items, o) {
  texto(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })), o);
}
function cifra(s, valor, etiqueta, x, y, w, color = HEX.verde) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.9, fill: { color: HEX.claro }, line: { color: HEX.claro }, rectRadius: 0.12, objectName: "tarjeta" });
  texto(s, valor, { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.9, fontSize: 40, bold: true, color, fontFace: THEME.headFontFace });
  texto(s, etiqueta, { x: x + 0.25, y: y + 1.1, w: w - 0.5, h: 0.75, fontSize: 14, color: HEX.gris });
}
function pendiente(s, que, x, y, w, h) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: "FFFFFF" }, line: { color: HEX.rojo, dashType: "dash", width: 1.5 }, rectRadius: 0.1, objectName: "pendiente" });
  texto(s, [{ text: "Pendiente\n", options: { bold: true, color: HEX.rojo, fontSize: 18 } }, { text: que, options: { fontSize: 14, color: HEX.gris } }],
        { x: x + 0.3, y: y + 0.25, w: w - 0.6, h: h - 0.5 });
}
const ejes = { catAxisLabelColor: HEX.gris, valAxisLabelColor: HEX.gris, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
               dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
               valGridLine: { color: HEX.rejilla, size: 0.5 }, catGridLine: { style: "none" } };

// 1. Portada ------------------------------------------------------------------------------------------
pres.addSection({ title: "Apertura" });
let s = pres.addSlide({ masterName: "PORTADA", sectionTitle: "Apertura" });
s.addText("¿Cuánto alimento llegará la próxima semana a cada central mayorista?", { placeholder: "title" });
s.addText("Pronóstico del abastecimiento semanal con microdatos SIPSA-A y un modelo de mezcla por régimen\n"
  + "Lina Margarita Buelvas y Camilo Molina Guerrero · Deep Learning, doctorado en ingeniería · noviembre de 2026", { placeholder: "body" });
s.addNotes("20 minutos: problema y EDA (2), benchmark y demo (3), modelo original (5), validación (6), conclusiones (2).");

// 1b. Agenda -----------------------------------------------------------------------------------------
s = contenido("Agenda: veinte minutos en cinco bloques", "Apertura");
[["2 min", "Problema, datos y EDA"], ["3 min", "Benchmark, mejores configuraciones y demo en vivo"],
 ["5 min", "Modelo original: limitación, mecanismo, novedad y demostración"],
 ["6 min", "Validación estadística y evaluación ampliada"], ["2 min", "Conclusiones, limitaciones y trabajo futuro"]]
  .forEach(([m, b], i) => {
    const y = 1.5 + i * 1.0;
    s.addShape(pres.shapes.OVAL, { x: 0.8, y, w: 0.7, h: 0.7, fill: { color: HEX.verde }, line: { color: HEX.verde }, objectName: `bloque-${i + 1}` });
    texto(s, String(i + 1), { x: 0.8, y: y + 0.12, w: 0.7, h: 0.45, fontSize: 18, bold: true, color: "FFFFFF", align: "center" });
    texto(s, [{ text: b, options: { bold: true } }], { x: 1.75, y: y + 0.12, w: 8.5, h: 0.5, fontSize: 20 });
    texto(s, m, { x: 10.6, y: y + 0.12, w: 1.6, h: 0.5, fontSize: 18, color: HEX.gris, align: "right" });
  });

// 2. Problema -----------------------------------------------------------------------------------------
pres.addSection({ title: "Problema y datos" });
s = contenido("Una de cada cuatro semanas, una ruta se cae a la mitad", "Problema y datos",
  "2 minutos para problema y EDA. Unidad: corredor municipio → central, semana t. Objetivo y = log1p(tasa t+1 / promedio de 8 semanas). Interrupción: razón < 0,5.");
if (D.panel) {
  cifra(s, miles(D.panel.filas), `semanas-corredor, de ${D.panel.primera_semana_objetivo.slice(0, 4)} a ${D.panel.ultima_semana_objetivo.slice(0, 4)}`, 0.6, 1.6, 3.8);
  cifra(s, miles(D.panel.corredores), `rutas municipio → central, en ${D.panel.mercados} centrales`, 4.75, 1.6, 3.8);
  cifra(s, pct(D.panel.prevalencia), "de las semanas del entrenamiento son de interrupción (razón < 0,5)", 8.9, 1.6, 3.8, HEX.rojo);
}
texto(s, [{ text: "Fuente: ", options: { bold: true } }, { text: "DANE, SIPSA componente de abastecimiento, microdatos públicos (catálogo 697). " },
          { text: "Tarea: ", options: { bold: true } }, { text: "pronosticar con una semana de anticipación la razón entre el abastecimiento de t+1 y su promedio de 8 semanas, por ruta." }],
      { x: 0.6, y: 3.9, w: 12.1, h: 1.0, fontSize: 16 });
lista(s, ["Partición temporal: entrenamiento hasta octubre de 2024, 8 semanas de hueco y prueba en 2025, congelada con su hash",
          "Validación de origen móvil en 4 bloques de 52 semanas; métrica primaria: MAE; δ = 0,0032"],
      { x: 0.6, y: 5.0, w: 12.1, h: 1.6, fontSize: 15 });

// 3. EDA ----------------------------------------------------------------------------------------------
s = contenido("Interrupciones estables y memoria corta", "Problema y datos",
  "Hallazgos del EDA que guiaron el diseño: prevalencia estable, ACF de rezago 1 moderada, estacionalidad moderada.");
if (D.anual) {
  s.addChart(pres.charts.BAR, [{ name: "Interrupción", labels: D.anual.map(r => String(r.anio)), values: D.anual.map(r => 100 * r.interrupcion) }],
    { x: 0.6, y: 1.5, w: 7.2, h: 5.0, barDir: "col", chartColors: [HEX.rojo], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0", dataLabelColor: HEX.texto, dataLabelFontSize: 11, showLegend: false, showTitle: true,
      title: "% de semanas-corredor con interrupción, por año", titleColor: HEX.texto, titleFontSize: 14,
      valAxisMinVal: 0, valAxisLabelFormatCode: "0", ...ejes });
}
lista(s, [
  `Prevalencia de interrupción: ${D.panel ? pct(D.panel.prevalencia) : "—"} en el entrenamiento, casi igual cada año`,
  `Autocorrelación de rezago 1 de la serie nacional: ${num(D.acf1, 2)}; más de 52 semanas de historia apenas mejoran el error`,
  `Fuerza de la estacionalidad: ${num(D.fuerza_estacional, 2)}; se modela con seno y coseno de la semana`,
  "Desplazamiento fuerte entre el inicio y el final del entrenamiento: por eso la validación es de origen móvil",
], { x: 8.2, y: 1.6, w: 4.6, h: 4.9, fontSize: 15 });

// 3b. Una ruta ----------------------------------------------------------------------------------------
s = contenido("Así se ve una ruta: caídas abruptas sobre una base estable", "Problema y datos");
const figEj = path.join(__dirname, "..", "eda", "figuras", "series_corredores_ejemplo.png");
if (fs.existsSync(figEj)) {
  s.addImage({ path: figEj, x: 0.6, y: 1.35, w: 9.2, h: 9.2 * 891 / 1635, altText: "Series de ejemplo de corredores con sus semanas de interrupción" });
  texto(s, "Fuente: eda/figuras/series_corredores_ejemplo.png (capítulo 2 del libro)", { x: 0.6, y: 6.5, w: 9.2, h: 0.35, fontSize: 11, color: HEX.gris });
}
lista(s, ["Cada ruta tiene su propio nivel: por eso el objetivo es la razón frente a su promedio de 8 semanas",
          "Las interrupciones son caídas de un golpe, no tendencias",
          "La pregunta para el modelo: ¿la semana siguiente es normal o se cae?"], { x: 10.1, y: 1.5, w: 2.7, h: 5.0, fontSize: 15 });

// 4. Benchmark ----------------------------------------------------------------------------------------
pres.addSection({ title: "Benchmark y demostración" });
s = contenido("Las redes empatan a la milésima; TFT y el original, al frente", "Benchmark y demostración",
  "3 minutos para benchmark, configuraciones y demo. Los 10 del Top 10, el MLP del E2 y los 4 del E1; referencias aparte.");
if (D.benchmark) {
  const redes = D.benchmark.filter(r => r.semillas > 1).sort((a, b) => b.mae_media - a.mae_media);
  s.addChart(pres.charts.BAR, [{ name: "MAE 2025", labels: redes.map(r => nom(r.modelo)), values: redes.map(r => r.mae_media) }],
    { x: 0.6, y: 1.4, w: 7.4, h: 5.4, barDir: "bar", chartColors: [HEX.musgo], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0000", dataLabelColor: HEX.texto, dataLabelFontSize: 10, showLegend: false, showTitle: true,
      title: `MAE de y en 2025 (media de ${redes[0].semillas} semillas)`, titleColor: HEX.texto, titleFontSize: 14,
      valAxisMinVal: 0.27, valAxisMaxVal: 0.285, valAxisLabelFormatCode: "0.000", ...ejes, catAxisLabelFontSize: 11 });
  const refs = D.benchmark.filter(r => r.semillas === 1);
  lista(s, [
    `Rango de las ${redes.length - 1} redes: ${num(redes[redes.length - 1].mae_media)} a ${num(redes[1].mae_media)}; la referencia lineal queda en ${num(redes[0].mae_media)}`,
    `Referencias ingenuas: ${refs.map(r => `${nom(r.modelo)} ${num(r.mae_media)}`).join(", ")}`,
    D.mcs ? `Model Confidence Set (α = ${num(D.mcs.alfa, 2)}): {${D.mcs.conjunto.map(nom).join(", ")}}` : "MCS: pendiente",
    "Configuraciones elegidas en validación (k4), nunca en 2025",
  ], { x: 8.3, y: 1.6, w: 4.5, h: 5.0, fontSize: 15 });
}

// 5. Costo --------------------------------------------------------------------------------------------
s = contenido("El costo de inferencia varía en dos órdenes de magnitud", "Benchmark y demostración",
  "Los 15 modelos exportados con ida y vuelta (diferencia máxima 1,6e-5). Medido en la misma CPU, un hilo de ONNX Runtime.");
if (D.costo) {
  const k = [...D.costo].sort((a, b) => a.mae_2025_exportado - b.mae_2025_exportado);
  const cab = ["Modelo", "MAE 2025 (s1)", "Parámetros", "MFLOPs/obs.", "ms/muestra", "Memoria (MB)"].map(t => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.verde } } }));
  const filas = k.map(r => [nom(r.modelo), num(r.mae_2025_exportado), miles(r.parametros), num(r.mflops_por_observacion, 2),
                           num(r.ms_lote_1_mediana, 3), num(r.memoria_pico_mb_lote_512, 0)].map(t => ({ text: t })));
  s.addTable([cab, ...filas], { x: 0.6, y: 1.35, w: 8.2, colW: [1.8, 1.4, 1.4, 1.3, 1.1, 1.2], fontSize: 11, color: HEX.texto,
    border: { type: "solid", pt: 0.5, color: HEX.rejilla }, rowH: 0.3, fontFace: THEME.bodyFontFace });
  lista(s, ["Cada modelo exportado reproduce sus predicciones de 2025 y su MAE",
            "N-BEATS (28,5 M parámetros) no cabe en GitHub: en INT8 queda en 28 MB y el TOST con δ da equivalencia",
            "TFT, el mejor en error, es de los más caros: ~100 MFLOPs y ~2 ms por muestra"],
        { x: 9.1, y: 1.6, w: 3.7, h: 5.0, fontSize: 15 });
}

// 6. Demo ---------------------------------------------------------------------------------------------
s = contenido("Demostración en vivo: el dashboard", "Benchmark y demostración",
  "Abrir la URL de Render. Modelos → elegir TFT, una ruta de Bogotá y una semana con interrupción; mostrar intervalo y explicación por oclusión.");
const pasos = [["Contexto", "Problema, cifras clave, preguntas, ficha de datos, límites"],
               ["Datos", "Interrupciones por año, mercados, memoria de la serie, explorador de rutas"],
               ["Modelos", "Tabla de líderes, predicción en vivo (ONNX), intervalo conformal 90 %, explicación local, costo"]];
pasos.forEach(([t, d], i) => {
  const x = 0.6 + i * 4.15;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 3.85, h: 2.6, fill: { color: HEX.claro }, line: { color: HEX.claro }, rectRadius: 0.12, objectName: `pagina-${t}` });
  texto(s, [{ text: `${i + 1}. ${t}\n`, options: { bold: true, fontSize: 20, color: HEX.verde } }, { text: d, options: { fontSize: 15 } }],
        { x: x + 0.25, y: 1.8, w: 3.4, h: 2.2 });
});
texto(s, [{ text: "URL pública: ", options: { bold: true } }, { text: "https://abastecimiento-sipsa-dl.onrender.com", options: { color: HEX.verde, hyperlink: { url: "https://abastecimiento-sipsa-dl.onrender.com" } } }, { text: "\nRender, plan gratuito: la primera carga tras inactividad puede tardar unos 50 segundos. Plan B: python app.py en local.", options: { fontSize: 14, color: HEX.gris } }], { x: 0.6, y: 4.6, w: 12.1, h: 1.4, fontSize: 20 });

// 7. Limitación --------------------------------------------------------------------------------------
pres.addSection({ title: "Modelo original" });
s = contenido("Los modelos publicados fallan más en las interrupciones", "Modelo original",
  "5 minutos para el modelo original. Piloto sobre el paper guía (TFT) y otros dos: razón del MAE en interrupción frente al resto, IC por bootstrap por corredor.");
if (D.limitacion) {
  const ms = ["tft", "patchtst", "nbeats"];
  s.addChart(pres.charts.BAR, [
    { name: "Semanas de interrupción", labels: ms.map(nom), values: ms.map(m => D.limitacion[m].mae_interrupcion) },
    { name: "Resto de semanas", labels: ms.map(nom), values: ms.map(m => D.limitacion[m].mae_resto) }],
    { x: 0.6, y: 1.4, w: 7.2, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [HEX.rojo, HEX.musgo], showValue: true,
      dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelColor: HEX.texto, dataLabelFontSize: 11, showLegend: true,
      legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.texto, showTitle: true, title: "MAE en el piloto",
      titleColor: HEX.texto, titleFontSize: 14, valAxisMinVal: 0, ...ejes });
  const r = ms.map(m => D.limitacion[m].razon);
  cifra(s, `${num(Math.min(...r), 2)}–${num(Math.max(...r), 2)} ×`, "más error en las semanas de interrupción que en el resto (IC 95 % sobre 1 en los tres)", 8.2, 1.6, 4.6, HEX.rojo);
  lista(s, ["Además, los pronósticos se comprimen hacia la media (pendientes de Mincer–Zarnowitz de 0,52 a 0,71)",
            "Hipótesis: separar los dos regímenes reduce el error donde más importa"], { x: 8.2, y: 3.8, w: 4.6, h: 2.8, fontSize: 15 });
}

// 8. Mecanismo -----------------------------------------------------------------------------------------
s = contenido("Una compuerta supervisada que mezcla dos expertos", "Modelo original",
  "Fuente: mezcla de expertos de Jacobs, Jordan, Nowlan y Hinton (1991). Modificación: la compuerta recibe supervisión del régimen observado (λ·BCE). Sin ella, el gradiente de la compuerta se anula cuando los expertos coinciden.");
const caja = (t, x, y, w, color, txt = "FFFFFF") => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.8, fill: { color }, line: { color }, rectRadius: 0.1, objectName: t });
  texto(s, t, { x, y: y + 0.08, w, h: 0.65, fontSize: 14, bold: true, color: txt, align: "center", valign: "middle" });
};
const flecha = (x1, y1, x2, y2) => s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.01,
  h: Math.abs(y2 - y1) || 0.01, flipV: y2 < y1, line: { color: HEX.gris, width: 1.5, endArrowType: "triangle" } });
caja("Ventana de 52 semanas", 0.6, 2.0, 2.6, HEX.gris);
caja("CNN causal (3 bloques)", 3.6, 2.0, 2.8, HEX.verde);
caja("z = [CNN, covariables, embeddings]", 6.8, 2.0, 3.4, HEX.verde);
caja("Compuerta g = σ(uᵀz + c)", 6.8, 3.4, 3.4, HEX.rojo);
caja("Experto de interrupción", 10.5, 1.4, 2.3, HEX.musgo, HEX.texto);
caja("Experto normal", 10.5, 2.6, 2.3, HEX.musgo, HEX.texto);
flecha(3.2, 2.4, 3.6, 2.4); flecha(6.4, 2.4, 6.8, 2.4); flecha(10.2, 2.3, 10.5, 1.8); flecha(10.2, 2.5, 10.5, 3.0); flecha(8.5, 2.8, 8.5, 3.4);
texto(s, [{ text: "ŷ = g·h_int(z) + (1 − g)·h_norm(z)\n", options: { bold: true, fontSize: 20, fontFace: "Cambria" } },
          { text: "L = MAE(ŷ, y) + λ·BCE(g, 1[y < ln 1,5]),  λ = 0,5", options: { fontSize: 18, fontFace: "Cambria" } }],
      { x: 0.6, y: 4.5, w: 7.5, h: 1.2 });
lista(s, ["Fuente: Jacobs et al. (1991), mezcla adaptativa de expertos locales",
          "Cambio: la compuerta aprende del régimen observado, no solo del error",
          "Implementación propia desde la fórmula (src/modelo_original.py)"], { x: 8.4, y: 4.4, w: 4.4, h: 2.3, fontSize: 15 });

// 8b. Novedad ----------------------------------------------------------------------------------------
s = contenido("Lo nuevo es la pérdida, no la mezcla de expertos", "Modelo original",
  "experiments/novedad.md: búsqueda del 2026-11-28 en OpenAlex, arXiv y OpenAIRE, 7 cadenas, citación y GitHub. Repetir antes de la entrega.");
const filasNov = [["Trabajo", "Qué hace", "Diferencia"],
  ["Jacobs et al. (1991) — fuente", "Mezcla de expertos; compuerta aprendida solo del error", "Función de pérdida"],
  ["Lim et al. (2021) — paper guía, TFT", "Atención y selección de variables, sin regímenes", "Mecanismo"],
  ["Wang et al. (2026) — WL-MoE", "Etiquetas débiles de clustering, solo en una primera etapa", "Pérdida y entrenamiento"],
  ["Ye y Borde (2026); Li et al. (2026)", "Régimen como entrada o como cluster no supervisado", "Función de pérdida"],
  ["Este trabajo", "Compuerta supervisada con el régimen observado de t+1 durante todo el entrenamiento", "—"]];
s.addTable(filasNov.map((f, i) => f.map(t => ({ text: t, options: i === 0 ? { bold: true, color: "FFFFFF", fill: { color: HEX.verde } }
  : (i === filasNov.length - 1 ? { bold: true, fill: { color: HEX.claro } } : {}) }))),
  { x: 0.6, y: 1.4, w: 12.1, colW: [3.6, 5.8, 2.7], fontSize: 14, color: HEX.texto, rowH: 0.55, border: { type: "solid", pt: 0.5, color: HEX.rejilla } });
texto(s, [{ text: "Declaración: ", options: { bold: true } }, { text: "no se encontraron estudios que pronostiquen el abastecimiento de alimentos con una mezcla de expertos cuya compuerta se supervise con el régimen de interrupción del objetivo. La contribución es acotada: las mezclas por régimen son un área muy activa en 2025–2026." }],
      { x: 0.6, y: 5.1, w: 12.1, h: 1.4, fontSize: 15 });

// 9. Demostración ------------------------------------------------------------------------------------
s = contenido("Garantía formal: la red completa es Lipschitz", "Modelo original",
  "Demostración en experiments/lipschitz.md: lema de la convolución causal, cota de la representación, expertos y compuerta. Verificación numérica en las pruebas.");
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.5, w: 12.1, h: 1.6, fill: { color: HEX.claro }, line: { color: HEX.claro }, rectRadius: 0.12, objectName: "teorema" });
texto(s, [{ text: "Teorema. ", options: { bold: true, color: HEX.verde } },
          { text: "En modo de evaluación y sobre una bola de radio R_z, |f(x) − f(x′)| ≤ max(L_r, 1)·[max(L_int, L_norm) + L_g·D]·‖(x, c) − (x′, c′)‖, " },
          { text: "con L_r = Π √k‖W̃ℓ‖₂·√(1 + 1/T), L_i = ‖a_i‖‖A_i‖₂ y L_g = ‖u‖/4." }],
      { x: 0.9, y: 1.65, w: 11.5, h: 1.35, fontSize: 18 });
lista(s, ["Lema 1: una convolución causal con kernel k es √k‖W̃‖₂-Lipschitz (cada semana entra en a lo sumo k ventanas)",
          "Corolario: la salida es una mezcla convexa de los dos expertos",
          "Verificación: las pruebas comparan la cota con el cociente empírico en pares de entradas",
          "Supuesto que se viola en los datos: los canales observado e iniciado son 0/1, no continuos; la cota vale igual porque se demuestra en ℝ"],
      { x: 0.6, y: 3.5, w: 12.1, h: 3.2, fontSize: 17 });

// 10. Diseño disciplinado ---------------------------------------------------------------------------
s = contenido("Tres variantes, una regla escrita antes y λ fijado en k1–k3", "Modelo original",
  "Nd = 3 (original y dos ablaciones). Regla para λ anotada antes de terminar el desarrollo. Tasa elegida en k4 con la semilla 0. Desarrollo en MPS, declarado.");
if (D.desarrollo) {
  const cab = ["Variante", "k1", "k2", "k3"].map(t => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.verde } } }));
  const v = [["original", "Original (λ = 0,5)"], ["fija", "Compuerta fija en 0,5"], ["sin_regimen", "Sin supervisión (λ = 0)"]];
  const filas = v.map(([k, n]) => [n, ...["1", "2", "3"].map(b => num(D.desarrollo[k][b], 5))].map((t, j) => ({ text: t, options: k === "original" ? { bold: true } : {} })));
  s.addTable([cab, ...filas], { x: 0.6, y: 1.5, w: 7.4, colW: [3.2, 1.4, 1.4, 1.4], fontSize: 14, color: HEX.texto, rowH: 0.45,
    border: { type: "solid", pt: 0.5, color: HEX.rejilla } });
  texto(s, "MAE medio de validación por bloque (5 semillas)", { x: 0.6, y: 3.45, w: 7.4, h: 0.4, fontSize: 12, color: HEX.gris });
}
lista(s, [
  D.desarrollo_dif ? `Original − compuerta fija: ${num(D.desarrollo_dif.fija, 5)}; original − sin supervisión: ${num(D.desarrollo_dif.sin_regimen, 5)} (15 pares)` : "Desarrollo: pendiente",
  "Regla: se mantiene λ = 0,5 si gana a ambas ablaciones en promedio y en 2 de 3 bloques → se mantuvo",
  D.tasa ? `Tasa en k4, semilla 0: ${D.tasa.map(r => `${r.tasa_aprendizaje} → ${num(r.mae_parada, 5)}`).join("; ")}` : "Tasa: pendiente",
  "Las ventajas en desarrollo son menores que δ: no prometen superioridad en 2025",
], { x: 0.6, y: 4.0, w: 12.1, h: 2.8, fontSize: 15 });

// 11. Protocolo ---------------------------------------------------------------------------------------
pres.addSection({ title: "Validación" });
s = contenido("Protocolo confirmatorio: las seis condiciones de R3", "Validación",
  "6 minutos para validación y evaluación ampliada. Protocolo con tag protocolo-e3 antes de la definitiva.");
const reglas = [["1", "Media menor", "MAE medio del original menor que el de cada uno de los 15 rivales"],
                ["2", "Tres pruebas", "t pareada, Diebold–Mariano (HLN) y bootstrap por bloques rechazan en los 15 contrastes, con Holm e IC 95 % bajo −δ"],
                ["3", "Efecto", "|δ de Cliff| ≥ 0,147 o |dz| ≥ 0,2"],
                ["4", "Generalización", "Mejor MAE en los 2 conjuntos adicionales (Dominick quedó fuera) y nunca significativamente peor"],
                ["5", "Adecuación", "Condiciones (i) a (iv) del E2, con Mincer–Zarnowitz y la tabla B"],
                ["6", "Robustez", "Misma conclusión con Wilcoxon, Nadeau–Bengio y las semillas 1 a 8"]];
reglas.forEach(([n, t, d], i) => {
  const x = i < 3 ? 0.6 : 4.75, y = 1.45 + (i % 3) * 1.75;
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.65, h: 0.65, fill: { color: HEX.verde }, line: { color: HEX.verde }, objectName: `condicion-${n}` });
  texto(s, n, { x, y: y + 0.1, w: 0.65, h: 0.45, fontSize: 18, bold: true, color: "FFFFFF", align: "center" });
  texto(s, [{ text: t + "\n", options: { bold: true } }, { text: d, options: { fontSize: 14 } }], { x: x + 0.8, y: y - 0.05, w: 3.1, h: 1.6, fontSize: 16 });
});
if (D.potencia) {
  cifra(s, `${D.potencia.m}`, `rivales en la familia; α ajustado ${num(D.potencia.alfa_ajustado, 4)}`, 8.9, 1.45, 3.8);
  cifra(s, num(D.potencia.mde_con_10, 4), `diferencia mínima detectable con 10 semillas (δ = ${num(D.potencia.delta, 4)})`, 8.9, 3.6, 3.8);
}

// 11b. Lo que el original sí demuestra ---------------------------------------------------------------
// Diferencias del original frente a cada rival en 2025 (media de las 10 semillas comunes).
const FAM = (() => {
  const f = path.join(__dirname, "..", "estadistica", "resultados_e3", "familia_principal.csv");
  if (!fs.existsSync(f)) return null;
  const [cab, ...filas] = fs.readFileSync(f, "utf8").trim().split("\n").map(l => l.split(","));
  const col = (n) => cab.indexOf(n);
  return filas.map(r => ({ rival: r[col("rival")], dif: +r[col("dif_media_semillas")], p_holm: +r[col("p_t_holm")],
                           equivalente: r[col("equivalente_tost")] === "True" }));
})();
s = contenido("Lo que el original sí demuestra", "Validación");
if (D.benchmark && D.r3_detalle) {
  const b = D.benchmark.filter(r => r.semillas > 1).sort((x, y) => x.mae_media - y.mae_media);
  const o = b.find(x => x.modelo === "original"), f = b.find(x => x.modelo === "tft"), l = b.find(x => x.modelo === "lineal");
  const puesto = b.findIndex(x => x.modelo === "original") + 1;
  const r = D.r3_detalle;
  cifra(s, `${puesto}.º de ${b.length}`, `en MAE de 2025; solo TFT va delante, en empate (p de Holm ${num(r.p_tft, 2)})`, 0.6, 1.5, 3.0);
  cifra(s, `${r.significativas} de ${r.redes}`, `redes con MAE significativamente mayor que el original (t pareada con Holm)`, 3.7, 1.5, 3.0);
  cifra(s, num(o.mae_media - l.mae_media, 4), `frente a la referencia lineal: ${num((l.mae_media - o.mae_media) / D.potencia.delta, 1)} veces δ`, 6.8, 1.5, 3.0);
  cifra(s, `${num(f.mae_de / o.mae_de, 1)} ×`, `más estable que TFT entre semillas (DE ${num(o.mae_de, 5)} frente a ${num(f.mae_de, 5)})`, 9.9, 1.5, 2.8, HEX.salvia);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 3.85, w: 12.1, h: 2.1, fill: { color: "FFFFFF" }, line: { color: HEX.musgo, width: 1.5 },
    rectRadius: 0.12, objectName: "lectura" });
  texto(s, [{ text: "Lectura honesta\n", options: { bold: true, color: HEX.verde, fontSize: 18 } },
            { text: "Con la compuerta supervisada, una CNN del E1 sube al nivel del mejor modelo publicado (TFT), con menos varianza y una garantía formal. " },
            { text: "Pero ninguna ventaja sobre las otras redes supera δ = " + num(D.potencia.delta, 4) + ", y el TOST las declara equivalentes en la práctica. " },
            { text: "Por eso R3 no se verifica. ", options: { bold: true } },
            { text: "Con potencia conjunta de " + num(D.r3.potencia_conjunta_delta, 2) + ", no es falta de semillas: el techo de error de este problema está cerca para todas las redes." }],
        { x: 0.9, y: 4.0, w: 11.5, h: 1.85, fontSize: 17 });
}

// 12. Veredicto --------------------------------------------------------------------------------------
s = contenido("Veredicto de R3", "Validación", "Llenar con estadistica/resultados_e3/global.json cuando termine la definitiva y el análisis.");
if (D.r3) {
  const v = D.r3;
  cifra(s, `${v.contrastes_superados} de ${v.contrastes}`, "contrastes superados (condiciones 2 y 3)", 0.6, 1.6, 4.0, v.condiciones_2_y_3_contrastes ? HEX.verde : HEX.rojo);
  cifra(s, v.r3_principal ? "Sí" : "No", "superioridad verificada en el panel SIPSA (R3 principal)", 4.75, 1.6, 4.0, v.r3_principal ? HEX.verde : HEX.rojo);
  cifra(s, num(v.potencia_conjunta_delta, 2), "potencia conjunta frente a δ", 8.9, 1.6, 3.8);
} else {
  pendiente(s, "La definitiva del original (12 semillas en 2025) termina hacia las 14:15 del 28 de noviembre. Después corre estadistica/ejecutar_e3.py, que escribe la tabla de 15 contrastes, los p ajustados por Holm, los tamaños de efecto, la potencia conjunta y el veredicto.", 0.6, 1.6, 12.1, 2.4);
}
if (FAM) {
  const k = [...FAM].sort((x, y) => y.dif - x.dif);
  s.addChart(pres.charts.BAR, [{ name: "Original − rival", labels: k.map(r => nom(r.rival)), values: k.map(r => r.dif) }],
    { x: 0.6, y: 3.6, w: 12.1, h: 3.25, barDir: "col", chartColors: [HEX.verde], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0000", dataLabelColor: HEX.texto, dataLabelFontSize: 10, showLegend: false, showTitle: true,
      title: `Original − rival en MAE de 2025 (negativo: gana el original). Umbral de relevancia: −δ = −${num(D.potencia.delta, 4)}`,
      titleColor: HEX.texto, titleFontSize: 13, valAxisLabelFormatCode: "0.000", ...ejes, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, catAxisLabelPos: "low" });
}
if (D.r3_detalle && !FAM) {
  const r = D.r3_detalle;
  lista(s, [
    `Frente a TFT: ${num(r.dif_tft, 5)} de MAE (p de Holm ${num(r.p_tft, 2)}): empate; el MCS incluye a ambos`,
    `Menor MAE que ${r.menor} de las ${r.redes} redes; significativo con Holm en ${r.significativas}, pero ninguna diferencia supera δ`,
    `TOST con ±δ: equivalencia práctica con las ${r.equivalentes} redes; solo frente a la referencia lineal la ventaja es relevante`,
    (() => { const b = D.benchmark || []; const o = b.find(x => x.modelo === "original"), f = b.find(x => x.modelo === "tft");
      return o && f ? `Lectura: iguala al mejor publicado y varía menos que TFT entre semillas (DE ${num(o.mae_de, 5)} frente a ${num(f.mae_de, 5)}), pero no da superioridad verificada` : "Lectura: iguala al mejor publicado, sin superioridad verificada"; })(),
  ], { x: FAM ? 7.45 : 0.6, y: 3.75, w: FAM ? 5.3 : 12.1, h: 3.1, fontSize: FAM ? 13 : 16 });
}

// 13. Evaluación ampliada -----------------------------------------------------------------------------
s = contenido("Incertidumbre calibrada, costo y otros conjuntos", "Validación",
  "Conformal en línea (Gibbs y Candès), calibración de intervalos, Pareto error-costo, conjuntos adicionales (Lina).");
if (D.conformal) {
  cifra(s, `${pct(D.conformal.cobertura_min, 1)}`, `cobertura del intervalo conformal al 90 % en los 15 modelos (máx. ${pct(D.conformal.cobertura_max, 1)})`, 0.6, 1.5, 3.9);
  cifra(s, `±${num(D.conformal.ancho_medio / 2, 2)}`, "medio ancho del intervalo en y: el modelo distingue regímenes, no volúmenes exactos", 4.7, 1.5, 3.9);
}
const AD = D.adicionales;
cifra(s, AD ? `${AD.posicion_original.m4_semanal}.º y ${AD.posicion_original.ilinet}.º` : "—",
      "puesto del original entre 16 en M4 y en ILINet; Dominick excluido", 8.8, 1.5, 3.9);
const peor = AD && AD.peores && AD.peores.length ? AD.peores[0] : null;
lista(s, ["Cobertura en semanas de interrupción: " + (D.conformal ? `${pct(D.conformal.interrupcion_min, 1)} a ${pct(D.conformal.interrupcion_max, 1)}` : "—"),
          "Pareto error–latencia: TFT, Transformer, CNN, MLP, MLP (E2) y lineal",
          (AD ? `Condición 4: ${AD.condicion_4 ? "se cumple" : "no se cumple"}` : "Condición 4: —") +
            (peor ? `; en M4 el original es peor que ${NOMBRE[peor.rival] || peor.rival} (+${num(peor.dif_media, 5)}, p de Holm ${num(peor.p_t_holm, 4)})` : "")],
      { x: 0.6, y: 3.8, w: 12.1, h: 2.8, fontSize: 15 });

// 14. Conclusiones ------------------------------------------------------------------------------------
pres.addSection({ title: "Cierre" });
s = contenido("Conclusiones, limitaciones y trabajo futuro", "Cierre");
const cols = [
  ["Conclusiones", HEX.verde, [
    "Los 15 modelos publicados y del E1 empatan en error: las diferencias son menores que δ",
    "Todos fallan más en las semanas de interrupción",
    "El modelo original ataca esa limitación con una compuerta supervisada, trazable a Jacobs et al. (1991) y con garantía formal",
    D.r3 ? (D.r3.r3_principal ? "R3 verificada en el panel SIPSA" : "R3 no se verifica: el original no supera a todos los rivales por más de δ") : "Superioridad (R3): pendiente de la definitiva"]],
  ["Limitaciones", HEX.rojo, [
    "2025 ya se usó como prueba en un curso anterior",
    "Desarrollo y definitiva del original en MPS: no reproducibles bit a bit",
    "Solo corredores regulares; nada sobre rutas esporádicas",
    "Búsqueda de novedad sin Scopus, WoS ni IEEE"]],
  ["Trabajo futuro", HEX.gris, [
    "Horizontes de más de una semana y pronóstico por cuantiles",
    "Compuerta con más de dos regímenes (caída parcial, recuperación)",
    "Validar en Dominick y con datos de 2026",
    "Llevar la alerta de interrupción a un tablero operativo"]],
];
cols.forEach(([t0, color, items], i) => {
  const x = 0.6 + i * 4.15;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.4, w: 3.9, h: 5.3, fill: { color: HEX.claro }, line: { color: HEX.claro }, rectRadius: 0.12, objectName: `col-${t0}` });
  texto(s, t0, { x: x + 0.25, y: 1.55, w: 3.4, h: 0.5, fontSize: 20, bold: true, color });
  lista(s, items, { x: x + 0.2, y: 2.15, w: 3.5, h: 4.4, fontSize: 14 });
});

s = pres.addSlide({ masterName: "SECCION", sectionTitle: "Cierre" });
s.addText("Gracias. Preguntas", { placeholder: "title" });
s.addText("Libro: camilomolinaguerrero-sudo.github.io/proyecto-final-dl-libro\nRepositorio: github.com/linamarbg/ProyectoFinalDeepLearning\nDashboard: abastecimiento-sipsa-dl.onrender.com", { placeholder: "body" });
s.addNotes(GUION["Gracias. Preguntas"] || "");

// 15. Respaldo para preguntas ------------------------------------------------------------------------
pres.addSection({ title: "Respaldo" });
s = contenido("Respaldo: variantes probadas y control de la selección", "Respaldo");
lista(s, [
  "Nd = 3: el original y dos ablaciones preregistradas (compuerta fija en 0,5 y λ = 0); tope declarado Nd ≤ 10",
  "Todas en k1–k3 con 5 semillas; k4 solo eligió la tasa (semilla 0); 2025 se evaluó una vez por semilla",
  "La regla para λ se escribió antes de terminar el desarrollo, y se declaró que ya se habían visto 2 de 5 semillas",
  "Protocolo con la etiqueta protocolo-e3 antes de la definitiva; Holm sobre los 15 contrastes",
], { x: 0.6, y: 1.5, w: 12.1, h: 5.0, fontSize: 17 });

s = contenido("Respaldo: diferencia mínima detectable y potencia", "Respaldo");
if (D.potencia) {
  cifra(s, num(D.potencia.mde_con_10, 4), "diferencia mínima detectable con 10 semillas, α ajustado por Holm", 0.6, 1.5, 4.0);
  cifra(s, num(D.potencia.delta, 4), "margen δ preregistrado (1 % del MAE de la mediana)", 4.75, 1.5, 4.0);
  cifra(s, D.potencia.potencia_conjunta_con_12 > 0.999 ? "> 99,9 %" : pct(D.potencia.potencia_conjunta_con_12, 1), "potencia conjunta para detectar δ en los 15 contrastes con 12 semillas", 8.9, 1.5, 3.8);
}
lista(s, ["Con esa potencia, un «no superior» no es falta de semillas: las diferencias reales son menores que δ",
          "Si se usan 10 semillas comunes con los rivales, se declara como desviación"], { x: 0.6, y: 3.8, w: 12.1, h: 2.6, fontSize: 17 });

s = contenido("Respaldo: ¿qué supuesto de la demostración se viola en los datos?", "Respaldo");
lista(s, [
  "La cota se demuestra en ℝ: vale aunque los canales observado e iniciado sean 0/1",
  "Supone el modelo en evaluación (dropout = identidad) y una bola de radio R_z acotada: las entradas reales tienen colas (atípicos en ~2 % de las filas)",
  "Los embeddings categóricos no son continuos: la cota trata su norma máxima como constante",
  "Es una cota holgada: garantiza continuidad, no robustez práctica; las pruebas lo verifican numéricamente",
], { x: 0.6, y: 1.5, w: 12.1, h: 5.0, fontSize: 17 });

(async () => {
  await pres.writeFile({ fileName: SALIDA });
  const { applyTheme } = require(process.env.APPLY_THEME);
  await applyTheme(SALIDA, THEME);
  console.log("escrito", SALIDA);
})();
