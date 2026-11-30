import json, time, urllib.parse, urllib.request
import xml.etree.ElementTree as E
UA = {"User-Agent": "busqueda-academica/1.0"}
def get(url, intentos=4):
    for i in range(intentos):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 429 and i < intentos - 1:
                time.sleep(15 * (i + 1)); continue
            raise
# (OpenAlex booleana sobre título y resumen, arXiv, DBLP (solo títulos), Semantic Scholar)
CADENAS = {
 "C1": ('"mixture of experts" AND ("food supply" OR "wholesale market" OR "agricultural supply" OR "food market")',
        'abs:"mixture of experts" AND (abs:"food supply" OR abs:"wholesale market" OR abs:"agricultural")',
        "mixture experts food supply", "mixture of experts food supply forecasting"),
 "C2": ('"mixture of experts" AND "time series" AND (regime OR disruption OR interruption OR anomaly)',
        'abs:"mixture of experts" AND abs:"time series" AND (abs:regime OR abs:disruption)',
        "mixture experts regime time series", "mixture of experts time series regime forecasting"),
 "C3": ('("gating network" OR "gated mixture" OR "mixture of experts") AND ("supply disruption" OR "supply chain disruption" OR "supply interruption") AND forecasting',
        'abs:"supply chain disruption" AND abs:forecasting AND (abs:gating OR abs:"mixture of experts")',
        "gating supply disruption forecasting", "gating network supply disruption forecasting"),
 "C4": ('("regime switching" OR "regime-switching") AND (neural OR "deep learning") AND ("food" OR "agricultural") AND (supply OR arrivals OR market)',
        'abs:"regime switching" AND abs:neural AND abs:food',
        "regime switching neural food", "regime switching neural network food supply"),
 "C5": ('"mezcla de expertos" OR ("redes neuronales" AND abastecimiento AND "series de tiempo")',
        'abs:"mezcla de expertos"', "mezcla expertos", "mezcla de expertos series de tiempo abastecimiento"),
 "C6": ('"mixture of experts" AND ("supervised gating" OR "gate supervision" OR "supervised gate" OR "gating supervision")',
        'abs:"mixture of experts" AND (abs:"supervised gating" OR abs:"gate supervision")',
        "supervised gating mixture experts", "mixture of experts supervised gating"),
 "C7": ('SIPSA AND ("deep learning" OR "neural network" OR forecasting)', 'abs:SIPSA', "SIPSA", "SIPSA food supply Colombia forecasting"),
}
salida = {}
for k, (oa, ax, dblp, ss) in CADENAS.items():
    r = {"openalex_q": oa, "arxiv_q": ax, "dblp_q": dblp, "s2_q": ss}
    d = json.loads(get("https://api.openalex.org/works?per-page=50&filter=title_and_abstract.search:" + urllib.parse.quote(oa)))
    r["openalex"] = {"total": d["meta"]["count"], "top": [{"titulo": w["title"], "anio": w["publication_year"], "doi": w.get("doi"), "id": w["id"],
                     "citas": w["cited_by_count"]} for w in d["results"]]}
    x = E.fromstring(get("http://export.arxiv.org/api/query?max_results=50&search_query=" + urllib.parse.quote(ax)))
    ns = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
    r["arxiv"] = {"total": int(x.find("o:totalResults", ns).text), "top": [{"titulo": " ".join(e.find("a:title", ns).text.split()),
                  "id": e.find("a:id", ns).text, "anio": e.find("a:published", ns).text[:4]} for e in x.findall("a:entry", ns)]}
    time.sleep(3)
    try:
        d = json.loads(get("https://api.semanticscholar.org/graph/v1/paper/search?limit=50&fields=title,year,externalIds,citationCount&query=" + urllib.parse.quote(ss)))
        r["semantic_scholar"] = {"total": d.get("total"), "top": [{"titulo": p["title"], "anio": p.get("year"), "ids": p.get("externalIds"),
                                 "citas": p.get("citationCount")} for p in d.get("data", [])]}
    except Exception as e:
        r["semantic_scholar"] = {"error": repr(e)}
    time.sleep(5)
    salida[k] = r
    print(k, {b: r[b].get("total", r[b].get("error")) for b in ("openalex", "arxiv", "semantic_scholar")}, flush=True)
json.dump(salida, open("busquedas_" + __import__("datetime").date.today().isoformat() + ".json", "w"), ensure_ascii=False, indent=1)
