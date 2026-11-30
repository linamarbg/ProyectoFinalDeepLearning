import json, time, urllib.parse, urllib.request
UA = {"User-Agent": "busqueda-academica/1.0"}
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r: return json.load(r)
def por_doi(doi): return get("https://api.openalex.org/works/https://doi.org/" + doi)
out = {}
semillas = {"jacobs1991": "10.1162/neco.1991.3.1.79", "lim2021_tft": "10.1016/j.ijforecast.2021.03.012", "wang2026_wlmoe": "10.3390/s26051571"}
for k, doi in semillas.items():
    w = por_doi(doi); wid = w["id"].split("/")[-1]
    r = {"titulo": w["title"], "citado_por": w["cited_by_count"], "referencias": len(w.get("referenced_works", []))}
    for etiqueta, filtro in [("cita_y_supply", f'cites:{wid},title_and_abstract.search:"food supply" OR "supply disruption" OR "wholesale market" OR "agricultural supply"'),
                             ("cita_y_regimen", f'cites:{wid},title_and_abstract.search:"mixture of experts" AND (regime OR interruption OR disruption) AND forecasting')]:
        d = get("https://api.openalex.org/works?per-page=50&filter=" + urllib.parse.quote(filtro, safe=":,"))
        r[etiqueta] = {"total": d["meta"]["count"], "top": [(x["publication_year"], x["title"]) for x in d["results"]]}
        time.sleep(1)
    if k == "wang2026_wlmoe":
        refs = w.get("referenced_works", [])[:80]
        tit = []
        for i in range(0, len(refs), 40):
            ids = "|".join(x.split("/")[-1] for x in refs[i:i+40])
            d = get("https://api.openalex.org/works?per-page=50&filter=openalex_id:" + ids)
            tit += [(x["publication_year"], x["title"]) for x in d["results"]]
        r["referencias_titulos"] = tit
    out[k] = r
    print(k, r["citado_por"], {e: r[e]["total"] for e in ("cita_y_supply", "cita_y_regimen")}, flush=True)
json.dump(out, open("bola_de_nieve_" + __import__("datetime").date.today().isoformat() + ".json", "w"), ensure_ascii=False, indent=1)
for k in out:
    for e in ("cita_y_supply", "cita_y_regimen"):
        for y, t in out[k][e]["top"][:15]: print(f"  {k} {e}: {y} {t[:110]}")
for y, t in out["wang2026_wlmoe"].get("referencias_titulos", []): print("  ref WL-MoE:", y, t[:110])
