import json, time, urllib.parse, urllib.request
UA = {"User-Agent": "busqueda-academica/1.0"}
CADENAS = {
 "C1": '"mixture of experts" "food supply"', "C1b": '"mixture of experts" "wholesale market"',
 "C2": '"mixture of experts" "time series" regime',
 "C3": 'gating "supply disruption" forecasting',
 "C4": '"regime switching" neural food supply',
 "C5": '"mezcla de expertos"',
 "C6": '"mixture of experts" "supervised gating"',
 "C7": 'SIPSA forecasting',
}
def titulo(x):
    t = x["metadata"]["oaf:entity"]["oaf:result"]["title"]
    t = t if isinstance(t, list) else [t]
    return next((v["$"] for v in t if v.get("@classid") == "main title"), t[0]["$"])
def anio(x):
    d = x["metadata"]["oaf:entity"]["oaf:result"].get("dateofacceptance", {})
    return (d.get("$") or "")[:4] if isinstance(d, dict) else ""
out = {}
for k, q in CADENAS.items():
    url = "https://api.openaire.eu/search/researchProducts?format=json&size=50&keywords=" + urllib.parse.quote(q)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        d = json.load(r)
    res = d["response"].get("results") or {}
    lst = res.get("result", []) if isinstance(res, dict) else []
    lst = lst if isinstance(lst, list) else [lst]
    out[k] = {"q": q, "total": int(d["response"]["header"]["total"]["$"]), "top": [{"titulo": titulo(x), "anio": anio(x)} for x in lst]}
    print(k, out[k]["total"], flush=True); time.sleep(2)
json.dump(out, open("openaire_" + __import__("datetime").date.today().isoformat() + ".json", "w"), ensure_ascii=False, indent=1)
