import pandas as pd, re, os, json, sys
R=sys.argv[1]
e=pd.read_csv(R+'extraccion_texto_completo.csv'); f=e[e.fuente_extraccion=='texto completo']
PAT={
 'optimizador':{'Adam':r'\badam\b','SGD':r'\bsgd\b|stochastic gradient descent','RMSprop':r'rmsprop','Levenberg-Marquardt':r'levenberg|\blm algorithm'},
 'perdida':{'MSE':r'(loss|objective)[^.]{0,60}\b(mse|mean squared error)','MAE':r'(loss|objective)[^.]{0,60}\b(mae|mean absolute error)','Huber':r'\bhuber\b'},
 'regularizacion':{'dropout':r'dropout','early stopping':r'early.?stopping','L2/weight decay':r'weight decay|\bl2\b'},
 'activacion':{'ReLU':r'\brelu\b','tanh':r'\btanh\b','sigmoid':r'sigmoid'},
 'busqueda':{'grid search':r'grid search','random search':r'random search','bayesiana/Optuna':r'bayesian optimi|optuna|hyperopt|tpe\b','metaheurística':r'particle swarm|\bpso\b|genetic algorithm|grey wolf|whale optim|sparrow'},
}
def nums(x,pat):
    return [int(m) for m in re.findall(pat,x) if 0<int(m)<5000]
out={}
for fam,key in [('LSTM','LSTM'),('MLP/ANN','MLP/ANN'),('CNN','CNN')]:
    ids=f[f.familias.fillna('').str.contains(re.escape(key))].id_registro.tolist()
    res={'n_estudios':len(ids),'ids':ids}
    T={i:open(f'txt/{i}.txt',errors='ignore').read().lower() for i in ids if os.path.exists(f'txt/{i}.txt')}
    for g,D in PAT.items(): res[g]={k:sum(bool(re.search(v,t)) for t in T.values()) for k,v in D.items()}
    def collect(p):
        v=[]
        for t in T.values(): v+=nums(t,p)
        return v
    ep=collect(r'(\d{1,4})\s*epochs'); bs=collect(r'batch size[^0-9]{0,25}(\d{1,4})'); un=collect(r'(\d{1,4})\s*(?:hidden )?(?:units|neurons|nodes)')
    lay=collect(r'(\d)\s*(?:hidden |lstm |stacked )?layers'); lb=collect(r'(?:look.?back(?: window| period)?|window size|input window|sequence length|time ?steps?)\s*(?:of|=|:)?\s*(\d{1,3})\b')
    lr=[float(m) for t in T.values() for m in re.findall(r'learning rate[^0-9]{0,25}(0\.\d+|1e-\d)',t) if 'e' not in m]
    import statistics as st
    def resumen(v): 
        return {'n':len(v),'mediana':st.median(v) if v else None,'moda':st.mode(v) if v else None,'min':min(v) if v else None,'max':max(v) if v else None}
    res.update({'epocas':resumen(ep),'tamano_lote':resumen(bs),'unidades':resumen(un),'capas':resumen(lay),'ventana':resumen(lb),'tasa_aprendizaje':resumen(lr)})
    out[fam]=res
json.dump(out,open('configs.json','w'),ensure_ascii=False,indent=1,default=str)
for k,v in out.items(): print(k,{kk:vv for kk,vv in v.items() if kk!='ids'})
