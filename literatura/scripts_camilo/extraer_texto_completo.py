import pandas as pd, os, re, json, sys
R=sys.argv[1]
t=pd.read_csv(R+'tamizaje_camilo.csv'); keep=t[t.decision!='excluir'].copy()
TX='txt'
FAM={'MLP/ANN':r"\bmlps?\b|multi-?layer perceptron|feed-?forward neural|\banns?\b|artificial neural network|\bbpnn\b|\bbp neural|back-?propagation neural|\bdnns?\b",
 'RBF':r"\brbf(nn)?\b|radial basis",'ELM':r"\belm\b|extreme learning machine",'TDNN/NAR':r"\btdnn\b|time.delay neural|\bnarx?\b|\bnnar\b|nonlinear auto-?regressive",
 'RNN simple/Elman':r"\b(simple|vanilla) rnn|\brnn\b|elman|jordan network",'LSTM':r"\b(bi-?)?lstms?\b|long short.term memory",'GRU':r"\b(bi-?)?grus?\b|gated recurrent",
 'CNN':r"\bcnns?\b|convolutional neural",'TCN':r"\btcns?\b|temporal convolutional",'Transformer':r"\btransformers?\b|\binformer\b|patchtst|temporal fusion|\btft\b|autoformer|itransformer|fedformer",
 'N-BEATS/N-HiTS':r"n-?beats|n-?hits",'GNN':r"\bgnns?\b|graph neural|graph convolution|\bgcns?\b",'DeepAR':r"deepar"}
BASE={'ARIMA/SARIMA':r"\b(s)?arima(x)?\b",'GARCH':r"\bgarch\b",'Suavizamiento/ETS':r"exponential smoothing|holt.winters|\bets\b",'Prophet':r"\bprophet\b",
 'SVR/SVM':r"\bsvr\b|\bsvm\b|support vector",'Random Forest':r"random forests?\b|\brf\b",'XGBoost/LightGBM':r"xgboost|lightgbm|catboost|gradient boosting",
 'Regresión lineal':r"linear regression|\bols\b",'Ingenua/persistencia':r"\bna[iï]ve\b|persistence|random walk|seasonal na"}
MET={'MAE':r"\bmae\b|mean absolute error",'RMSE':r"\brmse\b|root mean squared? error",'MAPE':r"\bmape\b",'MASE':r"\bmase\b",'sMAPE':r"\bsmape\b",'R2':r"\br2\b|r-squared|r²|coefficient of determination",'DM':r"diebold"}
def cut(x):
    m=re.search(r'(?im)^\s*(references|bibliography|referencias)\s*$',x) or re.search(r'(?i)\breferences\b(?=.{0,200}\[1\])',x)
    return x[:m.start()] if m and m.start()>len(x)*0.4 else x
rows=[]
for _,r in keep.iterrows():
    i=r.id_registro; p=f'{TX}/{i}.txt'
    full=os.path.exists(p) and os.path.getsize(p)>15000
    x=cut(open(p,errors='ignore').read()).lower() if full else ''
    if full:
        ms=[m.start() for m in re.finditer(r'(?m)^\s*(\d+(\.\d+)*\.?\s*)?(experimental results|results and discussion|results|empirical results|experiments?|empirical (analysis|study)|case study|experimental (setup|design))\b',x)]
        ms=[q for q in ms if q>len(x)*0.25]
        x=x[ms[0]:] if ms else x[int(len(x)*0.4):]
    def cnt(D): return {k:len(re.findall(v,x)) for k,v in D.items()}
    if full:
        f=cnt(FAM); b=cnt(BASE); m=cnt(MET)
        fams=[k for k,v in f.items() if v>=2]; bases=[k for k,v in b.items() if v>=2]; mets=[k for k,v in m.items() if v>=1]
        freq=max(['diaria','semanal','mensual','anual'],key=lambda w:len(re.findall({'diaria':r'\bdaily\b','semanal':r'\bweekly\b','mensual':r'\bmonthly\b','anual':r'\bannual|yearly\b'}[w],x)))
        hz='varios pasos' if re.search(r'multi-?step|multi-?horizon|\d+-step|steps? ahead',x) else ('un paso' if re.search(r'one-?step|1-step|next (day|week|month)',x) else '')
        rows.append(dict(id_registro=i,nivel=r.nivel_texto_completo,fuente_extraccion='texto completo',familias=';'.join(fams),referencias_no_neuronales=';'.join(bases),metricas=';'.join(mets),frecuencia=freq,horizonte=hz,
                         usa_ingenua='sí' if 'Ingenua/persistencia' in bases else 'no'))
    else:
        rows.append(dict(id_registro=i,nivel=r.nivel_texto_completo,fuente_extraccion='resumen',familias=r.familias_resumen if isinstance(r.familias_resumen,str) else '',referencias_no_neuronales='',metricas='',frecuencia='',horizonte='',usa_ingenua=''))
pd.DataFrame(rows).to_csv('extraccion.csv',index=False)
print(pd.DataFrame(rows).fuente_extraccion.value_counts().to_dict())
