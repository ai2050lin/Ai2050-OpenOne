"""Descriptive same-label subset and same-label jointly top-one. No further selection."""
from p4732_panel import *
for tag in MODELS:
    d=R/'amp'/tag
    L=np.load(d/'scores.npz')['logits'].astype(float)
    a=read(d/'arms.json');v=L-L[:1];e=((v-v.mean(2,keepdims=True))**2).sum(2)
    u=L[0].argmax(-1);r=[r for r in read(R/f'{tag}.json')['rows']if r['split']=='new']
    gold=np.array([v['gold']for v in r]);j=np.load(d/'norm.npz')['donor']
    result={}
    for key,m in [('sameLabel',gold==gold[j]),('bothCorrect',(gold==gold[j])&(u==gold)&(u[j]==gold[j]))]:
        result[key]=dict(n=int(m.sum()),objects=len({v['obj']for i,v in enumerate(r)if m[i]}),rows=np.where(m)[0].tolist(),gain={k:float(100*(1-e[a.index(k),m].sum()/e[1,m].sum()))for k in ['wrong_True','wrong_wrong']})
    write(d/'subset.json',result)
