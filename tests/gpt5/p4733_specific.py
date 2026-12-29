"""Post-hoc falsifiers. Exclude the target/white before centering and compare signed restoration."""
from p4733_score import *
def specific(tag):
    d=R/tag;rows=read(R/f'{tag}.json')['rows'];a=read(d/'arms.json')
    gold=np.array([v['gold']for v in rows]);i=np.arange(len(rows))
    ok=np.array([not r['overlap'] for r in rows])
    logits=np.load(d/'scores.npz')['logits'].astype(float)
    t=logits[0];hit=(t.argmax(1)==gold)&(np.sort(t)[:,-1]>np.sort(t)[:,-2])
    def four(x):return x.reshape(-1,4).all(1).repeat(4)
    flower=i<800;food=(i>=800)&(i<1056)
    masks={'plant':flower,'eligible':flower&four(hit),'eligible_disjoint':flower&four(hit&ok),'plant_other':flower&(gold!=9),'food':food,'food_A':food&np.array([r['kind']=='A'for r in rows]),'food_equal':food&(gold==gold[i^1]),'food_diff':food&(gold!=gold[i^1])}
    effects=logits-logits[:1]
    def loss(skip):
        return sq(center(effects[:,np.arange(11)[None,:]!=skip[:,None]].reshape(len(a),len(t),10)))
    raw=sq(center(effects));now=loss(np.full(len(t),9));nongold=loss(gold)
    out={}
    for k,b in masks.items():
        if not b.any():continue
        c={};out[k]=c;c['n']=int(b.sum())
        for j,key in enumerate(['cut1','cut2','cut4','cut7']):
            v=effects[a.index(key),b]
            d=v[:,9]-np.delete(v,9,1).mean(1)
            c[key]=dict(white_change=float(d.mean()),white_drop=int((d<0).sum()),white_energy=1-float(now[a.index(key),b].sum()/raw[a.index(key),b].sum()),mean_change=center(v).mean(0).tolist())
        for title,e in [('all',raw),('without_gold',nongold),('without_white',now)]:
            c[title]={s:float(e[a.index(s),b].mean()) for s in ('C','C_altD','C_negD','othername','wrong','NR','NRtri','NRgroup','pred_mean','pred_h14')}
    write(R/f'{tag}_specific.json',out)
    print(tag,[(k,round(out[k]['all']['C'],4),round(out[k]['all']['C_altD'],4))for k in ['food_A','food_equal','food_diff']])
    print('plant_other',out['plant_other']['n'],[(k,round(out['plant_other'][k]['white_change'],3),out['plant_other'][k]['white_drop'],round(out['plant_other'][k]['white_energy'],3)) for k in ['cut1','cut2','cut4','cut7']])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:specific(tag)
