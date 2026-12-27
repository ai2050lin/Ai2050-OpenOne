"""Paired resampling. Each object has two roles in each of two prompts."""
from p4687_predict import *
import csv
def boot(v,mask,ratio=None):
    ids=np.arange(len(mask))[mask]//4
    x=np.array(v,dtype=float)[mask]
    unique,group=np.unique(ids,return_inverse=True)
    if not len(unique):return None
    counts=np.bincount(group)
    w=np.bincount(group,weights=x)/counts
    b=np.ones_like(w) if ratio is None else np.bincount(group,weights=ratio[mask])/counts
    samp=np.random.default_rng(4687).integers(len(w),size=(2000,len(w)))
    ci=np.quantile(w[samp].sum(1)/np.maximum(b[samp].sum(1),1e-20),[.025,.975])
    return [round(float(u),5)for u in (w.sum()/b.sum(),*ci)]+[len(w)]
def energy(v):return (v**2).mean(-1)
def rms(v):return np.sqrt(energy(v))
def cond(mask,a):return int(a[mask].sum())
def eval_model(tag):
    d=B/tag[0]
    rows=read(B/f'{tag}_test.json')
    z=dict(np.load(d/'arms.npz'))
    i=z['rec']
    h=np.arange(len(i))
    tgt=np.array([rows[j]['goal'] for j in i])
    src=np.array([rows[j]['source'] for j in i])
    same=src==tgt
    valid=i!=z['donor']
    allrows=i>=0
    g=lambda k:centered(z[k+'1']-z[k+'0'])
    ref=g('000')
    k,v,b,q=[g(key)-ref for key in ['100','010','110','001']]
    total=g('111')-ref
    def choose(key):return np.array([rows[j][key] for j in i])
    def matched(key):return np.array([rows[j]['matched'][key] for j in i])
    effect=dict(K=k,V=v,KV=b,H=q,KVminusAdd=b-k-v,KVHminusAdd=total-b-q,total=total,op=ref)
    obs={key:rms(x)for key,x in effect.items()}
    obs.update(KV_H=rms(b)-rms(q),V_K=rms(v)-rms(k))
    res={}
    for label,mask in dict(all=valid,old=valid&(i<576),new=valid&(i>=576),novel=valid&(i%4>=2),different=valid&~same).items():
        res[label]={key:boot(x,mask)for key,x in obs.items()}
    m=choose('kind')=='A'
    # the unused outputs are re-centred so the excluded colors cannot leak through the mean
    keep=(np.arange(11)[None]!=src[:,None])&(np.arange(11)[None]!=tgt[:,None])
    def dist(a):
        x=(a-(a*keep).sum(1,keepdims=True)/keep.sum(1,keepdims=True))*keep
        return np.sqrt((x*x).sum(1)/keep.sum(1))
    for mode,letter in [('H','0'),('KV','1')]:
        delta={name:g(name+letter)-ref for name in ['control','color','alias','repeat']}
        for name in delta:obs[mode+'_'+name]=dist(delta[name])
        for key in ['control','color']:
            a,b1=delta[key],delta['alias']
            win=dist(a)-dist(b1)
            for sub,flag in [('alias',m),('short',choose('kind')=='S')]:
                mask=flag&matched(key)
                res[f'{mode}_{key}_{sub}']={'full':boot(rms(a)-rms(b1),mask),'exclude':boot(win,mask),
                    'repeat':boot(dist(delta['repeat']),mask),'alias':boot(dist(b1),mask),'wrong':boot(dist(a),mask)}
    natural=z['natural'].argmax(1)
    op=z['0001'].argmax(1)
    res['switch']=[cond(a,op==natural[i^1])for a in [allrows,~same,same]]
    res['n']=[len(i),int((~same).sum()),int(same.sum())]
    y=outputs(z)
    preds=dict(np.load(d/'forecast.npz'))
    def top(u):return np.where(keep,u[:,-1],-np.inf).argmax(1)
    third=top(y)
    entry=(op!=tgt)&(op!=src)&~same
    res['prediction']={}
    for f in [0,1]:
        w=valid&(i%4//2==f)
        scores={}
        def demean(x):
            return x-np.stack([x[w&(i%2==r)].mean(0)for r in [0,1]])[i%2]
        base=energy(demean(y))
        e={key:energy(demean(x-y))for key,x in preds.items()}
        for key,x in preds.items():
            score=top(x)==third
            scores[key]=dict(original=np.sqrt(energy(x-y)[w].mean(0)).round(5).tolist(),
                gain=[boot(base[:,j]-e[key][:,j],w,base[:,j])for j in range(4)],
                third=[cond(a,score)for a in [w&~same,w&entry]],
                winner=cond(w,x[:,-1].argmax(1)==op),
                joint=cond(w&entry,x[:,-1].argmax(1)==op))
        scores['vs0']=[boot(e['0'][:,j]-e['14'][:,j],w,base[:,j])for j in range(4)]
        scores['thirdGain']={key:boot((top(preds['14'])==third).astype(float)-(top(preds[key])==third),w&~same)for key in ['0','base']}
        scores['n']=[int(a.sum()) for a in [w,w&~same,w&entry]]
        res['prediction'][f]=scores
    obs.update(source=src,goal=tgt,base=natural[i],opWinner=op,third=third,predThird=top(preds['14']),valid=valid,matchColor=matched('color'),donor=z['donor'])
    with (B/f'{tag}_atlas.csv').open('w',encoding='utf-8-sig',newline='')as out:
        writer=csv.writer(out)
        writer.writerow(['index','object','frame','role','other','alias',*obs])
        for a,j in enumerate(i):
            writer.writerow([j,rows[j]['name'],rows[j]['frame'],rows[j]['role'],rows[z['donor'][a]]['name'],rows[j+4]['name'],
                             *[v[a] if valid[a] or key not in list(effect)+['KV_H','V_K'] else ''for key,v in obs.items()]])
    write(B/f'{tag}_stats.json',res)
    print(tag,res['all'],res['KV_color_alias'],res['prediction'][1]['14'],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:eval_model(tag)
