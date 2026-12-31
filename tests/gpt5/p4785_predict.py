"""Fixed cross-fitted activation forecasts and independent behavioral qualification."""
from p4785_panel import *
import csv,json
from functools import lru_cache
rows=read(R/'rows.json');doc=read(R/'llama.json')
vocab=np.array(doc['cols'])[:,0];ix=np.arange(len(rows));idx=np.array([words.index(r['answer'])for r in rows])
slot,domain,mode,policy,speaker,cond,schedule,topic=[np.array([r[k]for r in rows])for k in ('slot','group','mode','policy','speaker','condition','schedule','topic')]
same=np.array([v['series'][-1]==v['topic']for v in rows])
runID='P4785/'+sha(R/'seal.json')[:16]
def table(name,x):
    if not x:return
    with (release/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
def checkseal(p):
    for k,h in read(p).items():assert sha(ROOT/k)==h,k
def natural():
    for k,h in read(M/'done.json').items():assert sha(M/k)==h,k
    parts=[dict(np.load(p))for p in sorted(M.glob('part*.npz'))]
    assert len(parts)==8
    return {k:np.concatenate([x[k]for x in parts])for k in parts[0]}
def eligibility(data,save=True):
    top=data['ids'][:,0];hit=(top==vocab[idx]);other=(top!=vocab[idx^1])&~hit
    bad=set()
    for b in range(8):
        for j in range(2):
            if data['refID'][2*b+j,0]!=top[b*576+j]:bad.add(int(slot[b*576+j]))
    eligible=np.zeros((4,3,2),bool);items=[]
    for g in range(4):
        for c in range(3):
            for code in (0,1):
                x=ix[(domain==g)&(cond==c)&((policy>0)==code)]
                p=x[speaker[x]==0];q=x[policy[x]==1]
                pair=hit[p]&hit[p+1];both=hit[q]&hit[q+2]
                passed=hit[x].mean()>.75 and other[x].mean()<=.10 and (c!=0 or pair.mean()>.5)and (not code or both.mean()>.5)
                eligible[g,c,code]=passed
                items.append(dict(domain=topics[2*g],condition=c,code=code,n=len(x),hit=int(hit[x].sum()),outside=int(other[x].sum()),
                    pairs=len(p),both=int(pair.sum()),bothMappings=int(both.sum())if code else None,passed=bool(passed)))
    panels=[];blocks={'word':[],'code':[],'distance':[]}
    for j in range(0,len(rows),18):
        g=domain[j];s=int(slot[j])
        a=bool(eligible[g,0,0] and hit[j:j+2].all()and s not in bad)
        b=bool(a and eligible[g,0,1] and hit[j+2:j+6].all())
        panels.append(dict(slot=s,schedule=int(schedule[j]),word=a,code=b))
        for y,first,n,yes in [('word',j,2,a),('code',j+2,4,b)]:
            if yes:
                blocks[y]+=list(range(first,first+n))
                if eligible[g,1,int(y=='code')]and eligible[g,2,int(y=='code')]:
                    blocks['distance']+=list(range(first+6,first+6+n))+list(range(first+12,first+12+n))
    if save:table('eligibility',items);table('panel',panels)
    return dict(blocks=blocks,eligibility=items,excluded=sorted(bad))
def forecasts(data):
    f=(slot//2+slot%2*2+slot//8)%4
    z=data['z'].astype(float);pred={'mean':np.empty_like(z)}
    for i in range(4):
        te=f==i;pred['mean'][te]=z[~te].mean(0)
    for label in ('h0','h8','h14','h17'):
        x=data[label].astype(float);out=np.empty_like(z);K=x@x.T
        for i in range(4):
            test=ix[f==i];train=ix[f!=i];assert not set(slot[train])&set(slot[test])
            gram=K[np.ix_(train,train)];cross=K[np.ix_(test,train)]
            col=gram.mean(0);offset=col-col.mean()
            gram-=col[:,None]+offset
            cross-=cross.mean(1,keepdims=True)+offset
            gram.flat[::len(train)+1]+=.01*np.diag(gram).mean()
            bias=z[train].mean(0)
            out[test]=bias+cross@np.linalg.solve(gram,z[train]-bias)
        pred[label]=out.astype(np.float32)
        print(label,'sealed candidate',flush=True)
    return dict(pred,fold=f)
if __name__=='__main__':
    checkseal(R/'seal.json');checkseal(R/'forecast_seal.json')
    release.mkdir(exist_ok=True)
    data=natural();res=eligibility(data)
    print('blocks',[(k,len(w),len(set(slot[w])))for k,w in res['blocks'].items()],res['excluded'],flush=True)
    assert not(R/'prediction.npz').exists()
    write(R/'selection.json',res)
    np.savez(R/'prediction.npz',**forecasts(data))
    write(R/'causal_seal.json',{str(k.relative_to(ROOT)):sha(k)for k in [R/'forecast_seal.json',R/'selection.json',R/'prediction.npz',M/'done.json',src/'p4785_causal.py',src/'p4785_predict.py']})
