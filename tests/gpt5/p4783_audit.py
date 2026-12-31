"""CPU checks. Rebuild all H8 and B17 donor actions separately from stored clean/lesioned arrays."""
from p4783_panel import *
import json,csv
from functools import lru_cache
M=R/'compact'
run='P4783/'+sha(R/'seal.json')[:16]+'/compact'
rows=read(R/'rows.json');doc=read(R/'llama.json');spec=read(M/'arms.json')
arms=list(spec);j=arms.index
N=len(rows);a=np.arange(N);tokens=np.array(doc['cols'])[:,0]
slot,mode,topic,code,rev,examples,group,who=[np.array([r[k]for r in rows])for k in ['slot','mode','topic','code','rev','examples','category','speaker']]
idx=np.array([words.index(r['answer'])for r in rows]);same=np.array([r['first']==r['second']for r in rows])
def part(i):return M/f'part{i}.npz'
def delta(x,y,lim=.001):
    e=float(np.max(abs(x-y)));assert e<lim,(e,lim)
    return e
def audit(start):
    p=np.load(part(start));ii=a[start:start+256]
    for k in p.files:assert np.isfinite(p[k]).all(),k
    o=p['option'];assert np.all(p['logits'][:,:,0]>=o.max(-1)-.00001)
    for b in range(len(tokens)):
        x,y=np.where(p['ids'][:,:,0]==tokens[b])
        if len(x):delta(p['logits'][x,y,0],o[x,y,b],.00001)
    bad=np.where((p['ids'][:,:2,0]!=p['orig_ids'][:,0,None]).any(1))[0]
    assert np.array_equal(p['bad'],bad)
    ref=delta(o[:,:2],p['orig_option'][:,None],.03)
    full=max(delta(o[:,2+k],p['direct'+str(k)],.03)for k in [0,1])
    g=p['gate'];u=p['up'];z=p['before'];prod=p['product']
    err=delta(g/(1+np.exp(-g))*u,z,.002)
    rest=z.copy();rest[j('H4restoreZ')]=z[0];delta(rest,prod)
    r=np.arange(256);sel=2<<(r%2);other=6-sel
    w=p['attention'];val=p['cueV'];b=j('H4off')
    avg=lambda h,x:np.einsum('nt,ntd->nd',w[h],x)
    nat=p['native8'];out=p['applied8'];checks=[]
    for h,k in enumerate(arms):
        q=spec[k];y=nat[h].copy()
        checks.append(delta(p['term8'][h],avg(h,val[q])))
        checks.append(delta(nat[h],nat[[0,2,3][q]]))
        if k in ['H4rotate','H8rot','replay']:continue
        if k=='H4restoreV':y+=avg(h,val[0]-val[1])
        if k=='H4wrong':y+=avg(h,val[0,r^sel]-val[1])
        if k=='H4onlyV':y+=avg(h,val[1]-val[0])
        if k in ['H8off','H4H8off']:y-=p['term8'][h]
        for op,bit in [('H8speaker',1),('H8selected',sel),('H8other',other),('H8rule',8),('H8same',8^sel)]:
            if op==k:y+=avg(h,val[0,r^bit]-val[0])
        checks.append(delta(y,out[h]))
    for head in ['24','27']:
        d=p['term'+head];f=p['header'+head];base=p['native'+head];m=p['applied'+head]
        if start>=2048:delta(d,0)
        for h,k in enumerate(arms):
            y=base[h].copy()
            if k=='replay':continue
            if h>=j('rule24'):
                delta(d[h],d[0]);delta(f[h],f[0])
                mask={'samePair':sel^8,'selectedPair':sel,'speakerPair':1}.get(k,8)
                if k in ['rule'+head,'rulePair','samePair','selectedPair','speakerPair','allRule']:y+=d[0,r^mask]-d[0]
                if k in ['allRule','headerPair']:y+=f[0,r^mask]-f[0]
            checks.append(delta(y,m[h]))
    return dict(start=start,ids=ii[bad].tolist(),replay=ref,full=full,product=err,edge=max(checks),
        h4=float(p['check14'][0]),peer=delta(p['matched'][0],p['matched'][2]),equal=delta(p['match8'][...,0],p['match8'][...,1]),
        native=max(float(p['replay'+h].max())for h in ('8','24','27')))
def main():
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    for f,h in read(M/'done.json').items():assert sha(M/f)==h
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    for i,r in enumerate(rows):
        assert tk.encode(r['text']).ids==doc['seq'][i]
        header=np.array(doc['seq'][i])[np.array(doc['reg'][i])==1]
        assert header[topic[i]^(slot[i]//4%2)]==tokens[idx[i]]
        assert idx[i^(2<<who[i])]==idx[i]^1 and idx[i^(4>>who[i])]==idx[i]
        assert idx[i^1]==idx[i]^int(not same[i])
        if code[i]:assert idx[i^8^(2<<who[i])]==idx[i]
    checks=[audit(k)for k in range(0,N,256)]
    out=dict(run=run,checks=checks,excluded=sorted({int(slot[i])for b in checks for i in b['ids']}))
    write(R/'audit.json',out);print(run,len(checks),'excluded',out['excluded'])
if __name__=='__main__':main()
