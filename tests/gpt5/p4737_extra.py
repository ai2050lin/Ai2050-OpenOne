"""Matched replay and derived endpoint tables. Exploratory, never substitute for P4737 primary tests."""
from p4737_score import *
def extra(tag):
    d=R/'matched'/tag
    for f,h in read(d/'done.json').items():assert sha(d/f)==h
    for f,h in read(R/'matched.json').items():assert sha(ROOT/f)==h
    ck=read(d/'audit.json');assert max(ck.values())<.01
    s=np.load(d/'scores.npz');a=read(d/'arms.json');t=s['tokens'][:,:,0]
    L=s['logits'].astype(float);assert len(a)==13 and np.isfinite(L).all()
    x=center(L-L[0]);size=np.load(d/'intensity.npz')
    old=read(R/f'{tag}_results.json');audit=read(R/f'{tag}_audit.json')
    sel=np.arange(580)<576;groups={'all':sel,'both':np.load(R/f'{tag}_end.npz')['qualified']}
    info={'audit':ck,'rms':float(np.sqrt((size['norm'][sel]**2).mean())),'zero':int((size['norm'][sel]==0).sum()),'arms':a}
    boot=np.random.default_rng(4737).integers(288,size=(10000,288))
    def interval(v):
        z=v[:576].reshape(288,2).mean(1)
        return [dmean(z)]+np.quantile(z[boot].mean(1),[.025,.975]).tolist()
    net={}
    for label,b in groups.items():
        table=info[label]={}
        for i,k in enumerate(['G','C','random']):
            j=2*i+1;pr=x[j:j+2];cl=x[j+6:j+8]
            free=sq(pr).mean(0);lock=sq(cl).mean(0)
            net[k]=lock-free
            table[k]=dict(free=dmean(free[b]),lock=dmean(lock[b]),ratio=pct(free[b],lock[b]),benefit=int((net[k][b]>0).sum()),
                          order=[dmean(v[b])for v in sq(cl)-sq(pr)],net=interval(net[k])if label=='all' else dmean(net[k][b]),
                          odd=dmean(sq((pr[0]-pr[1])*.5)[b]),even=dmean(sq(pr.mean(0))[b]))
        if label=='all':info['GvsC']=interval(net['G']-net['C'])
    write(R/f'{tag}_matched.json',info)
    print(tag,'rms',info['rms'],'GvsC',info['GvsC'],info['all'])
    d0=R/tag;rr=read(R/f'{tag}.json')['rows']
    with (R/f'{tag}_cases.jsonl').open(encoding='utf8') as inp,(R/f'{tag}_combined.jsonl').open('w',encoding='utf8')as dest:
        for i,line in enumerate(inp):
            v=json.loads(line);assert v['row']==i and v['text']==rr[i]['text']
            v['matched']={k:[int(t[j,i]),vocab[L[j,i].argmax()],float(sq(x[j,i])),float(s['kl'][j,i])] for j,k in enumerate(a)}
            print(json.dumps(v,ensure_ascii=False,separators=(',',':')),file=dest)
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:extra(k)
