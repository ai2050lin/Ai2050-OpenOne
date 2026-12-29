"""Post hoc exact lexical exclusions. No claim to remove stems or taxonomy."""
from p4727_score import *
import re
def check(tag):
    d=R/tag
    docs=[read(R/f'{t}.json')['rows']for t in MODELS]
    pairs=read(R/'pairs.json')
    ok=[]
    for i,p in enumerate(pairs):
        def ids(f,row,j):
            r=row[8*i+4*f+2*j]
            return set(r['ids'][r['lo']:r['end']])
        overlap=any(ids(0,row,j)&ids(1,row,j)for row in docs for j in [0,1])
        def lex(s):return set(re.findall('[a-z]+',s.lower()))
        ok.append(not overlap and not any(lex(u['n'])&lex(u['alias'])for u in p['pair']))
    base=native(np.load(d/'base.npy')[:2000].astype(float))
    ko=native(np.load(d/'ablation.npy')[5].astype(float))
    summary={}
    for group,sl in [('old',slice(122)),('fresh',slice(122,None))]:
        gold=np.array([[vocab.index(u['gold'][0][0])for u in p['pair']]for p in pairs[sl]])
        pattern=np.eye(11)[gold[:,0]]-np.eye(11)[gold[:,1]]
        z=center(((base-ko)[sl,:,0,0,:11]-(base-ko)[sl,:,1,0,:11])*.5)
        z=z-((z*pattern[:,None]).sum(-1)*.5)[...,None]*pattern[:,None]
        z*=np.sign(gold[:,1]-gold[:,0])[:,None,None]
        label=np.sort(gold,axis=1)@np.array([11,1])
        rng=np.random.default_rng(4727)
        stats={}
        for tag0,m in [('noOverlap',np.array(ok[sl])),('overlap',~np.array(ok[sl]))]:
            blocks=[np.flatnonzero(m&(label==k))for k in np.unique(label)if (m&(label==k)).sum()>1]
            if not blocks:continue
            ii=np.concatenate(blocks)
            c=cos(z[:,0,None,:],z[None,:,1,:])
            null=sum(c[b,rng.permuted(np.broadcast_to(b,(10000,len(b))),axis=1)].sum(1)for b in blocks)/len(ii)
            score=np.diag(c)[ii].mean()
            other=np.mean([(c[b[:,None],b].sum()-c[b,b].sum())/(len(b)-1)for b in blocks])*len(blocks)/len(ii)
            stats[tag0]=dict(total=m.sum(),used=len(ii),strata=len(blocks),true=score,wrong=other,diff=score-other,p=(1+(null>=score-1e-12).sum())/10001)
        summary[group]=stats
    write(d/'lexical.json',summarize(summary))
    print(tag,summary['fresh']['noOverlap'],summary['old']['noOverlap'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:check(tag)
