"""Independent checks on enrolled panels. Secondary Qwen all-trial and GLM exclusions."""
import p4766_score as sc
from p4766_score import *
import csv
def extra():
    saved=sc.R
    try:
        sc.R=R/'extra'
        return get('glm')
    finally:sc.R=saved
def glm_join():
    t=get('glm');a=extra()
    e=glm(a);write(R/'extra/glm_report.json',e)
    n=len(t.rows);t.pairs['nonArticle']=np.concatenate([t.pairs['nonArticle'],a.pairs['nonArticle']+n])
    assert set(map(tuple,t.doc['seq'])).isdisjoint(map(tuple,a.doc['seq']))
    for col in ('cl','ref','p','win','hit','base','runner'):
        setattr(t,col,np.concatenate((getattr(t,col),getattr(a,col))))
    for k in t.m:t.m[k]=np.concatenate((t.m[k],a.m[k]))
    t.doc['seq']+=a.doc['seq'];t.rows+=a.rows
    g=glm(t)
    with (R/'pairs.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['batch','hit','miss','token','piece','P_hit','P_miss','sourceHit','sourceMiss','dGapHit','dGapMiss'])
        for i,j in t.pairs['nonArticle']:
            w.writerow([int(i>=n),i,j,t.base[i],t.token(t.base[i]),t.p[i],t.p[j],t.cl[i],t.cl[j],t.m['gap'][i],t.m['gap'][j]])
    g['pairs']=t.pairs['nonArticle'].tolist()
    write(R/'glm_combined.json',g)
    print('GLM',e['n'],g['n'],str(g['tokens'])[:174])
    for b in (e,g):
        for k in ['hit','miss']:
            d=b['all'][k];print(k,d['flip'],*(np.round(d['ci'][q],4).tolist()for q in ('entropy','gap','entropyCtrl','gapCtrl')))
def audit():
    out={}
    for label,t in [('qwen',get('qwen')),('glm',get('glm')),('supplement',extra())]:
        a=t.f
        peak=float(abs(a['lp'][:,0]-a['lp'][:,1]).max())
        assert peak<1e-4 and np.array_equal(a['ids'][:,0],a['ids'][:,1])
        r=out[label]=dict(rows=len(t.rows),replay=peak,excluded=int((~t.good).sum()),natural=read(t.d/'audit.json'))
        for j,b in t.raw.items():
            assert (b['applied'][2]==0).all()
            z=b['up']*(b['gate']/(1+np.exp(-b['gate'])))
            assert np.allclose(b['z'],z,atol=1e-4,rtol=1e-4)
        if label!='qwen':continue
        r['counts']={}
        assert np.array_equal(t.nat['ids'],np.load(R/'qwen_failed/natural.npz')['ids'])
        for i,c in enumerate(('white','yellow','black')):
            material=np.array([v['answer']==c for v in t.rows])
            answer=np.array([t.token(id).strip().lower()==c for id in t.base])
            sig=(t.raw['34']['up'][0,:,i]>0)==(i==2)
            rec=r['counts'][c]={}
            for a,b in [('both',material&answer),('taskOnly',material&~answer),('winnerOnly',~material&answer),('neither',~material&~answer)]:
                ix=b&(t.task=='given');rec[a]=[int(sig[ix].sum()),int(ix.sum())]
        print(r['counts'])
    write(R/'audit.json',out)
if __name__=='__main__':glm_join();audit()
