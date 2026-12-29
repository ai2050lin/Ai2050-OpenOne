"""Post hoc robustness: no visible word and no shared subword, compare fixed donors at equal norm."""
from p4746_score import *
import re
def component(tag):
    d=R/tag;rows=read(R/f'{tag}.json')['rows'];m=np.load(d/'metrics.npz')
    clean=m['mask_clean'];i=np.arange(len(rows))
    def grams(s):
        s=''.join(re.findall('[a-z]+',s.lower()))
        return {s[j:j+3]for j in range(len(s)-2)}
    tokens=[grams(r['name']) for r in rows]
    same=np.array([bool(tokens[j]&tokens[j^1])for j in i])
    # avoid trivial all-zero character sets being interpreted as evidence
    latin=np.array([bool(v)for v in tokens])
    strict=clean&((~same&latin).reshape(-1,8).all(1).repeat(8))
    relative=np.array([len(r['N'])for r in rows])
    fam=np.array([r['family']for r in rows])
    match=clean&(fam==fam[i^4])&(fam==fam[i^6])&(abs(relative[i^1]-relative[i^5])<=1)&(abs(relative[i^1]-relative[i^7])<=1)
    y=m['labels'];winner=m['winners'];loss=m['costs'];H=m['HE'];sub=m['sub']
    yy=labels(np.load(d/'scores.npz')['logits'],y[sub])
    wh=np.concatenate([winner[:1,sub],yy])
    results={}
    for name,mask in dict(main=m['mask_main'],clean=clean,trigram=strict,matched=match,
            cleanDaily=clean&m['mask_daily'],cleanPlant=clean&m['mask_plant'],known=m['mask_known'],
            season=m['mask_season'],dual=m['mask_dual'],seasonClean=m['mask_seasonClean'],flower=m['mask_flower']).items():
        if not mask.any():continue
        q=mask[sub];idx=np.where(mask)[0]
        geo=np.stack([m[k][:,0]for k in ('embed','natural8','noHistory8','h14','arm0','arm1','arm2','arm4')])
        row=dict(n=len(idx),groups=int(np.unique(idx//8).size),U=geo[:,idx].mean(1).tolist(),
                 base=float(loss[1,idx].mean()),cost=loss[:,idx].mean(1).tolist(),
                 shallow=None)
        if q.any():
            ok=wh==y[sub];mask1=ok[0]&q&~ok[1];safe=ok[0]&q&ok[1]
            row['shallow']=dict(n=int(q.sum()),correct=int((q&ok[0]).sum()),errors=H[:,q].mean(1).tolist(),
                       lost=int(mask1.sum()),rescued=ok[:,mask1].sum(1).tolist(),harm=(~ok[:,safe]).sum(1).tolist(),
                       deepU=m['subU'][:,q,0].mean(1).tolist())
        results[name]=row
    # Semantic and spelling similarity both affect these estimates. Keep the controls separate.
    # Group bootstrap confidence limits here are exploratory, not additional registered gates.
    ctr=np.stack([loss[7]-loss[6],loss[8]-loss[6],loss[9]-loss[6],
                  loss[13]-loss[12],loss[1]-loss[12],loss[11]-loss[4],loss[10]-loss[4],
                  loss[4]-loss[12],loss[1]-loss[6]],1)
    results['secondary']=np.stack([ctr[:N].mean(0),*bounds(ctr)]).T.tolist()
    write(R/f'{tag}_specific.json',results)
    print(tag,'extra',[(n,r['n']) for n,r in results.items() if n!='secondary'])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:component(tag)
