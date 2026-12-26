"""Reconstruct four-cell effects independently and check exposure sensitivity."""
from p4668_eval import *
def audit(tag):
    raw,r,obj,family,kind,gold=extract(tag)
    report=read(B/(tag+'_summary.json'))
    arms=list(raw['names'])
    excluded={v['name'] for v in read(OLD/'panel.json')}
    fresh=np.array([panel[i]['name'] not in excluded for i in obj])
    checks={}
    for group in ['plant','season','freshSeason','latin','common','food']:
        indices=(kind==('season' if group=='freshSeason' else group))&(family!='null')
        if group=='freshSeason':
            indices &= fresh
        h=np.where(indices&(r==(0 if group=='food'else 2)))[0]
        j=h+1
        assert (obj[j]==obj[h]).all()
        w=counts(family[h])
        tbl={}
        for k in layers:
            for depth in sorted(set([0,2,5,39-k])):
                key=f'b{k}d{depth}'
                frac={}
                values=raw[key].astype(float)
                scores=values[:,:,8]-values[:,:,4]
                scores-=scores[0:1].copy()
                q=3 if group!='food'else 1
                for label in [f'from{k}_','rot0_','rot1_','rot2_','group5_','group6_']:
                    direct=scores[arms.index(label+'0')]
                    diff=direct[h]-direct[j]
                    swap=scores[arms.index(label+str(q)),j]-scores[arms.index(label+'1'),h]
                    frac[label]=.5+.5*(w@(diff*swap))/(w@(diff**2))
                    if group!='freshSeason':
                        labelpair=group+('_skin_flesh' if group=='food' else '_flower_leaf')
                        expected=report['effects'][key][labelpair]['red'][label][0]
                        assert abs(frac[label][0]-expected)<1e-9
                nat=frac[f'from{k}_']
                rnd=np.mean([frac[f'rot{u}_']for u in range(3)],axis=0)
                tbl[key]=np.array([nat,rnd,nat-rnd])
        diff=tbl['b34d5']-tbl['b20d5']
        full=tbl['b34d5']-tbl['b20d19']
        checks[group]=dict(n=len(h),equal=[summary(x)for x in diff],full=[summary(x)for x in full])
        if group=='plant':
            assert np.allclose(checks[group]['equal'][2],report['primary']['net5'])
    # Same-flower contrasts include only intact two-object pairs.
    pairtruth=[v['truth'][0]for v in panel if v['kind']=='latin']
    match=np.array(pairtruth).reshape(40,2)
    keep=match[:,0]==match[:,1]
    close={}
    for k in layers:
        a=raw[f'b{k}d{39-k}'].astype(float)
        action=np.stack([a[arms.index(n)]-a[0]for n in ['one0','one1','one2','one3','one4','group5_0','group6_0']],1)
        codes=[]
        for sub in ['latin','common']:
            v=center(action[kind==sub,:,:11]).reshape(80,4,7,11)
            v=(v-v.mean(axis=1,keepdims=True)).reshape(80,-1)
            codes.append(v/np.linalg.norm(v,axis=1,keepdims=True))
        sim=codes[0]@codes[1].T
        ix=np.arange(80)
        delta=(sim[ix,ix]-sim[ix,ix^1]).reshape(40,2).mean(1)
        assert abs(delta.mean()-report['aliases'][str(k)][2])<1e-9
        close[k]=summary(counts(np.arange(keep.sum()))@delta[keep]/keep.sum())
    checks.update(sameFlower=close,pairs=int(keep.sum()))
    write(B/(tag+'_audit.json'),checks)
if __name__=='__main__':
    check_write(B,1<<26)
    for k,h in read(B/'seal.json').items():
        assert sha(ROOT/k)==h
    for tag in sys.argv[1:]:
        audit(tag)
