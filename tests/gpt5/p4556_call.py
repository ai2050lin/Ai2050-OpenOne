"""Downstream read path effects conditional on native attention. No averaging opposite directions."""
from p4556_routes import *
from p4556_identification import sets
def run(d,store):
    doc=data();sub=doc['subjects'];pairs=doc['pairs'];ij=np.asarray([p['ids']for p in pairs])
    gold=np.asarray([s['gold']for s in sub]);rows=[];b=[];q=[];trace=[];raw={}
    for mode in ['bridge','focus']:
        f=field(mode);full=f['score'];score=full[...,:11].astype(float)
        top=classify(score);raw[mode+'Top']=top
        flags=(full[...,0,:]!=full[...,1,:]).any(-1)
        print(mode,'changed rows',flags.sum(),'top',(top[...,0]!=top[...,1]).sum(),'max',abs(full[...,0,:]-full[...,1,:]).max(),flush=True)
        z=center(score)
        dev=z-z[...,8:9,:]
        err=sq(dev[ij[:,0]]-dev[ij[:,1]])
        glob=sq(dev[ij[:,0]]+dev[ij[:,1]])
        raw[mode+'E']=err
        raw[mode+'Common']=glob
        good=top==gold[:,None,None,None];orig=good[...,0];target=good[...,8];broken=target&~orig
        dose=f['gap'].astype(float).sum(0).reshape(-1,2,2,4)
        for g,ids,agg in sets(sub):
            for j,h in enumerate(PATHS+['donor']):
                hit=good[ids,...,j];owner=top[ids,...,j]
                b.append(dict(**g,mode=mode,arm=h,total=hit.size,correct=int(hit.sum()),consistent=int(hit.all((1,2)).sum()),
                             recovered=int((broken[ids]&hit).sum()),hurt=int((target[ids]&~hit).sum()),
                             equal=int((owner==top[ids,...,8]).sum()),flips=int((owner!=top[ids,...,0]).sum()),
                             first=int(hit[:,0].sum()),second=int(hit[:,1].sum())))
            q.append(add(dict(**g,mode=mode),agg,{},dict(attn=(dose[ids,...,0].mean((1,2)),dose[ids,...,2].mean((1,2))),
                    value=(dose[ids,...,1].mean((1,2)),dose[ids,...,2].mean((1,2))),
                    terminal=(dose[ids,...,3].mean((1,2)),dose[ids,...,2].mean((1,2))))))
        for g,ids,agg in sets(pairs):
            for grp,sl in [('both',slice(0,2)),('common',slice(0,1)),('science',slice(1,2))]:
                for frame in ['all','first','second']:
                    if frame!='all'and (grp!='both'or g['kind']!='all'):continue
                    si={'all':slice(None),'first':slice(0,1),'second':slice(1,2)}[frame]
                    def avg(u):return u[ids,si,sl].mean((1,2))
                    base=avg(err[...,0]);m=avg(glob[...,0])
                    for j,h in enumerate(PATHS):
                        cur=avg(err[...,j]);g0=avg(glob[...,j])
                        r=add(dict(**g,mode=mode,receiver=grp,frame=frame,arm=h),agg,
                            dict(better=score49(base-cur)),dict(G=(base-cur,base),sharedG=(m-g0,m),fraction=(base,base+m),
                                VminusA=(avg(err[...,2]-err[...,3]),base),interaction=(avg(err[...,2]+err[...,3]-err[...,4]-err[...,1]),base)))
                        rows.append(r)
        for i,v in enumerate(sub):
            if v['code']not in ('CAVE8','CATO4','CAHY4'):continue
            p=np.flatnonzero((ij==i).any(1))
            for j,h in enumerate(PATHS+['donor']):
                trace.append(dict(code=v['code'],mode=mode,arm=h,partners=len(p),target=v['gold'],choice=top[i,...,j].tolist(),
                    G=1-float(err[p,...,j].sum()/err[p,...,0].sum()),err=float(err[p,...,j].sum())))
    for name,v in [('route',rows),('behavior',b),('power',q),('cases',trace)]:check41(d,name+'.csv',v,store)
    pack(d,'errors.npz',raw,store)
if __name__=='__main__':
    spec=dict(SPEC,detail="Individual centered hue score versus donor. Difference of A-B errors and sum of errors, separate squared losses averaged within pair over prefixes and receivers. G=1-current loss / native loss, fraction=differential/(differential+common); VminusA=Gv-Ga. Interaction is on loss scale, not evidence of nonlinear computation. Report answer recovery separately. Equal genus and whole-family intervals, no pair-independence assumption.")
    calc(protocol('calls',spec,['call','internal','routes','identification'],['bridge','focus','material']),run)
