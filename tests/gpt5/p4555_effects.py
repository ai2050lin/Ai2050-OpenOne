"""Signed cross-form transfer, cuts and behavioral effective denominators. No label in intervention."""
from p4555_base import *
from p4555_measure import strata
def response(d,store,modes):
    rec=panel();n0=rec['idx'][0];items=rec['recs'][n0:];sub=list(strata(items))
    rows=[];joint=[];cases=[];counts=[];raw={}
    for mode,entries in modes.items():
        z=field(mode);score=z['score'][...,:11].astype(float)
        top=classify(score);gold=np.array([v['gold']for v in items])
        correct=top==gold[:,None,None,None,:,None]
        u=center(score);e=u[:,:,:,:,0]-u[:,:,:,:,1]
        v=e.mean(2);loss=sq(v-v[:,:,:,:1])
        power=z['dose'].astype(float).sum(0).reshape(len(items),2,2,2,2,-1).mean((2,4))
        raw[mode]=v;raw[mode+'Top']=top
        for method,j,a,b in entries:
            # j=cut, a=matched donor, b=switched. Data axes pair, list condition, recipient, arm.
            cut=loss[...,j];same=loss[...,a];wrong=loss[...,b]
            win=score49(wrong-same)
            require(np.allclose(power[...,a],power[...,b],rtol=5.e-5,atol=1.e-6),'dose')
            truth=sq(v[:,:,:,0])
            improve=dot(v[:,:,:,a]-v[:,:,:,j],v[:,:,:,0]-v[:,:,:,j])
            baseline=truth
            for tag,m,agg in sub:
                w=win[m]
                g=dict(mode=mode,method=method,**tag)
                joint.append(add(dict(**g,nAll=int((w==1).all((1,2)).sum()),nReverse=int((w==0).all((1,2)).sum())),agg,dict(
                    allWin=(w==1).all((1,2)),allLoss=(w==0).all((1,2)),bothRegs=(w==1).all(1).mean(1),W=w.mean((1,2)),good=(same[m]<cut[m]).mean((1,2))),
                    dict(G=((cut[m]-same[m]).mean((1,2)),cut[m].mean((1,2))),
                    gap=((wrong[m]-same[m]).mean((1,2)),cut[m].mean((1,2))))))
                for r,h in np.ndindex(2,2):
                    def get(z0):return z0[m,r,h]
                    den=get(cut);sa=get(same);wr=get(wrong);tru=get(truth)
                    t0=dict(**g,reg=r,receiver=h)
                    sel=correct[m,r,:,h]
                    rows.append(add(t0,agg,dict(W=get(win),better=score49(den-sa),hit=sel[...,a].mean((1,2)),hitWrong=sel[...,b].mean((1,2)),dose=get(power)[...,a]),
                        dict(G=(den-sa,den),wrongG=(den-wr,den),gap=(wr-sa,den),slope=(get(improve),den),damage=(den,tru))))
                    ab=sel[...,0];br=ab&~sel[...,j]
                    counts.append(dict(**g,reg=r,receiver=h,correct=int(ab.sum()),broken=int(br.sum()),sameBack=int((br&sel[...,a]).sum()),
                        wrongBack=int((br&sel[...,b]).sum()),sameLost=int((ab&~sel[...,a]).sum()),wrongLost=int((ab&~sel[...,b]).sum()),
                        sameChanged=int((top[m,r,:,h,:,a]!=top[m,r,:,h,:,0]).sum()),wrongChanged=int((top[m,r,:,h,:,b]!=top[m,r,:,h,:,0]).sum())))
            for i in range(len(items)):
                cases.append(dict(i=i,part=items[i]['part'],method=method,code=items[i]['code'],original=items[i]['original'],gold=gold[i].tolist(),
                    cut=cut[i].tolist(),matched=same[i].tolist(),other=wrong[i].tolist(),win=win[i].tolist(),
                    top=top[i][...,[0,j,a,b]].tolist()))
    for name,values in [('effects',rows),('joint',joint),('behavior',counts),('cases',cases)]:check41(d,name+'.csv',values,store)
    pack(d,'responses.npz',raw,store)
def protocols(stage,modes,scripts):
    spec=dict(SPEC,arms=modes,analysis="Error across 11 centered group A-B scores per order averaged before squaring. E=cut damage vs natural F. G=1-same error/E. W=paired win vs reversed donor for returning to F. slope=projection of rescue on F-cut. Report actual answer top and simultaneous wins across 2 registers x 2 recipients. Family intervals pointwise exploratory. Same vs wrong within a pair are sign reflections, not independent observations. Both-assay directions kept and summarized separately.")
    return protocol(stage,spec,['measure','survey','effects',*scripts],['measure',*modes])
if __name__=='__main__':
    modes={'components':[['full',1,2,3],['content',1,4,5],['mass',1,6,7]]}
    calc(protocols('effects',modes,['engine']),lambda d,s:response(d,s,modes))
