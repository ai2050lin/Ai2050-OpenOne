"""Four-cell interaction of natural recalculation paths, same frozen source injection in all four cells."""
from p4495_base import *
import p4495_stream as st,p4495_paths as cl
ROOT=BASE/'factor';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='45970da553891f182650e205d5eb816f815a738c8a0be2ad53c0160d51b6c609'
CELLS=dict(att_mlp=['noMLP','noAtt','frozen'],gate_up=['noUp','noGate','noMLP'],
           weight_value=['noV','noW','noAtt'],at13=['stop13','start13','frozen'],
           at20=['stop20','start20','frozen'])
def prior():cl.prior();checkmod(cl,PAR)
def design():
    return plan95(__file__,'factor','浅中层两段或两条计算分支能否分别计算后相加',
       '单独开放两条路径的效果相加仍会偏离两条同时开放的效果，且部分偏差在末位读取之前已经出现。',
       '同一物名外源改变下四格相减。分开报告传入量与颜色、偏差相对量，比较实测传入偏差经 J 的条件预报。',
       'Reuse exposed clamps with fixed source. Label A and B for open first or second while other '
       'off, F for neither, Y for both. I = Y - A - B + F. Score norm2(I)/norm2(Y) and '
       'dot(I,Y)/norm2(Y), both V and centered ten scores. Primary MLP x attention. Nonadditivity '
       'material if relative squared error lower>.1 on both wordings for species-part and single. '
       'Compare conditional ten-score forecast J I_V to zero and part-swapped J I_V. R>.1 gain>=.05 '
       'lower>0 on both framings. Also evaluate attenuation from projection with CI, no localization '
       'from output-only interaction. Save four cells per example. 4000 family draws seed4475. '
       'CPU 900s disk 72 MiB. No independent validation or claim of narrow necessity.',
       dict(parent_clamp=PAR,factors=CELLS),['p4495_trace.py','p4495_stream.py','p4495_clamp.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
def interact(x,k):
    ids=[cl.BR.index(p) for p in ['all']+CELLS[k]]
    a=x[:,ids]
    return a,a[:,0]-a[:,1]-a[:,2]+a[:,3]
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    errors,v,z=cl.observations();f=fam(q);rows=crosscheck(q)
    J=np.load(rev.D/'full.npy')[DEV:].astype(float)
    Jpart=J[rev.contexts(q)['part']]
    r={};tab=[];out=[];data={}
    for j,k in enumerate(CELLS):
        va,iv=interact(v,k);ya,iy=interact(z,k)
        pred=deriv(iv);alt=ten(applyJ(Jpart,iv[:,None])[:,0])
        data[k]=np.stack([iy,pred,alt],1)
        frame0=r[k]={}
        for i,frame in enumerate(FRAMES):
            f0=frame0[frame]={};sl=rowslice(i)
            for name,fn in [('single',lambda z:z),('interaction',cross)]:
                def take(z):return fn(z[sl])
                rr=f0[name]={}
                for mode,a,b0 in [('V',va,iv),('native',ya,iy)]:
                    w=rr[mode]={};y=take(a[:,0]);e=take(b0)
                    w['relative']=ratio((flat(e)**2).sum(1),(flat(y)**2).sum(1),f)
                    w['projection']=align(e,y,f)
                    w['material']=bool(w['relative'][1]>.1)
                rr['conditional']=armscore(take(iy),take(pred),take(pred)*0,take(alt),f)
                out.append(dict(factor=k,frame=frame,metric=name,V=rr['V']['relative'][0],
                      Vproj=rr['V']['projection'][0],output=rr['native']['relative'][0],
                      proj=rr['native']['projection'][0],R=rr['conditional']['R'][0],
                      other_part=rr['conditional']['roll']['simple'][0],joint=rr['conditional']['joint']))
        for i,row in enumerate(rows):
            tab.append(dict(case=row['case_id'],factor=k,IV=float(np.linalg.norm(iv[i])),
                IZ=float(np.linalg.norm(iy[i])),error=float(np.linalg.norm(pred[i]-iy[i])),
                **{role:float(np.linalg.norm(ya[i,j0])) for j0,role in enumerate(['both','first','second','neither'])}))
        log('interaction',j+1,len(CELLS))
    if first:np.savez(D/'predict.npz',**data)
    with np.load(D/'predict.npz') as x:
        need(all(np.array_equal(v,x[k]) for k,v in data.items()),'interaction')
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
