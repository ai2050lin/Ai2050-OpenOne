"""Correct sign of vector predictions; all rankings are invariant to the sign."""
from p4494_base import *
import p4494_reverse as rev
ROOT=BASE/'orientation';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='79c3d124b753bfe2fd6033d30f7756f6603ccb6591a030664237da3915a89cd0'
WAYS=rev.WAYS
def prior():rev.prior();checkmod(rev,PAR)
def design():
    return plan94(__file__,'orientation','更正扣除方向后逐题复核全部颜色向量和距离排序',
      '扣去 d 后颜色分数响应为负 Jd。排序不变，向量预报必须比较相同方向。',
      '仅复用 reverse 的导数矩阵和历史输出，在负号修正后核对二选一结果逐项相同。',
      'Post hoc sign correction on P4494 reverse only, do not use vector R from reverse. '
      'Keep rankings and gates frozen and reproduce numerically, compare donor-minus-own vectors with '
      'negative J times donor-minus-own. Family bootstraps 4000 seed4475. CPU 900s 72MiB.',
      dict(reverse=PAR),['p4494_margin.py','p4494_contrast.py','p4494_matrix.py','p4494_reverse.py'])
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
def contexts(q):
    rows=crosscheck(q)
    j=np.arange(N)
    swap=((j//HOLD)*HOLD+(j%HOLD+8)%HOLD)
    need(all(rows[i]['genus']!=rows[s]['genus'] and rows[i]['name']==rows[s]['name'] and
         rows[i]['field']==rows[s]['field'] for i,s in enumerate(swap)),'swap')
    return dict(unrelated=swap,congener=j^2,alias=j^1,part=j^4,wording=sw())
def matrixgap(a,x):
    # mean J^T J computed in the ten-colour contrast space
    A=ten(a.transpose(0,2,1)).transpose(0,2,1)
    out=np.empty(N);u=x[:,1:]-x[:,:1]
    for p in range(2):
        m=np.arange(DEV)//4%2==p
        B=A[m].reshape(-1,256);mat=B.T@B/m.sum()
        ix=np.arange(N)//4%2==p
        d=((u[ix]@mat)*u[ix]).sum(-1)
        out[ix]=d[:,1]-d[:,0]
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=crosscheck(q);f=fam(q);d=vectors(q)
    z=np.load(rev.D/'project.npz');mat=np.load(rev.D/'full.npy').astype(float)
    a=mat[:DEV];J=mat[DEV:]
    errors={'donor':rel(z['full'],natural()),'fixed':rel(applyJ(J,fixed(q)[:,None])[:,0],tr.loadterms()['all']),
            'center':float(np.linalg.norm(mat.sum(1))/np.linalg.norm(mat)),'block':float(z['errors'].max())}
    need(all(v<(.01 if k=='block' else 1e-4) for k,v in errors.items()),'matrix error '+str(errors))
    y={k:ten(z[k]) for k in WAYS}
    for k in WAYS[:3]:
        need(rel(applyJ(np.load(rev.D/(k+'.npy'))[DEV:].astype(float),d),z[k])<1e-6,'contraction')
    for k,ids in contexts(q).items():y[k]=ten(applyJ(J[ids],d))
    y['mean']=ten(d@a.mean(0).T)
    y['meanPart']=ten(applyJ(np.stack([a[np.arange(DEV)//4%2==p].mean(0) for p in range(2)])[np.arange(N)//4%2],d))
    forecasts={k:gap(v) for k,v in y.items()}
    forecasts['metric']=matrixgap(a,d)
    report=dict(errors=errors);summary=[]
    tab=[dict(case=row['case_id'],noun=row['noun'],**{k:float(t0[j]) for k,t0 in forecasts.items()}) for j,row in enumerate(rows)]
    for mode in MODES:
        truth0=ten(truth(mode));lab=gap(truth0)
        votes={k:hit(v,lab) for k,v in forecasts.items()}
        for i,frame in enumerate(FRAMES):
            r=report.setdefault(mode,{})[frame]={}
            sl=rowslice(i)
            def diff(z0):return z0[sl,1:]-z0[sl,:1]
            ref=diff(truth0)
            for k,v in votes.items():
                w=r[k]=dict(acc=aggregate(v[sl],f),gain=aggregate((votes['full']-v)[sl],f))
                if k in y:w['R']=fitstat(ref,-diff(y[k]),ref*0,f)['R']
                summary.append(dict(mode=mode,frame=frame,method=k,acc=w['acc'][0],gain=w['gain'][0],
                         lower=w['gain'][1],R=w.get('R',['NA'])[0]))
            ok=lambda k:r[k]['gain'][0]>=.05 and r[k]['gain'][1]>0
            r['main_pass']=r['full']['acc'][0]>=.75 and all(ok(k) for k in ['mean','metric','unrelated'])
            r['specific']={k:ok(k) for k in ['congener','alias','part','wording']}
    prior0=read(rev.D/'conclusion.json')
    for mode in MODES:
        for frame in FRAMES:
            for k in forecasts:
                w=report[mode][frame][k]
                prev=prior0[mode][frame][k]
                need(all(w[b1]==prev[b1] for b1 in ['acc','gain']),'invariance')
            need(report[mode][frame]['specific']==prior0[mode][frame]['specific'],'specificity')
    return report,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
