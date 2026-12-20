"""Worst same-reference neighbor and observed normalized transfer are separate targets."""
from p4500_base import *
import p4500_projection as pj,p4500_alias as al
ROOT=BASE/'neighbors';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='19c3eb65e4763b5e38f3a1298edbb4bc594121f8dfc69fe7f157a9c060a97205'
SUB='646083cbbb79be2ed394a67be8ad2e149d2da4adc20ccc05a1f659ae08c2ed4b'
def prior():prior00();checkmod(pj,PAR);checkmod(al,SUB)
def design():
    return plan00(__file__,'neighbors','在固定的 170 个候选中检查最难同花色近邻和实际干预胜者',
    '改善 D 的预报能改善干预预报，但不一定能用十色响应识别同一物种。与未投影的名称残差和 B11 对比。',
    '固定问法部位和异名方向。先算全体分数，再按参考花色及同属计分。已有实测仅比较同属异名，不以距离代替实际误伤。',
    'Old fixed 170 gallery. Forecast alternative interventions on normalized head vectors by H*delta. '
    'Cross-fitted queries with each candidate scored in its own fold, not jointly out of sample. '
    'No gold before scoring. Primary res23 vs B11: accuracy >=.60 and gain>=.05 lower>0 over B11 '
    'and always-alias in observed winner both precisions both frames. Separate identity test: strict '
    'top1 vs all and vs other same reference flower with ties within 1e-12 fail. Require .50 strict '
    'all sixteen both species and +.05 lower>0 vs signed mean product, spelling and hs23. '
    '4000 fixed-pool family draws seed4475. CPU900s 72MiB.',
    dict(projection=PAR,alias=SUB),['p4500_ledger.py','p4500_capture.py','p4500_projection.py','p4500_alias.py'])
def matrices(q,log):
    idx=gallery.gallery();ix,n,_=panel(q)
    z,L=bank98(q)
    out=dict(lex=L[ix[:,None],ix[idx]])
    for k,x in [('embed',z['embed']),('product',pool98(f64(np.load(tk.sg.D/'products.npy')),n))]+[
        ('hs'+str(l),pool98(f64(np.load(pj.ac.D/f'n{l}.npy')),n)) for l in pj.ac.LAYERS]:
        v=normframe(x,q)
        out[k]=(v@v.T)[ix[:,None],ix[idx]]
    log('name',1,5)
    J,H,d,g,*_=raw00(q)
    P=np.load(pj.D/'forecast.npz')
    for j,(k,A,a) in enumerate([('B11',H,g),('res23',H,P['res23']),('pure23',H,P['pure23']),('late',J,d)]):
        b0=a.reshape(N,2,128);size=np.linalg.norm(b0,axis=2,keepdims=True)
        v=unit0(b0);score=[];dist=[]
        for i in range(0,N,20):
            sl=slice(i,i+20)
            u=(size[sl,None]*v[idx[sl]]-b0[sl,None]).reshape(20,170,256)
            score.append(-((u@A[sl].transpose(0,2,1))**2).sum(-1));dist.append(-(u*u).sum(-1))
        out[k]=np.vstack(score);out[k+'D']=np.vstack(dist)
        log(k,j+2,5)
    return out
@threadpool_limits.wrap(limits=4)
def run(q,s):
    save99(D,q,PAR);np.savez(D/'all.npz',**matrices(q,cpu_log(D)))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    idx=gallery.gallery();r=np.arange(N);rows=testrows(q)
    keys=np.array([rows[i&~4]['gold'] for i in r])
    same=keys[idx]==keys[:,None];alt=(idx==(r^1)[:,None]);vs=(idx==(r^3)[:,None])
    need((alt.sum(1)==1).all() and (vs.sum(1)==1).all() and same[alt|vs].all(),'gallery alignment')
    scores=dict(np.load(D/'all.npz'));reps={};out=[];tab=[]
    for k,x in scores.items():
        need(x.shape==(N,170) and np.isfinite(x).all(),'complete')
        closest=np.argmax(np.where(same&~alt,x,-np.inf),1)
        margin=x[alt]-x[r,closest]
        rival=idx[r,closest]
        ok=x[alt]-np.where(alt,-np.inf,x).max(1)>1e-12
        g=x[alt]-x[vs];nested=[ok,margin>1e-12,g>1e-12]
        need((~ok|nested[1]).all() and (~nested[1]|nested[2]).all(),'nested')
        a=reps[k]={}
        for nm,c in zip(['all','same','pair'],nested):
            strict=c.reshape(2,85,8).all((0,2)).astype(float)
            b0=a[nm]=dict(strict=int(strict.sum()),avg=cluster(q,c.reshape(2,85,8).transpose(1,0,2)))
            for j,fr in enumerate(FRAMES):b0[fr]=cluster(q,one99(c,j))
        for m in ['native','tail32']:
            w=al.gap(al.truth(m));hit=.5+.5*np.sign(w)*np.sign(g)
            a[m]={}
            for j,fr in enumerate(FRAMES):
                c=lambda v:cluster(q,one99(v,j))
                ref=scores['B11'];h=.5+.5*np.sign(w)*np.sign(ref[alt]-ref[vs])
                gg=[c(hit-h),c(hit-win98(w))]
                acc=c(hit)
                a[m][fr]=dict(acc=acc,vsB11=gg[0],vsAlways=gg[1],passed=bool(acc[0]>=.60 and all(v[0]>=.05 and v[1]>0 for v in gg)))
        out.append(dict(method=k,**{p:a[p]['avg'][0] for p in ['all','same','pair']},
              **{p+'16':a[p]['strict'] for p in ['all','same','pair']},**{m+fr:a[m][fr]['acc'][0] for fr in FRAMES for m in ['native','tail32']}))
        if k in ['res23','hs23','product']:
            for i,v in enumerate(rows):
                tab.append(dict(case=k+'_'+v['case_id'],noun=v['noun'],alias=rows[i^1]['noun'],other=rows[i^3]['noun'],
                  nearestWrong=rows[rival[i]]['noun'],gold=int(keys[i]),pool=int(same[i].sum()),margin=float(margin[i]),gap=float(g[i]),
                  allWin=bool(ok[i]),sameWin=bool(nested[1][i]),pairWin=bool(nested[2][i])))
    for nm,allowed in [('same',same),('all',np.ones_like(same))]:
        def good(k):
            x=scores[k]
            return (x[alt]-np.where(allowed&~alt,x,-np.inf).max(1)>1e-12).reshape(2,85,8).all((0,2)).astype(float)
        gains={k:cluster(q,good('res23')-good(k)) for k in ['lex','hs23','product']}
        reps['res23'][nm].update(gains=gains,passed=bool(good('res23').mean()>=.50 and all(v[0]>=.05 and v[1]>0 for v in gains.values())))
    log('summary',1,1)
    return reps,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
