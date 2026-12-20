"""Can the local color response identify one name among 170? Freeze selections before novel interventions."""
from p4494_base import *
import p4494_reverse as mat
ROOT=BASE/'pool';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='79c3d124b753bfe2fd6033d30f7756f6603ccb6591a030664237da3915a89cd0'
KEYS=['local','meanPart','otherState','afterO','noS','no34','signature','fixedJ','V','embed','spell']
def prior():mat.prior();checkmod(mat,PAR)
def design():
    return plan94(__file__,'pool','按颜色响应在一百七十种异名中独立找回对象',
         '用本题的颜色微分距离找最相近异名，能同时重现效应和独立定位物种。',
         '同部位和问法下列举所有另一词形。各头在 O 后等长。禁用真配对和属信息选目标。冻结每种方法的选择供后续实测。',
         'Existing 170-way pool, both directions at each wording and part separately, no mate label '
         'before scoring. Primary J ten nearest. Ties within 1e-12 fail, alphabetical for diagnostic intervention. Require per-frame all names, '
         'both parts reciprocal >=.50, beat prefix V and spelling by .10 lower>0, and both frames '
         'reciprocal >=.50. Controls fixed name input D scored through current J, centered Jacobian '
         'signature, unrelated J, mean J by part, O, ablated J, embeddings. 4000 family bootstrap seed4475 '
         'conditional on fixed gallery. Score all species and prior 42 flower-stable. CPU 900s 72MiB.',
         dict(parent=PAR,keys=KEYS),['p4494_margin.py','p4494_contrast.py','p4494_matrix.py','p4494_reverse.py'])
def gram():
    return [a.T@a for a in [f64(np.load(span.D/f'b{l}.npz')['O']) for l in HEAD]]
def normO(x,g):
    return np.sqrt(((x@g)*x).sum(-1,keepdims=True))
def normed(x,y,G):
    # x is current vector per recipient, y is all unscaled donors
    return np.concatenate([v*(normO(u,g)/normO(v,g)) for u,v,g in
             zip(np.split(x,2,-1),np.split(y,2,-1),G)],axis=-1)
def dO(x,G):
    return sum(((a@g)*a).sum(-1) for g,a in zip(G,np.split(x,2,-1)))
def gallery():
    # rows are in the two existing lexical registers. This indexes only part, register and frame.
    t=np.arange(N).reshape(2,85,2,2,2).transpose(0,2,4,1,3).reshape(2,2,2,170)
    ids=np.empty((N,170),int)
    for a,b0 in zip(t.reshape(-1,170),t[:,:,::-1].reshape(-1,170)):ids[a]=b0
    return ids
def calc(q,log):
    rows=crosscheck(q);ids=gallery()
    J={k:np.load(mat.D/(k+'.npy')).astype(float) for k in ['full','noS','no34']}
    group=np.arange(TOTAL)//4%2
    m=np.stack([J['full'][:DEV][group[:DEV]==p].mean(0) for p in range(2)])
    maps={k:a[DEV:] for k,a in J.items()}
    maps['meanPart']=m[group[DEV:]]
    maps['otherState']=maps['full'][mat.contexts(q)['unrelated']]
    sig=pair.unit((maps['full']-maps['meanPart']).reshape(N,-1))
    x=vectors(q)[:,0];fix=fixed(q).astype(float);G=gram()
    score={k:np.zeros((N,170)) for k in KEYS}
    for i in range(0,N,40):
        sl=slice(i,min(N,i+40));jj=ids[sl]
        def diff(v):return normed(v[sl,None],v[jj],G)-v[sl,None]
        p=diff(x)
        score['afterO'][sl]=dO(p,G)
        for k in ['local','meanPart','otherState','noS','no34','fixedJ']:
            z=maps['full' if k in ('local','fixedJ') else k][sl]
            score[k][sl]=(ten(applyJ(z,diff(fix) if k=='fixedJ' else p))**2).sum(2)
        score['signature'][sl]=1-np.einsum('ij,ikj->ik',sig[sl],sig[jj])
        if i%240==0:log('score',i+40,N)
    for k in ['V','embed','spell']:
        for i,a in enumerate(rivals.inputs(k)):
            for j in range(2):
                query=np.arange(i*680,(i+1)*680).reshape(85,2,2,2)[:,j].reshape(170,2)
                score[k][query[:,0]]=-a
                score[k][query[:,1]]=-a.T
    return ids,score
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
def reciprocal(h):
    return h.reshape(2,85,2,2,2).transpose(0,1,3,2,4).reshape(2,170,4).all(-1)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,N);ids,scores=calc(q,log)
    rows=crosscheck(q);f=fam(q)
    if first:np.savez(D/'scores.npz',**scores)
    saved=np.load(D/'scores.npz')
    need(all(np.allclose(v,saved[k],rtol=1e-8,atol=1e-10) for k,v in scores.items()),'gallery scores')
    # mate labels only at evaluation. Interventions consume choices, never the target index.
    pred={};hits={};joint={};ranks={};ties={}
    for k,z in scores.items():
        i=np.arange(N)
        need(np.isfinite(z).all(),'finite')
        sel=z.argmin(1)
        pred[k]=ids[i,sel]
        ties[k]=(np.abs(z-z[i,sel,None])<=1e-12).sum(1)>1
        for j0 in np.flatnonzero(ties[k]):
            choices=ids[j0,np.abs(z[j0]-z[j0,sel[j0]])<=1e-12]
            pred[k][j0]=min(choices,key=lambda c:rows[c]['noun'].casefold())
        actual=i^1
        need(np.all((ids==actual[:,None]).sum(1)==1),'mate')
        g=z[ids==actual[:,None]]
        ranks[k]=(z<=g[:,None]+1e-12).sum(1)
        hits[k]=(pred[k]==actual)&~ties[k]
        joint[k]=reciprocal(hits[k])
    if first:np.savez(D/'choices.npz',**pred)
    pick=np.load(D/'choices.npz')
    need(all(np.array_equal(v,pick[k]) for k,v in pred.items()),'choice')
    controls=['V','spell']
    stable=labelsets(q)['known42']
    r={};out=[];tab=[]
    for k in KEYS:
        arr=joint[k];stats0=r[k]={}
        for j,w in enumerate(FRAMES+['both']):
            def rate0(x):return x[j] if j<2 else x.all(0)
            ok=rate0(arr)
            gains={key:aggregate(ok.astype(float)-rate0(joint[key]),f) for key in controls}
            z=stats0[w]=dict(n=int(ok.sum()),complete=int(ok.reshape(85,2).all(1).sum()),
                    stable=int((ok&stable).sum()),rate=aggregate(ok.astype(float),f),gain=gains)
            if j<2:
                h=rowslice(j)
                z.update(top1=int(hits[k][h].sum()),top5=int((ranks[k][h]<=5).sum()),ties=int(ties[k][h].sum()))
            out.append(dict(method=k,frame=w,reciprocal=z['n'],genera=z['complete'],stable=z['stable'],
                        top1=z.get('top1','NA'),top5=z.get('top5','NA'),ties=z.get('ties','NA')))
        stats0['passed']=all(z['rate'][0]>=.5 and (w=='both' or all(g[0]>=.1 and g[1]>0 for g in z['gain'].values())) for w,z in stats0.items())
    need(r['V']['both']['n']==34,'P4490')
    for i,row in enumerate(rows):
        tab.append(dict(case=row['case_id'],noun=row['noun'],top=rows[pred['local'][i]]['noun'],
               rank=int(ranks['local'][i]),**{k:int(pred[k][i]) for k in KEYS}))
    log('done',N,N)
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
