"""Local P4527 second implementation checks. No network and no new model inference."""
import p4524_base
from p4527_exposure import *
from p4527_origin import L27
from p4527_color import K27
def audit27():
    print(parent.now(),'integrity',flush=True)
    q=prior27();roots=[N27,G27,M27,V27,I27,Y27,W27,O27,L27,B27,E27,X27]
    stages={k.name:check27(k)for k in roots}
    for k in roots:
        p=read(k/'offline_plan.json')
        need(p['snapshot']==q['snapshot'] and p['design']==q['design'] and all(stages[r]==v for r,v in p['inputs'].items()),'lineage')
    m=bundle27('fresh');idx=np.arange(895)
    def panel(r):return np.load(r/'local/panel.npz')
    V=panel(V27);I=panel(I27);M=panel(M27);Y=panel(Y27);W=panel(W27)
    O=panel(O27);B=panel(B27);E=panel(E27)
    Z=np.load(D27/'scores.npy');tokens={n:g for g,row in enumerate(q['design']['choices'])for n in row}
    top=np.array([tokens.get(int(v[11]),-1)if v[13]>v[14]else -1 for v in Z]).reshape(-1,2,2)
    need(np.array_equal(V['top'],top) and np.array_equal(E['correct'][:895],(top==m['y'][:,None,None]).all((1,2))),'winner')
    inputs=read(D27/'questions.json')
    need(len(set(tuple(r['ids'])for r in inputs))==3580,'ids')
    need(all(v['pos'][2]==max(v['pos'][:2])+1 and v['pos'][3]==len(v['ids'])-1 and v['pos'][2]<v['pos'][3]for v in inputs),'visibility')
    print(parent.now(),'original top',flush=True)
    # Re-fit four-edge score by augmented least squares, excluding coordinates constant in paired differences.
    D=M['development'].reshape(-1,len(TAGS27));wt=np.repeat(M['weights'],2)
    X=D*np.sqrt(wt)[:,None];norm=np.linalg.norm(X,axis=0);good=norm>1.e-10
    beta=np.zeros(len(norm));U=X[:,good]
    beta[good]=np.linalg.lstsq(np.vstack([U,np.diag(norm[good]*np.sqrt(.1))]),np.r_[np.sqrt(wt),np.zeros(sum(good))],rcond=None)[0]
    gap=float(np.max(abs(beta-M['coeff'][METHODS27.index('combined')])))
    need(gap<1.e-8,'augmented ridge')
    R=O['combined_raw'];off=B['offsets'][3]
    adjusted=R-off[:,0,:,None]-off[:,1,None,:]
    diag=R.diagonal(axis1=1,axis2=2)
    # Test every distinct member pair in a conflict class using original scores, not the bound table.
    partition=O['combined_part'];ix,jx=np.where(np.triu(partition[:,None]==partition[None,:],1))
    margins=(diag[:,ix]-R[:,ix,jx])+(diag[:,jx]-R[:,jx,ix])
    need((margins.min(0)<1.e-8).all()and len(np.unique(partition))==book(O27)['report']['combined']['upper'],'bound')
    for name,base,rank in [('base',R,O['combined_raw_rank']),('fixed',adjusted,B['combined_rank'])]:
        for h,S in enumerate(base):
            for r,x in enumerate((S,S.T)):
                win=x.diagonal().copy();test=x.copy();np.fill_diagonal(test,-np.inf)
                need(np.array_equal((test>=win[:,None]-1.e-7).sum(1)+1,rank[h,:,r]),name)
    need((E['combined_rank'][:,:895]>=B['combined_rank']).all(),'competitors')
    print(parent.now(),'rank and conflicts',len(ix),flush=True)

    clean=m['masks']['clean'];pairs=m['pairs'][clean];i,j=pairs.T
    groups=groups20(m,pairs);weights=np.empty(len(i))
    for _,ix in groups:weights[ix]=1/(len(groups)*len(ix))
    z=Z[:,:11].reshape(895,2,2,11).astype(float);z-=z.mean(-1,keepdims=True)
    D=z[i]-z[j]
    C=float((weights@(D*D[:,::-1,::-1]).sum((1,2,3)))/(weights@(D*D).sum((1,2,3))))
    need(abs(C-float(next(v for v in readcsv16(V27,'pairs.csv')if v['scope']=='clean')['cross']))<1.e-11,'cross')
    report=readcsv16(Y27,'pairs.csv');err=0.
    for task in ('science_cross','alias_cross','science_same','alias_same'):
        dest=int(task.startswith('alias'))^int(task.endswith('cross'))
        true=D[:,dest,::-1];guess=Y[task][i]-Y[task][j]
        norm=weights@(true**2).sum((1,2))
        R=(weights@(guess*(2*true[...,None]-guess)).sum((1,2)))/norm
        actual=np.array([float(v['R'])for v in report if v['scope']=='clean'and v['task']==task])
        err=max(err,float(abs(actual-R).max()))
    need(err<1.e-10,'forecast')
    A=np.load(AUX23/'local/panel.npz')
    def project(l,pos,name):
        h=state27(m,l,pos).reshape(3580,-1)
        return ((A[name+'_W']@h.T)/np.linalg.norm(h,axis=1)).reshape(64,895,2,2)
    K=project(12,0,'name12');U=project(34,3,'answer34')
    maxGuard=float(abs(abs(K*U).max((2,3))-W['truth']).max())
    pred=np.load(W26/'local/panel.npz')['fit33'].reshape(64,2,2,-1)
    mix=pred[:,None,:,:,-1].copy()
    for t,l in enumerate([5,12,20,27,30,33]):
        mix=mix+project(l,3,'answer34')*pred[:,None,:,:,t]
    maxGuard=max(maxGuard,float(abs(abs(K*mix).max((2,3))-W['ridge33']).max()))
    need(maxGuard<1.e-10,'guard')
    globalHit=(E['combined_rank']==1).all((0,2))
    pairs=E['pairs'];full=E['correct']
    counts={}
    for name in ('same','different'):
        sel=pairs[E['all_'+name]]
        ni=int((full&globalHit)[sel].all(1).sum())
        row=next(x for x in readcsv16(E27,'pairs.csv')if x['method']=='combined'and x['scope']=='all'and x['relation']==name)
        need(ni==int(row['joint']),'joint')
        counts[name]=ni
    print(parent.now(),'score and guard',err,maxGuard,flush=True)
    data=dict(phase=4527,receipt=None,scope=MODE15,parent=H26,stages=stages,snapshot=q['snapshot']['model_snapshot'],
        code={k.name:file_sha(k)for k in sorted(HERE.glob('p4527_*.py'))},freshSpecies=895,exclusionSubset=int(panel(X27)['untouched'].sum()),
        checks=dict(winner=len(Z),augmentedError=gap,cross=C,forecastError=err,guardError=maxGuard,certifiedConflicts=int(len(jx)),joint=counts),
        limit='One host. Metadata roster 904, not 904 tested. Eight species reserved and one invalid span. 103 same species as historical archives, no repeat of full token IDs in screened sets. Post-hoc corrections diagnostic only. No causal evidence or parameter edit.')
    path=R27/'audit.json'
    if not path.exists():save(path,data)
    need(read(path)==data,'audit')
    print(parent.now(),file_sha(path),data['checks'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit27()
