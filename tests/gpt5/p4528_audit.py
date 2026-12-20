"""Local P4528 consistency checks by direct comparisons, permutations and products."""
import itertools
import p4524_base
from p4528_base import *
from p4528_coordinate import J28
from p4528_third import U28

def audit28():
    print(parent.now(),'lineage',flush=True)
    q=prior28()
    roots=[F28,D28,A28,P28,N28,T28,C28,J28,U28]
    stages={r.name:check28(r)for r in roots}
    for r in roots:
        p=read(r/'offline_plan.json')
        need(p['snapshot']==q['snapshot'] and p['design']==q['design'] and
             all(stages[k]==v for k,v in p['inputs'].items()),'lineage '+r.name)
    F=panel28(F28);C=F['centered'];S=C.sum(0);N=F['norms'];R=F['rms']
    V=C[0].copy()
    for k,o in itertools.product(range(5),range(2)):
        V[o]+=C[k+1,o]/(N[k,:,0,o,None]/R[k,0,o])/(N[k,None,:,1,1-o]/R[k,1,1-o])
    E=panel28(E27);G=panel28(N28);D=panel28(D28);H=panel28(A28)
    for X,r in [(S,E['combined_rank']),(V,G['full_candidate'])]:
        for o,d in itertools.product(range(2),repeat=2):
            scores=(X[o].T if d else X[o]).copy()
            val=scores.diagonal().copy();np.fill_diagonal(scores,-np.inf)
            need(np.array_equal(1+(scores>=val[:,None]-1.e-7).sum(1),r[o,:,d]),'rank')
    counts={};err=0.
    for tag,ii,ext in cohorts28():
        h=np.zeros((len(ii),len(ext)),bool);eligible=np.ones(len(ii),bool)
        for o,d in itertools.product(range(2),repeat=2):
            A=S[o].T if d else S[o]
            cross=A[np.ix_(ii,ext)]>=A[ii,ii,None]-1.e-7
            h|=cross
            eligible&=(A[np.ix_(ii,ii)]>=A[ii,ii,None]-1.e-7).sum(1)==1
            need(np.array_equal(D[tag+'_bad'][:,2*o+d],cross),'threat')
        need(np.array_equal(eligible,D[tag+'_base']),'base')
        harm=h[eligible].sum(1);lost=eligible&h.any(1)
        need(np.array_equal(lost,D[tag+'_lost']),'lost')
        counts[tag]=[len(harm),int(lost.sum()),int(harm.sum())]
        for v in readcsv16(D28,'pairs.csv'):
            if v['panel']!=tag:continue
            n=int(v['added'])
            alive=sum(np.prod(1-n/(len(ext)-np.arange(a))) for a in harm)
            err=max(err,float(abs(alive-float(v['expected']))))
    need(err<1.e-10 and counts['A']==[74,20,41],'survival')
    T=panel28(T28);u=T['primary'];i=T['subjects'][u];o=T['order'][u];d=T['side'][u];j=T['new'][u]
    block=C[1:,o,i,i]-C[1:,o,np.where(d,j,i),np.where(d,i,j)]
    L=T['trajectory'];ce=float(abs(T['coords'].sum(-1)-block).max())
    le=float(abs((L[...,1]+L[...,2]).cumsum(0)-L[...,0]).max())
    need(ce<1.e-10 and le<1.e-10,'trace')
    print(parent.now(),'ranks, survival and trajectory',flush=True)
    hits=H['full_hits'].astype(int);attr=np.zeros((6,1776))
    for perm in itertools.permutations(range(6)):
        ix=0
        for j in perm:
            t=ix+2**j;attr[j]+=hits[t]-hits[ix];ix=t
    se=float(abs(attr/720-H['full_phi']).max())
    need(se<1.e-10,'Shapley')
    X=panel28(C28);Z=X['directions'];Q=X['bases'][0]
    ze=float(abs(Z-Z@Q@Q.T).max());need(ze<1.e-9,'span')
    J=panel28(J28)
    changes={k:int((J['originalGroups'].argmax(1)!=J[k].argmax(1)).sum())for k in ('fixedDenominator','repeatNorm')}
    need(changes=={'fixedDenominator':0,'repeatNorm':13},'denominator')
    U=panel28(U28);who=U['who'];others=np.setdiff1d(np.arange(1776),who)
    report=book(N28);joint={};alias={}
    for key in ('candidate','reference','chars','lexical'):
        before=G['full_'+key];after=U[key]
        need(np.array_equal(before[:,others,0],after[:,others,0]),'unchanged scientific queries')
        old=(before==1).all((0,2));new=(after==1).all((0,2))
        alias[key]=[int(old[who].sum()),int(new[who].sum()),int((old&new)[who].sum())]
        need(alias[key]==[book(U28)['results'][key][k]for k in ('earlier','later','both')],'third')
        joint[key]={}
        for label,v in report['pairs'].items():
            pairs=E['pairs'][E[label]]
            count=sum(bool(old[a] and old[b] and E['correct'][a] and E['correct'][b])for a,b in pairs)
            need(count==v[key]['pairs'],'pair');joint[key][label]=count
    data=dict(phase=4528,receipt=None,scope=MODE15,parent=H27,stages=stages,snapshot=q['snapshot']['model_snapshot'],
        code={k.name:file_sha(k)for k in sorted(HERE.glob('p4528_*.py'))},
        checks=dict(counts=counts,survivalError=err,coordinateError=ce,telescopeError=le,shapleyError=se,
                    spanError=ze,changed=changes,joint=joint,alias=alias),
        limit='One host, previously seen material. External retrieval, no identity or edit gate passed. No center, new forward pass, new lockbox, or weight intervention.')
    path=R28/'audit.json';emit28(path,data);print(parent.now(),file_sha(path),data['checks'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit28()
