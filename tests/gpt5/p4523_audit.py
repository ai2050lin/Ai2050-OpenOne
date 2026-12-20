"""Same-machine arithmetic audit with direct pair equations and extended protection checks."""
from p4523_alias import *
import hashlib
RECEIPTS=[D23,F23,R23,A23,AUX23,AL23]

def check23():
    q=verify_parent23()
    stages={k.name:index23(k) for k in RECEIPTS}
    for r in RECEIPTS:
        plan=read(r/'offline_plan.json')
        need(plan['snapshot']==q['snapshot'] and plan['design']==q['design'] and all(stages[k]==v for k,v in plan['inputs'].items()),'lineage')
    previous={}
    for label in ('discovery','alias'):
        d=ROOT23/label/'local'
        need(read(d/'index.json')['state']=='failed' and read(d/'index.json')['files']==src.inventory(d),'prior failures')
        previous[label]=[file_sha(d.parent/'offline_plan.json'),file_sha(d/'index.json')]
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,panel=data23(q)
    G=np.load(D23/'local/panel.npz');M=np.load(F23/'local/panel.npz')
    A=np.load(AL23/'local/panel.npz');B=np.load(AUX23/'local/panel.npz');U=np.load(A23/'local/panel.npz')
    risk=np.load(R23/'local/panel.npz');summary={}
    # Use each unordered pair as a row instead of centering per species.
    groups=bygen17(m,tr);D=[]
    for key,g in groups:
        for i,j in itertools.combinations(g,2):
            v=np.zeros(len(tr));v[tr.index(i)]=1;v[tr.index(j)]=-1
            D.append(v/np.sqrt(len(g)*(len(g)-1)))
    D=np.stack(D);need(len(D)==654,'pair count')
    scores=join16(m)
    for a,s in enumerate(SOURCES):
        tag=s+'_'+SOURCES[1-a];t=book(D23)['chosen'][s]['candidate']
        if t=='mixed':K=G[s+'_mixed']
        elif t=='nameTimesHead':
            Z=np.eye(616);Z[:,tr]-=1/len(tr)
            transform=lambda name:Z@G[s+'_'+name]@Z.T
            K=transform('hs12')*transform('heads')
        else:raise RuntimeError('frozen selection changed')
        k=D@K[np.ix_(tr,tr)]@D.T
        scale=np.trace(k)/len(groups)
        y=zero16(scores[f[:,1-a][:,[0,2,3]],:11].astype(float))
        P=K[np.ix_(te,tr)]@D.T@np.linalg.solve(k+scale*np.eye(len(k)),D@y[tr].mean(1))
        err=float(abs(P-M[tag][:,:,book(F23)['order'].index(t)]).max())
        need(err<1.e-8,'kernel')
        residual=[]
        for _,g in bygen17(m,te):
            vals=[]
            for i,j in itertools.combinations(g,2):
                dx=P[te.index(i)]-P[te.index(j)]
                y0=y[i]-y[j];vals.append([np.sum((y0-dx)**2),np.sum(y0*y0)])
            residual.append(np.mean(vals,0))
        loss,total=np.mean(residual,0);R=float(1-loss/total)
        need(abs(R-book(F23)['report'][tag]['result']['R'])<1.e-9,'R')
        summary[tag]=dict(maxPredictionError=err,R=R)
    print(parent.now(),'pair-space forecast',summary,flush=True)
    sel=np.arange(64);newrows={}
    checks={}
    for label,l,pos in [('name12',12,0),('answer34',34,3)]:
        hidden=join16(m,l)
        orig=old23(qs,l)
        held=unit23(B17(hidden[f[tr][:,:,[2,3,4]],pos]).astype(float))
        if pos==0:
            orig=unit23(B17(po.load15(qs,l).reshape(-1,2,2,4,5120)[:,:,:,0]).astype(float))
        W=B[label+'_W'];newrows[label]=(W@held.reshape(-1,5120).T).reshape(64,len(tr),6)
        # First place requires a unique maximum on every question, not just a mean.
        alt=A['syn_'+label]
        correct=(alt.argmax(0)==A['owner'][:,None])&(np.max(alt,0)-np.partition(alt,-2,axis=0)[-2]>1e-7)
        n=int(correct.all(1).sum())
        row=next(x for x in readcsv16(AL23,'pairs.csv')if x['bank']=='453' and x['method']==label and x['test']=='all')
        need(n==int(row['allFirst']),'aliases')
        checks[label]=dict(synonymous=n)
        for b,word in enumerate(SOURCES):
            V=A[word+label];v=V[:,:,:,1-b]
            top=(v.argmax(0)==sel[:,None])&(np.max(v,0)-np.partition(v,-2,axis=0)[-2]>1e-7)
            correct=int(top.all(1).sum())
            row=next(x for x in readcsv16(AL23,'pairs.csv')if x['bank']=='64' and x['method']==label and x['fit']==word and x['test']==SOURCES[1-b])
            need(correct==int(row['allFirst']),'rank')
            checks[label][word]=correct
        if pos==3:
            W=panel['34_dualWeights']
            train=hidden[f[tr][:,:,[2,3,4]],3]
            X=unit23(B17(train).astype(float))
            shift=np.empty((64,3,2))
            for j in range(3):
                for k in range(2):
                    shift[:,j,k]=W@(X[:,k,j].mean(0)-orig[lookup[tr],:,k].mean((0,1)))
            val=W@orig[lookup[te]].mean(1).reshape(-1,5120).T
            p=abs(val.reshape(64,len(te),1,2)+shift[:,None]).max((2,3))
            actual=abs(panel['34_dual'][:,64:]).max((2,3))
            error=float(abs(p-risk['34_dual_prediction'][:,:,2]).max());need(error<1.e-10,'forecast shift')
            rank=1+(p>p[sel,actual.argmax(1)][:,None]).sum(1)
            summary['risk']=dict(error=error,mae=float(abs(p-actual).mean()),top10=int((rank<=10).sum()),top1=int((rank==1).sum()),miss=int(((p<=.1)&(actual>.1)).sum()))
    print(parent.now(),'rank and calibration',checks,flush=True)
    newrows['product']=newrows['name12']*newrows['answer34']
    # Recheck external address with all three extra layouts on the 163 training backgrounds as well.
    expanded={};pairs=U['pairs'][U['stable']];ii,jj=pairs.T
    for label,values in newrows.items():
        leak=np.maximum(B[label+'_other'],np.abs(values).max((1,2)))
        signed=np.maximum(B[label+'_max'],values.max((1,2)))
        target=B[label+'_target'];good=(target>=.5)&(leak<=.1)
        seen=target>signed+1e-7
        expanded[label]=dict(single=int(good.sum()),pairs=int((good[ii]&good[jj]).sum()),rank=int(seen.sum()),
          names=[items[ids[i]]['taxon']for i in sel[good]],
          example={items[ids[i]]['taxon']:[float(target[i]),float(leak[i])]for i in sel if items[ids[i]]['taxon'] in ('Stellaria alsine','Stellaria nitens')})
    result=dict(phase=4523,scope=MODE15,receipt=None,stages=stages,parent=P21HASH,failures=previous,
        code={k.name:file_sha(k)for k in sorted(HERE.glob('p4523_*.py'))},checks=summary,alias=checks,extended=expanded,
        limitation='Same machine only. External readout diagnostic, not an intervention. Final extended numbers also include 163 background species on 6 additional questions per species. Do not use the single-name protection columns from alias_fixed as a full protection test: they restrict the other 63 to PN. Main protection uses dual fits.')
    path=ROOT23/'audit.json'
    if not path.exists():save(path,result)
    need(read(path)==result,'audit')
    print(parent.now(),file_sha(path),expanded,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3):check23()
