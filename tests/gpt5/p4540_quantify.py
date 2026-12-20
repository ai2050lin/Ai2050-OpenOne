"""Quantify the secondary, direction-preserving control and bidirectional eligibility."""
from p4540_check import *
def sameDose(X,run,write):
    root=R/run;d=root/'local';plan=read(root/'offline_plan.json')
    ix=read(d/'index.json');require(ix['state']=='completed'and ix['plan']==sha(root/'offline_plan.json') and
        plan['parent']==sha(X['d']/'index.json')and plan['script']==sha(HERE/'p4540_equal.py') and
        all(sha(d/k)==h for k,h in ix['files'].items()),'input')
    trg=np.load(d/'target.npz');out=np.load(d/'output.npz')
    ids=trg['indices'];require(ids.tolist()==plan['rows'] and np.array_equal(ids,np.where(same(X))[0]),'panel')
    L=np.load(d/'scores.npy').astype(float)[...,:11]
    G=X['meta']['genus'][ids];F=X['meta']['family'][ids];m=X['meta']
    tgt=trg['target'];real=np.linalg.norm(out['actual'],axis=2)
    joint=(tgt>1.e-6)&(np.ptp(real,axis=1)<=.05*real.min(1))&(real.min(1)>0)
    dZ=out['zshift']*trg['norm']
    actual=np.linalg.norm(dZ,axis=-1)
    local=(tgt>1.e-6)&(np.ptp(actual,axis=1)<=.05*actual.min(1))&(actual.min(1)>0)
    D=np.linalg.norm((L-L.mean(-1,keepdims=True))-(L[:,0:1]-L[:,0:1].mean(-1,keepdims=True)),axis=2)
    for i,j in [(0,0),(1,1),(6,14),(7,15),(8,19),(9,20)]:
        require(np.allclose(L[:,i],X['L'][ids,j],rtol=0,atol=1.e-5),'reference '+str(i))
    ind={k:j for j,k in enumerate(ids)}
    b=np.array([ind[X['p']['donors'][i][-1]]for i in ids])
    require(np.array_equal(b[b],np.arange(len(b))),'pairing')
    az=(m['register'][ids]<2);orientation=m['subject'][ids]<m['partner'][ids]
    univ=az&orientation;rows=[];cases=[]
    sets=dict(all=az,matched=az&joint,productDose=az&local,bothMatched=az&joint&joint[b],A=az&orientation,B=az&~orientation,
        NP=az&(m['order'][ids]==0),PN=az&(m['order'][ids]==1))
    z=D[:,3]-D[:,2]-D[:,5]+D[:,4];old=D[:,7]-D[:,6]-D[:,9]+D[:,8]
    require(np.allclose(old,interaction(X)[ids],rtol=0,atol=1.e-5),'contrast')
    for k,v in sets.items():
        if not v.any():continue
        metrics=dict(alt=D[:,1]-D[:,2],peer=D[:,1]-D[:,3],blocked=D[:,3]-D[:,2],
            intact=D[:,5]-D[:,4],net=z,unscaled=old,dose=tgt,range=np.ptp(real,axis=1))
        ci=boot(np.stack(list(metrics.values()),1)[v],F[v],G[v])
        for name,values in zip(metrics,ci):
            rec=dict(group=k,metric=name,n=int(v.sum()),genera=len(set(G[v])),families=len(set(F[v])))
            rec.update(dict(zip(['mean','lo','hi','se'],values)));rows.append(rec)
    for j,i in enumerate(ids):
        cases.append(dict(row=i,qid=m['qid'][i],subject=m['code'][i],peer=m['code'][ids[b[j]]],reg=m['register'][i],
            order=m['order'][i],target=tgt[j],minDose=real[j].min(),maxDose=real[j].max(),matched=joint[j],
            correctBoth=bool(joint[j]&joint[b[j]]),net=z[j],peerNet=z[b[j]],natural=old[j]))
    def counts(mask):
        return int(mask[univ].sum()),sum(bool(mask[univ&(m['subject'][ids]==k)].all()) for k in set(m['subject'][ids][univ]))
    pos=(z>.1)&(z[b]>.1);match=joint&joint[b]
    note=dict(n=len(ids),main=int(az.sum()),physicalMatch=int(sum(az&joint)),productMatch=int(sum(az&local)),
        zero=int(sum(az&(tgt<=1.e-6))),pairs=len(set(m['subject'][ids][univ])),slices=int(univ.sum()),
        positive=list(counts(pos)),matched=list(counts(match)),positiveMatched=list(counts(pos&match)),
        method='Each count pair lists mutual successes across register/order slices and mutual successes across all 4 slices per species pair. Match uses measured BF16 down-projection RSS, max/min <=1.05 across all four interventions. Zero target removed from qualified estimates. This sensitivity does not recreate absolute pinning.',
        provenance=plan['provenance'],script=sha(Path(__file__)),parent=sha(d/'index.json'))
    dst=root/'analysis'
    if write:
        dst.mkdir();save(dst/'summary.json',note)
    else:require(note==read(dst/'summary.json'),'summary')
    for file,tab in [('cases',cases),('contrasts',rows)]:
        path=dst/(file+'.csv')
        if write:tables(path,tab)
        else:
            with path.open(encoding='utf-8-sig',newline='')as fp:
                require(list(csv.DictReader(fp))==[{k:str(v)for k,v in row.items()}for row in tab],'table')
    print(now(),run,{k:v for k,v in note.items() if isinstance(v,(list,int))})
    print([(v['group'],v['mean'],v['lo'],v['hi'])for v in rows if v['metric']=='net'])
if __name__=='__main__':
    with threadpool_limits(limits=3):sameDose(getdata('eval'),sys.argv[1],sys.argv[2]=='local')
