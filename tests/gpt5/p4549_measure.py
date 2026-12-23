"""Targets and counterfactuals separated. No labels enter interventions or ranking."""
import p4549_base
from p4549_rank import *
from p4549_test import ARMS
from p4549_solo import sets49,score49,group49,summary49,meta49
def selection(x,heads):
    l,h,s=np.array(heads).T
    g=x[:,l,h,s,:].reshape(-1,2,2,2,8,2).astype(float)
    odds=g[...,0];mass=g[...,1]
    net=mass*np.tanh(odds*.5)
    return odds.mean(-1),net.mean(-1),mass.mean(-1),signed(odds)
def classify(x):
    return np.where((x==x.max(-1,keepdims=True)).sum(-1)==1,x.argmax(-1),-1)
def kinds(mat):
    for tag,mask in sets49(mat).items():
        if mask.any():
            t=np.flatnonzero(mask);batch=[mat[j]for j in t]
            yield dict(group=tag,**meta49(batch)),t,group49(batch)
def slot_stats(panel,x,mat,fr,out,raw,individual):
    methods={k:selection(x,h) for k,h in fr.items()}
    sgn=np.array([[1,-1],[-1,1]])
    for k in ['early','ctrl','late','lateCtrl']:
        odds,net,mass,site=methods[k];L=signed(odds);M=signed(net)
        ctrl='ctrl'if k in ('early','ctrl')else 'lateCtrl'
        baseline=score49(signed(methods[ctrl][0]))
        raw[panel+k]=np.stack([L,M],-1)
        for base,j,agg in kinds(mat):
            for r in [0,1]:
                a=score49(L[j,r]);b=score49(M[j,r])
                tl=score49(odds[j,r]*sgn)
                row=dict(panel=panel,model=k,reg=r,**base)
                val=dict(rate=a,vsCtrl=a-baseline[j,r],massRate=b,odds=L[j,r],shift=M[j,r],total=mass[j,r].mean((1,2)),
                      other=(a==1)&(L[j,1-r]>0),perCue=tl.mean((1,2)),four=(tl==1).all((1,2)),
                      cue1=(tl[:,:,0]==1).all(1),cue2=(tl[:,:,1]==1).all(1),bothOrder=((odds[j,r,:,0]-odds[j,r,:,1])*[1,-1]>0).all(1))
                out.append(summary49(row,agg,val))
                if panel=='test' and k in ('early','late')and base['group']in ('all','same'):
                    for rank,(l,h,s)in enumerate(fr[k]):
                        z=site[j,r,rank]
                        individual.append(summary49(dict(**row,rank=rank,b=l,h=h,site=s),agg,dict(rate=score49(z),odds=z)))
def references(x,z):
    idx=np.broadcast_to(z[:,None,None,:],x.shape[:-1])
    return np.take_along_axis(x,idx[...,None],-1)[...,0]
def behavior(d,mat,field,store):
    n=len(mat);v=field['score'][:n*8].astype(float).reshape(n,2,2,2,15)
    y=v[...,:11];gold=np.array([r['gold']for r in mat])
    top=classify(y);ok=top==gold[:,None,None,:]
    fp=field['read'][:n*8].reshape(y.shape)
    choices=read(D/'discover/offline_plan.json')['choices']
    full=np.full(top.shape,-1)
    for k,c in enumerate(choices):full[np.isin(v[...,11],c)&(v[...,13]>v[...,14])]=k
    ids=np.array([r['ids'] for r in mat])
    q=meta()[2];u=q['U'];one=np.load(source(4534,'behavior','panel.npz'))['obs']
    require(np.array_equal(u[np.array([r['subj']for r in mat])],ids),'ids')
    base=classify(one[np.array([r['subj']for r in mat])][...,:11])
    single=(base==gold[:,:,None,None])
    rows=[]
    for tag,j,agg in kinds(mat):
        for r in [0,1]:
            valid=single[j,:,1-r].all((1,2))
            a=ok[j,r]
            gap=(references(y[j],gold[j])-references(y[j],gold[j,::-1]))[:,r]
            rate=(full[j,r]==gold[j,None,:])
            require(rate.shape==a.shape and rate.size==len(j)*4,'full token shape')
            row=dict(**tag,reg=r,correct=int(a.sum()),count=a.size,both=int(a.all((1,2)).sum()),fullCorrect=int(rate.sum()),fullBoth=int(rate.all((1,2)).sum()),singleBoth=int(valid.sum()),amongValid=int(a[valid].all((1,2)).sum()),bothNames=int(ok[j].all((1,2,3)).sum()),readDisagree=int((classify(fp[j,r])!=top[j,r]).sum()))
            rows.append(summary49(row,agg,dict(rate=a.mean((1,2)),margin=gap.mean((1,2)),strict=(gap>0).all((1,2)),near=a[:,[0,1],[1,0]].mean(1),far=a[:,[0,1],[0,1]].mean(1))))
    check41(d,'behavior.csv',rows,store)
    return top,single
def intervention(d,z,mat,keep,store):
    n=len(keep);a=len(ARMS);batch=[mat[j]for j in keep]
    gold=np.array([r['gold']for r in batch])
    dose=z['dose'].astype(float).reshape(n,2,2,2,a-1,8,4)
    require(np.array_equal(z['keep'],keep)and np.isfinite(dose).all()and not dose[:,:,:,:,5,:,3].any(),'arms')
    output=[]
    for name,source0,source1 in [('native','causal','score'),('read','causalRead','read')]:
        y=z[source0][:,:,:11].astype(float).reshape(n,2,2,2,a,11)
        orig=z[source1][:,:11].reshape(-1,2,2,2,11)[keep]
        # Matrix batching may change BF16 or FP32 last rounding. Record the observed drift.
        discrepancy=np.abs(y[...,0,:]-orig)
        require(np.max(discrepancy)<(1e-6 if name=='native'else .0001),'readout drift '+str(discrepancy.max()))
        require(np.array_equal(y[...,0,:],y[...,6,:]),'undo readout')
        print(name,'max drift',discrepancy.max())
        y=center(y)
        for tag,j,agg in kinds(batch):
            if tag['group']not in ('same','different'):continue
            for r in [0,1]:
                v=y[j,r];c=classify(v);g=gold[j]
                ok=c==g[:,None,:,None]
                gpair=(g[:,0]!=g[:,1])
                u=v[:,:,0]-v[:,:,1]
                p=np.arange(len(j))
                # mean over mirrored orders, both query directions with fixed signed reference.
                margin=(u[p,:,:,g[:,0]]-u[p,:,:,g[:,1]]).mean(1)/2
                e=sq(u[:,:,0]).mean(1)
                delta=u[:,:,:1]-u
                inner=(delta*u[:,:,:1]).sum(-1).mean(1)
                idle=ok[:,:,:,0];paired=idle.all((1,2))
                for k,key in enumerate(ARMS):
                    local=ok[:,:,:,k];loss=idle&~local
                    row=dict(mode=name,arm=key,reg=r,**tag,correct=int(local.sum()),valid=int(idle.sum()),lost=int(loss.sum()),flips=int((c[:,:,:,k]!=c[:,:,:,0]).sum()),bothBefore=int(paired.sum()),bothLost=int((paired&loss.any((1,2))).sum()))
                    vals=dict(drop=margin[:,0]-margin[:,k],beyond=margin[:,4]-margin[:,k],margin=margin[:,k])
                    if k:
                        pre=dose[j,r,:,:,k-1]
                        vals['dose']=sq(pre[...,3]).mean((1,2))**.5
                        vals['mass']=pre[...,:2].sum(-1).mean((1,2,3))
                    else:vals.update(dose=np.zeros(len(j)),mass=np.zeros(len(j)))
                    summary49(row,agg,vals)
                    ratios(row,agg,removed=(inner[:,k],e),vsCtrl=(inner[:,k]-inner[:,4],e),change=(sq(delta[:,:,k]).mean(1),e))
                    output.append(row)
    check41(d,'causal.csv',output,store)
def run(d,store):
    data=cases()['eval'];items=data['items'];n=len(items)
    z=np.load(D/'test/local/field.npz')
    x=z['heads'];fr=read(D/'freeze/local/freeze.json')['heads']
    rows=[];raw={};single=[]
    slot_stats('test',x[:n*8],items,fr,rows,raw,single)
    slot_stats('repeat',x[n*8:],[items[j]for j in data['rep']],fr,rows,raw,single)
    top,base=behavior(d,items,z,store)
    intervention(d,z,items,data['keep'],store)
    check41(d,'selection.csv',rows,store);check41(d,'heads.csv',single,store)
    pack(d,'byPair.npz',dict(**raw,top=top,base=base),store)
    diag=[]
    for i,c in enumerate(items):
        if 'widefruit sedge'in c['names'][0] or 'widefruit sedge'in c['names'][1] or i==0:
            for r in [0,1]:
                v=selection(x[8*i:8*i+8],fr['early'])[0][0,r]
                diag.append(dict(i=i,pair=' | '.join(c['code']),register=r,odds=v.tolist(),assignment=raw['testearly'][i,r,0],top=top[i,r].tolist(),gold=c['gold']))
    if store:save(d/'cases.json',diag)
    else:require(read(d/'cases.json')==diag,'example')
    print(len(rows),len(single),len(diag))
if __name__=='__main__':
    desc=dict(SPEC49,summary='Signed average log mass over 8 heads primary. D>0 for balanced assignment, tie .5. Compare conditional share and full unadjusted four slots. Predefined selection controls. Natural contrast Δ=11-dim target A minus B scores per order, drop in reference margins and projection removed (sum of dot(Δ-cleaned,Δ) / clean energy). Same-color harm. Per-register rates by list type. No behavioral filtering.')
    calc(protocol('scored',desc,['test','native','rank','solo','measure'],['roster','discover','freeze','test']),run)
