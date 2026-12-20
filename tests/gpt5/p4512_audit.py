"""Offline integrity + second implementation of contrasts and bootstrap draws."""
from p4512_limits import *
def verify_all():
    q=check12();f=valid12();j=checkjoint(q)
    need(f['anchors']==anchors()==j['anchors']==anchors(JD),'anchors')
    ordered=[R12,EF12,HT12,JR,SR,LR]
    stages={r.name:file_sha(r/'local'/'index.json') for r in ordered}
    for root in [EF12,HT12,SR,LR]:
        p=read(root/'offline_plan.json')
        need(from12(root)==stages[root.name] and p['source']==stages['field'],'input')
        if root in [LR,SR]:need(p['spec']['input']==stages['joint'],'source')
    heads=read(HT12/'local'/'conclusion.json')
    for l in [25,26]:
        src0=np.load(D12/f'b{l}.npz');ex=np.load(JD/f'b{l}.npz')
        need(np.array_equal(src0['Wo'],ex['Wo']),'weights')
        for g in range(85):
            for i,k in enumerate(['out1','out2','out5','raw5','shift5']):
                ref=heads[str(l)]['selected'][k if i<4 else 'out5'][g]
                v=np.isin(np.arange(40),ref);v=np.roll(v,5) if i==4 else v
                need((ex['heads'][g::85,i]==v).all(),'selection')
            for p in [45,58]:
                s=masks12(l,g,p,{k:ex['heads'][:,a] for a,k in enumerate(['out1','out2','out5','raw5','shift5'])})
                need(not s[:,:,:,:p].any() and not s[:,:,:,63].any() and np.all(s[4:24:2,:,:,p:63]!=s[5:24:2,:,:,p:63]),'complements')
                need((s[18,0,:,p]==ex['heads'][g,2]).all() and s[18].sum()==2*5*(63-p),'five')
    ids=np.load(T11/'donors.npy')
    need(np.array_equal(ids,np.arange(N)[:,None]^np.array([0,2,4,6])),'donors')
    count=draws=0
    results=[read(r/'local'/'conclusion.json')['panels'] for r in [EF12,SR]]
    for d,report in zip([D12,JD],results):
        scores=np.load(d/'scores.npz');units=np.load(d/'units.npz')
        for mode in ['native','tail32']:
            for space,val in [('ten',color(scores[mode])),('eleven',center(scores[mode])),
                              ('trio',units[mode][...,:3].astype(float)),('unit9998',units[mode][...,3:].astype(float))]:
                for frame,fr in enumerate(FRAMES):
                    for p,part in enumerate(['flower','fruit']):
                        def diff(k):
                            row=frame*680+np.arange(85)[:,None]*8+4*k+np.arange(4)
                            a=2*(k^p)
                            return val[row,:,a+1]-val[row,:,a]
                        total=diff(1)[:,:,0]-diff(0)[:,:,0]
                        for k,order in enumerate(['first','last']):
                            w=diff(k);tag='_'.join([mode,fr,part,order,space])
                            def check(rec,t,x,c,sample=False):
                                nonlocal count,draws
                                eq(score0(t,x),rec['R'][0]);eq(score0(t,c),rec['simple'][0])
                                eq(float((x*t).sum()/(t*t).sum()),rec['signed'][0])
                                eq(score0(t,x)-score0(t,c),rec['gain'][0]);count+=1
                                if sample:
                                    ref=fit01(q,t,x,c)
                                    for name in ['R','simple','signed','gain']:eq(rec[name],ref[name])
                                    draws+=1
                            if d==D12:
                                for l in [25,26]:
                                    v=report[tag+'_'+str(l)];s=l-24;t=w[:,:,s+1]-w[:,:,s]
                                    u={a:w[:,:,ARMS12.index(str(l)+'_'+a)]-w[:,:,s] for a in VAR}
                                    for a,b0 in [('V','K'),('PV','SV'),('PKV','SKV'),('A','M')]:
                                        check(v[a],t,u[a],u[b0],space=='ten' and a in ('PV','A'))
                                        check(v[b0],t,u[b0],u[a])
                                    check(v['G36'],u['PV'],u['G36'],u['others'],space=='ten')
                                    check(v['G36_full'],t,u['G36'],u['others'])
                                    check(v['step'],w[:,:,3]-w[:,:,1],t,w[:,:,3]-w[:,:,1]-t)
                            else:
                                z={name:w[:,:,i]-w[:,:,1] for i,name in enumerate(CONDITIONS)}
                                t=z['E27'];v=report[tag]
                                for a in SUB:
                                    check(v[a],t,z[a],z[a+'_rest'],space=='ten')
                                    check(v[a+'_rest'],t,z[a+'_rest'],z[a])
                                for i,a in enumerate(AVG[:4]):
                                    check(v[a],t,z[a],z[AVG[i+4]],space=='ten')
                                for a in ['E25','E27','out5','out2','PV','V','PV36','card','profile']:
                                    check(v['whole_'+a],total*(1-2*k),z[a]-z['free'],-z['free'])
    z=np.load(JD/'scores.npz')
    def best(k):
        y=z[k][...,:11];s=np.argsort(y,axis=-1)
        return np.where((y==np.max(y,axis=-1,keepdims=True)).sum(-1)==1,s[...,-1],-1)
    a=best('native');b0=best('tail32');o=np.where(a==b0,a,-1)
    m=(o[:,1]>=0)&(o[:,3]>=0);c=m&(o[:,1]!=o[:,3])
    for i,row in enumerate(read(LR/'local'/'conclusion.json')['top']):
        need(row['test']==CONDITIONS[i] and row['changed']==c.sum() and row['restore']==(o[:,i][c]==o[:,3][c]).sum()
             and row['preserve']==(o[:,i][m&~c]==o[:,3][m&~c]).sum(),'top')
    out=dict(phase=4512,scope=SCOPE12,prior=REF11,receipt=None,stages=stages,anchors=f['anchors'],direct=count,bootstrap=draws,
       code={r.name:file_sha(r) for r in HERE.glob('p4512_*.py')},failed_cpu={k:file_sha(BASE12/'heads_failed_json'/k) for k in ['offline_plan.json','local/output.log']},
       grid=digest(q),snapshot=q['snapshot'],status='local same-node exposed-grid checks only')
    path=BASE12/'audit.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'audit')
    print(parent.now(),count,draws,file_sha(path))
if __name__=='__main__':verify_all()
