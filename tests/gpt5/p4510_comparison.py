"""Follow-up report for matched dose and response-weighted candidates."""
from p4510_matched import *
from p4510_scores import run_stage,score0,eq
MB=BASE10/'comparison'
def topb(q):
    raw=np.load(DB/'scores.npz');names=q['design']['colors']
    m=['native','tail32']
    z=np.stack([raw[k][:,:,:11].argmax(-1) for k in m])
    same=(z[0,:,:2]==z[1,:,:2]).all(-1)
    changes=same&(z[0,:,0]!=z[0,:,1]);same_top=same&~changes
    flower=np.arange(N)%8<4
    ok=jt.rowsets(q)[np.arange(N)%680//8]&flower
    need(ok.sum()==168,'reference subset')
    report=dict(events=int(changes.sum()),flower=int((changes&flower).sum()),stable=int((changes&ok).sum()),
        agree=int(same.sum()),same=int(same_top.sum()),effects={})
    for k in range(2,32,2):
        copy=(z[:,:,k]==z[:,:,1]).all(0);restore=(z[:,:,k+1]==z[:,:,0]).all(0)
        both=copy&restore&changes
        report['effects'][NAMESB[k][:-5]]=dict(copy=int((copy&changes).sum()),restore=int((restore&changes).sum()),both=int(both.sum()),
            flower=int((both&flower).sum()),stable=int((both&ok).sum()),extraBoth=int(((~copy|~restore)&same_top).sum()),
            stableTop=[int((ok&(v[:,k]!=v[:,0])).sum()) for v in z],
            stableRestore=[int((ok&(v[:,k+1]!=v[:,1])).sum()) for v in z],
            newStable=int((ok&same_top&(~copy|~restore)).sum()))
    rows=[]
    for i,r in enumerate(testrows(q)):
        color=r['gold']
        rows.append(dict(case=r['case_id'],noun=r['noun'],stable=bool(ok[i]),event=bool(changes[i]),
            reference='' if color is None else names[color],
            **{mode+str(j):names[int(z[h,i,j])] for h,mode in enumerate(m) for j in range(32)}))
    return report,rows

def aliasb(q,log):
    ff=fam(q);ok=jt.rowsets(q);out={};overlap={};methods=['static','weighted','energy']
    selected={l:np.load(DB/f'ids{l}.npy') for l in (31,32,33)}
    for l,z in selected.items():
        overlap[str(l)]={}
        for j,key in enumerate(methods):
            distinct,counts=np.unique(z[::8,j][:85].ravel(),return_counts=True)
            common=distinct[counts==85]
            overlap[str(l)][key]=dict(union=len(distinct),all=len(common),ids=common.tolist(),
              overlapStatic=float(np.mean([len(set(x)&set(y)) for x,y in zip(z[:680:8,0],z[:680:8,j])])))
    X=[f64(np.load(D10/f'z{l}.npy',mmap_mode='r')[:,0]) for l in selected]
    source=lines(identity.D)
    for j,key in enumerate(methods):
        acc={g+'_'+name:np.empty((85,4)) for g in FRAMES for name in ('flower','difference')}
        for fam0 in np.unique(ff):
            member=ff==fam0;idx=np.flatnonzero(member)[0]*8
            # Apply one held family's feature set to all rows including the reference mean.
            feature=np.column_stack([a[:,sel[idx,j]] for a,sel in zip(X,selected.values())]).astype(float)
            feature/=np.linalg.norm(feature,axis=1)[:,None]
            f=feature.reshape(2,85,2,2,2,-1)
            mean=f[:,~member].mean((1,3),keepdims=True)
            g=f[:,member]-mean
            for frame,p in zip(FRAMES,g):
                for name,x in [('flower',p[:,0]),('difference',p[:,0]-p[:,1])]:
                    w=x.reshape(len(p),4,-1)
                    w/=np.linalg.norm(w,axis=2)[:,:,None]
                    margin=(w*(w[:,np.arange(4)^1]-w[:,np.arange(4)^3])).sum(2)
                    acc[frame+'_'+name][member]=np.where(abs(margin)<=1e-9,.5,(margin>0).astype(float))
        for name,p in acc.items():
            old=[v for v in source if v['case'].startswith(name+'_')]
            def base(k):
                a=np.array([v[k] for v in old])
                return (np.where(abs(a)<=1e-9,0.,np.sign(a))*.5+.5).reshape(85,4)
            s=identity.summary(q,p,{k:base(k) for k in ('E27','spelling','embedding')},ok)
            if key=='static':
                ref=read(BASE10/'aliases'/'local'/'conclusion.json')[name+'_joint']['k128']
                need(s['strict']==ref['strict'] and s['individual']==ref['individual'],'alias replay')
            out.setdefault(name,{})[key]=s
        log(key,j+1,7)
    return out,overlap
def scoreb(q,log):
    verifyb(protocol10()[0])
    data=np.load(DB/'detail.npz');top,table=topb(q)
    aliases,overlap=aliasb(q,log)
    report={};tab=[]
    for h,(mode,panel) in enumerate(data07(DB)):
        dose=np.stack([data[mode+'_dose'+str(k)].astype(float) for k in (31,32,33,34)],2)
        for j,fr in enumerate(FRAMES):
            d=one99(dose,j);avg=d.mean(0)
            early=np.sqrt(avg[:,:3].sum(1));late=np.sqrt(avg[:,3])
            resid=np.sqrt(one99(data[mode+'_residual'],j).astype(float).mean(0))
            for kind in ('single','double'):
                def view(y):return segment(y,j,kind)
                for a,way in enumerate(('copy','restore')):
                    tag='_'.join([mode,fr,kind,way]);r=report[tag]={}
                    def add(name,target,y,c,ratio=1.,support=1.,rule='report',post=1.):
                        s=fit01(q,target,y,c)
                        eq(score0(target,y),s['R'][0]);eq(score0(target,c),s['simple'][0])
                        passed=rule!='report' and s['R'][0]>.1 and s['gain'][0]>=.05 and s['gain'][1]>0
                        if rule=='matched':passed=passed and .95<=ratio<=1.05 and support>=.95
                        s.update(rule=rule,passed=bool(passed),dose=float(ratio),support=float(support),post=float(post))
                        r[name]=s
                        tab.append(dict(panel=tag,test=name,R=s['R'][0],lo=s['R'][1],hi=s['R'][2],
                            ctrl=s['simple'][0],gain=s['gain'][0],lower=s['gain'][1],dose=ratio,support=support,
                            afterResidual=post,rule=rule,passed=s['passed']))
                    for space,z in [('ten',panel['ten']),('eleven',panel['eleven']),('up',data[mode+'_up'].astype(float)),('product',data[mode+'_product'].astype(float))]:
                        x=[view(z[:,i]) for i in range(32)]
                        def eff(i):return x[i+a]-x[a]
                        k=space+'_';full=eff(2);target=x[1-a]-x[a]
                        for i in [4,8,10]:
                            add(k+'weighted_'+NAMESB[i][:-5],full,eff(6),eff(i),early[6+a]/early[i+a],rule='matched' if i==10 else 'count')
                        add(k+'weighted_T',target,eff(6),0*target,early[6+a]/early[2+a])
                        if space in ['up','product']:continue
                        for i,term in [(12,'up'),(14,'gate')]:
                            add(k+'hold_'+term,eff(6),eff(i),0*target)
                            add(k+'through_'+term,eff(6),eff(6)-eff(i),0*target)
                        for i,b0 in [(30,28),(30,26),(22,24)]:
                            common=(d[:,i+a,3]>0)&(d[:,b0+a,3]>0)
                            add(k+NAMESB[i][:-5]+'_'+NAMESB[b0][:-5],eff(16),eff(i),eff(b0),
                              late[i+a]/late[b0+a],common.mean(),'matched' if i==30 else 'report',resid[i+a]/resid[b0+a])
            log(mode+' '+fr,4+2*h+j,7)
    return dict(effects=report,top=top,aliases=aliases,overlap=overlap,matched=file_sha(DB/'index.json'),
                reference=file_sha(BASE10/'aliases'/'local'/'index.json')),table,tab
if __name__=='__main__':run_stage(MB,scoreb)
