"""P4514 same-machine audit, direct scalar indexing and full-file inventories."""
from p4514_paired import *
from p4514_predict import signals14
def review14(q):
    f=fam(q);g=grid14(q);b1,full,known=baseline14(q);check={}
    rows=csv14(MATCH)
    part=field14(29)[1].astype(float)
    z=part[:,:,0]-part[:,:,1];z=units14(z[:,:,0]-z[:,:,1]);mm=np.zeros((3,85))
    for group in np.unique(f):
        t=z[0,f!=group].reshape(-1,5120)
        left=z[:,f==group,0].reshape(-1,5120);right=z[:,f==group,1].reshape(-1,5120)
        proj=right-np.linalg.solve(np.eye(len(t))+t@t.T,t@right.T).T@t
        mm[:,f==group]=(left*proj).sum(1).reshape(3,-1)
    raw=np.array([[float(r[k]) for k in FS] for r in rows if r['case'].startswith('partDifference_cov_29_')]).T
    check['alignment']=float(abs(mm-raw).max())
    need(check['alignment']<1e-5 and np.array_equal(signs(mm),signs(raw)),'direct score')
    totals=csv14(MATCH,'pairs.csv');need(sum(r['passed']=='True' for r in totals)==0,'screen')
    ctl=read(CTRL/'local'/'conclusion.json');need(ctl['tied']['sig']==0 and not ctl['tied']['passes'],'ties')
    c=read(COL/'local'/'conclusion.json');lens,_=native_weights(q)
    for key,val in [('native',np.argmax(b1[...,:11],axis=-1)),('full',full)]:
        rec=c['baselines'][key]
        for j in range(3):
            yes=val[j]==g['y'][:,None,None]
            eq(yes.mean(),rec['micro'][j]);eq(np.mean([yes[g['y']==k].mean() for k in set(g['y'])]),rec['macro'][j])
    v=lens(field14(33)[1][:,:,0]).astype(float)
    vals=[r for r in csv14(CTRL) if r['case'].startswith('part_33_')]
    out=[];err=0.
    for r in vals:
        i,j=int(r['i']),int(r['j'])
        xi,yi=g['y'][i],g['y'][j]
        p=v[:,i,:,:,xi]+v[:,j,:,:,yi]-v[:,i,:,:,yi]-v[:,j,:,:,xi]
        z=p.mean(1);err=max(err,float(abs(z.ravel()-np.fromstring(r['margins'],sep=' ')).max()))
        out.append((f[i],signs(z)))
    check['part33']=err;need(err<1e-6,'assignment')
    panel=np.mean([np.mean([v for k,v in out if k==group],0) for group in set(k for k,v in out)],0)
    eq((.5+.5*panel).ravel(),np.array(ctl['sites']['part_33']['panel']).ravel())
    keep=known.all(1);ys,_=signals14(q,keep)
    ptab=csv14(UP,'pairs.csv');pc=csv14(UP);summary=read(UP/'local'/'conclusion.json')
    for mode in ['native','tail32']:
        hist=np.concatenate([np.load(root/'scores.npz')[mode] for root in [D13,FD13]]).astype(float)
        for j,k in enumerate(FS):
            for rr in range(2):
                for dd in range(2):
                    def single(s,l):
                        i=680*j+8*np.flatnonzero(keep)+2*s+rr;z=hist[i,l+24*(dd!=rr)]
                        return z[:,1-s]-z[:,s]
                    a=single(0,3)-single(0,1);b0=single(1,3)-single(1,1)
                    for tag,d0 in [('U',b0-a),('S',(a+b0)/2)]:
                        t=np.delete(d0[:,:11],9,1);t-=t.mean(1,keepdims=True)
                        need(abs(t-ys[mode][tag][j,:,rr,dd]).max()<1e-9,'sign')
            for tag in ['U','S']:
                u,v=ys[mode][tag][j].transpose(1,0,2,3)
                eq(2*(u*v).sum()/((u*u).sum()+(v*v).sum()),summary['reliability'][k+'_'+tag][mode][0])
    for r in ptab:
        key=r['test']+'_'+r['mode']+r['frame']+'_'
        sub=[x for x in pc if x['case'].startswith(key)]
        den=sum(float(x['den']) for x in sub);err=sum(float(x['err']) for x in sub)
        need(len(sub)==17 and abs(den-norm(ys[r['mode']][r['target']][FS.index(r['frame'])]).sum())<1e-7,'den')
        eq(float(r['R']),1-err/den)
    check.update(scores=len(ptab),eligible=int(keep.sum()),answered=int((full==g['y'][None,:,None,None]).sum()))
    return check
def transferred(q):
    rows=csv14(COR);c=read(COR/'local'/'conclusion.json')
    obs=read(RD/'questions.json');scores=np.load(RD/'scores.npy')
    need(len(rows)==1360 and len(obs)==3400,'counts')
    lens,_=native_weights(q);check={};err=0.
    for k in [33,40]:
        state=np.load(RD/f'hs{k}.npy',mmap_mode='r')
        for j in range(3):
            sel=state[680*j:680*(j+1),1]
            z=lens(f64(sel).astype('f')).astype(float)
            for i,r in enumerate(rows[k-33+8::16]):
                val=np.fromstring(r['margins'],sep=' ').reshape(3,2,2,4)[j,:,:,1]
                x,y=[int(a) for a in r['ref'].split()]
                v=z[i*8:i*8+8];p=(v[:4,x]-v[4:,x])-(v[:4,y]-v[4:,y])
                err=max(err,float(abs(p-val.ravel()).max()))
    need(err<1e-6,'transfer margin')
    for k,scope in c['scopes'].items():
        hit=[];joint=0;fr=[];early=[];name=[]
        for i in range(85):
            r=rows[i*16];tag='outside' if r['outside']=='True' else 'shared'
            if k not in ['all',tag]:continue
            v=np.array([np.fromstring(a['margins'],sep=' ') for a in rows[i*16:i*16+16]]).reshape(16,3,2,2,4)
            t=v[8:,:2,:,0,1]
            hit.append(signs(t));fr.append(signs(v[8:,1,:,0,1])-signs(v[8:,2,:,0,1]))
            name.append(signs(v[8:,:2,:,0,0]));early.append(signs(v[:8,:2,:,0,1]))
            joint+=int((t.sum(0)>0).all())
            need((v[:,:,:,1,1]==0).all(),'prefix')
        need(joint==scope['joint'] and len(hit)==scope['n'],'subset')
        eq(.5+.5*np.mean(hit),scope['part'][0])
        for label,num in [('name',np.mean(hit)-np.mean(name)),('early',np.mean(hit)-np.mean(early)),('fruit',np.mean(fr))]:
            eq(.5*num,scope['gain'][label][0])
        check[k]=[len(hit),joint]
    return dict(maxError=err,summary=check)
def paired_audit():
    tab=csv14(PAIR14);rec=read(PAIR14/'local'/'conclusion.json');raw=np.load(RD/'scores.npy')
    need((raw[:,13]==raw[:,14]).sum()==rec['hard']['ties'],'ties')
    for tag,r in rec['results'].items():
        part=[row for row in tab if row['case'].startswith(tag+'_')]
        groups={}
        for row in part:
            groups.setdefault(row['family'],{}).setdefault(row['anchor'].split()[0],[]).append(
                 [(float(row[k+'Tax'])+float(row[k+'Common']))/2 for k in ('within','cross')])
        a=np.mean([np.mean([np.mean(t,0) for t in sub.values()],0) for sub in groups.values()],0)
        eq(a,[r['within'],r['cross']]);eq(a[1]-a[0],r['gain'][0])
    return len(tab)
def main14():
    q=prepare14();stages={r.name:index14(r) for r in [MATCH,COL,UP,CTRL,COR,PAIR14]}
    items,orig=materials14(q);stages['right']=checkright(q,items,orig)
    need(stages['right']==read(COR/'local'/'conclusion.json')['replay'],'result')
    failed={}
    for tag,issue in [('predict_failed','dot12 fixed size 85 on 17'),('within_failed','tuple JSON before run'),('within','PN equal prefix failed under left padding'),('paired_failed','CPU index assumed on GPU artifact')]:
        d=BASE14/tag
        need(not (d/'local'/'conclusion.json').exists(),'failed has no result')
        source=d/'source.txt' if tag!='within' else HERE/'p4514_within.py'
        need(file_sha(source)==read(d/'offline_plan.json')['code'],'archived code')
        failed[tag]=[issue,file_sha(d/'offline_plan.json')]
    with threadpool_limits(limits=3):
        result=dict(phase=4514,scope=SCOPE14,receipt=None,prior=REF14,stages=stages,failed=failed,
            code={p.name:file_sha(p) for p in sorted(HERE.glob('p4514_*.py'))},measure=review14(q),verify=transferred(q),paired=paired_audit(),
            limits='Old species. Same node. Pair ranking knows the color alternatives. No independent confirmation, causal localization, capacity estimate or editing.')
    path=BASE14/'audit.json'
    if not path.exists():save(path,result)
    need(result==read(path),'audit')
    print(parent.now(),file_sha(path),result['measure'],result['verify'])
if __name__=='__main__':main14()
