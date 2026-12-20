"""Frozen within-genus test after the physical-position control was corrected."""
from p4514_right import *
COR=BASE14/'corrected'
def measure(q,lens,paths,idx):
    f=fam(q);y=grid14(q)['y'];i,j=np.triu_indices(85,1)
    select=(f[i]==f[j])&(y[i]!=y[j]);i,j=i[select],j[select]
    weight=(np.unique(f[i])[:,None]==f[i]);weight=weight/weight.sum(1,keepdims=True)
    a=read(RD/'questions.json');x=testrows(q)
    matches=[sum(v['ids']==w['ids'] for v,w in zip(a[2040:2720:2],[r for k,r in enumerate(x[680*b:680*b+680]) if k%8<4])) for b in [0,1]]
    old=[];current=[];example=[]
    for l in range(33,41):
        state=np.load(RD/f'hs{l}.npy',mmap_mode='r').reshape(5,85,2,2,2,4,-1)
        def paired(z):
            p=lens(f64(z).astype('f')).astype(float).mean(1)
            return p[i,:,y[i]]-p[i,:,y[j]]+p[j,:,y[j]]-p[j,:,y[i]]
        v=paired(state[3,:,:,:,0,1])
        current.append(v);example.append(v[np.flatnonzero((i==10)&(j==20))[0]].tolist())
        hist=np.load(paths['p4478']/f'main_hs{l:02d}.npy',mmap_mode='r')
        registry=[r for r in read(paths['p4478']/'questions.json')['cases'] if r['stage']=='main']
        mapping={(r['taxon'],r['name']):k for k,r in enumerate(registry) if r['order']=='NP' and r['field']=='flower'}
        rows=[mapping[(r['taxon'],r['name'])] for r in a[2040:2720:2]]
        old.append(paired(hist[rows,1].reshape(85,2,2,-1)))
    def mean14(z):return (.5+.5*(weight@signs(np.stack(z))).mean((0,1))).tolist()
    legacy=[]
    for key,path in paths.items():
        rows=[v for v in read(path/'questions.json')['cases'] if v['stage']=='main']
        ix=idx[key+'_flower'].reshape(85,2,2,2)[:,:,:,1]
        hist=np.load(path/'main_hs33.npy',mmap_mode='r')[ix,1]
        lengths=np.vectorize(lambda k:len(rows[k]['ids']))(ix)
        count=[len(np.unique(hist[lengths==n],axis=0)) for n in np.unique(lengths)]
        legacy.append(dict(oldDiff=(hist[:,0]!=hist[:,1]).any(-1).sum(0).tolist(),lengths=len(count),
            maxDistinctAtSameLength=max(count),totalDistinct=len(np.unique(hist.reshape(-1,5120),axis=0))))
    return dict(matches=matches,legacy=legacy,old=mean14(old),right=mean14(current),example=example)
def corrected(q,log):
    items,orig=materials14(q);rex=checkright(q,items,orig);parent14=index14(CTRL);paths,idx,m=old14(q);lens,_=native_weights(q)
    f=np.array([r['family'] for r in m[::8]]);new=~np.isin(f,fam(q))
    need(len(set(f))==59 and len(set(f[new]))==40,'family')
    targets=np.array([r['gold'] for r in m[::4]]).reshape(85,2)
    raw=np.load(RD/'scores.npy')[:1360].reshape(2,680,16)
    answers=grid.b.color(raw.reshape(-1,16),q).reshape(2,85,2,2,2)
    correct=answers==targets[None,:,:,None,None]
    def margin(scores):
        def take(j,c):return scores[np.arange(85),j,:,:,:,targets[:,c]]
        return take(0,0)-take(0,1)+take(1,1)-take(1,0)
    frames=list(idx);diff={};depths=[*range(20,28),*range(33,41)]
    errs=[];agreements=[]
    for j,l in enumerate(depths):
        quota(COR);data=[]
        state=np.load(RD/f'hs{l}.npy',mmap_mode='r').reshape(5,680,4,-1)
        for k,tag in enumerate(frames):
            x=f64(state[k]).astype('f')
            x=x.reshape(85,2,2,2,4,-1)
            need(np.array_equal(x[:,0,:,1,1],x[:,1,:,1,1]),'PN hidden future')
            if k==1:before=x[:,:,:,0,0]
            if k==2:need(np.array_equal(before,x[:,:,:,0,0]),'NP hidden future')
            z=lens(x).astype(float)
            if l==40 and k<2:
                t0=z[...,3,:].reshape(680,11);gt=raw[k,:,:11]
                errs.append(float(abs(t0-gt).max()));agreements.append(float((best14(t0)==best14(gt)).mean()))
            data.append(margin(z))
        diff[l]=np.stack(data)
        if j%3==0:log('hs'+str(l),j+1,16)
    need(max(errs)<=.15 and min(agreements)>=.995,'anchors '+str((errs,agreements)))
    z=np.stack(list(diff.values())) # depth, source, genus, register, order, site
    need(np.max(abs(z[:,:,:,:,1,1]))==0,'future')
    def success(x):return .5+.5*signs(x)
    def score(x):return success(x).mean((0,1,3))
    x=z[8:,:2,:,: ,0,1];part=score(x)
    report={};rows=[];cases=[]
    for scope,select in [('all',np.ones(85,bool)),('outside',new),('shared',~new)]:
        ff=f[select];w=draw14(ff);w/=w.sum(1,keepdims=True)
        def ci14(val):
            v=w@val[select]
            return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
        a=ci14(part);pan=success(x[:,:,select]).mean((0,2))
        gain={k:ci14(v) for k,v in dict(name=part-score(z[8:,:2,:,:,0,0]),early=part-score(z[:8,:2,:,:,0,1]),
            fruit=score(x[:,1:])-score(z[8:,2:,:,:,0,1])).items()}
        ok=bool(a[0]>=.65 and a[1]>.5 and pan.min()>=.6 and all(v[0]>=.05 and v[1]>0 for v in gain.values()))
        by={}
        for j,order in enumerate(['NP','PN']):
            for h,site in enumerate(['name','part','both','end']):
                v=z[8:,:2,:,:,j,h];a1=ci14(score(v))
                by[order+'_'+site]=a1
                rows.append(dict(scope=scope,order=order,site=site,mean=a1[0],lower=a1[1],upper=a1[2],
                    joint=int((v.mean(0)[:,select]>0).all((0,2)).sum()),n=int(select.sum())))
        report[scope]=dict(n=int(select.sum()),families=len(set(ff)),part=a,panels=pan.tolist(),gain=gain,passed=ok,by=by,
            allPNNP=int(correct[:,select].all((0,2,3,4)).sum()),allNP=int(correct[:,select,:,: ,0].all((0,2,3)).sum()),
            full=correct[:,select].mean((1,2)).tolist(),joint=int((x.mean(0)[:,select]>0).all((0,2)).sum()),
            jointWrong=int((x.mean(0)[:,select]<0).all((0,2)).sum()),fruit=ci14(score(z[8:,2:,:,:,0,1])),
            delta=ci14(score(x[:,1:]-z[8:,2:,:,:,0,1])))
    for i in range(85):
        for j,l in enumerate(depths):
            cases.append(dict(case=str(i)+'_'+str(l),family=f[i],genus=m[8*i]['genus'],outside=bool(new[i]),
                taxa='|'.join(r['taxon'] for r in m[i*8:i*8+8:4]),names='|'.join(r['noun'] for r in m[i*8+2:i*8+8:4]),
                ref=' '.join(map(str,targets[i])),full=' '.join(map(str,answers[:,i].ravel())),margins=' '.join(map(str,z[j,:,i].ravel()))))
    return dict(controls=parent14,replay=rex,comparisons=measure(q,lens,paths,idx),anchor=[errs,agreements],scopes=report,passed=report['all']['passed'] and report['outside']['passed'],
        case_order='source(4477 flower,4478 flower,4478 fruit), register(taxon,common),order(NP,PN),position(name,part,both,end); full only two flower frames then species, register, order'),cases,rows

if __name__=='__main__':stage14(COR,corrected,dict(frozen=WITHSPEC,right=file_sha(RIGHT/'offline_plan.json'),
    change='Replace failed left-padded data by right-padded, actual unpadded last position. Keep tests, candidate selection and groups. Recompute fixed 69 between-genera comparisons on NP of P4478 only. P4477/78 frame-identity verified via token IDs before equating scores.'))
