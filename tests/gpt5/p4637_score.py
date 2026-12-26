from p4637_predict import *
def cut(G,n):
    return gradname(np.load(G/'grad.npy',mmap_mode='r'),n)
def metrics(r,z,u):
    q=Panel(r);j=u.argmax(1);k=z.argmax(1)
    return dict(fam=len(q.ff),names=len(r),species=len(set(o['id'] for o in r)),hit=int((j==k).sum()),winner=np.bincount(j,minlength=11).tolist(),rms=q.rms(pair(z-u)))
@t.no_grad()
def run(doc):
    lock=read(I/'lock.json');rr=doc['rows'];p=valid('test1');fit=valid('fit1');early=valid('early1')
    assert read(p/'audit.json')['lock']==sha(I/'lock.json') and lock['time']<read(p/'plan.json')['start']
    for k,v in lock['files'].items():assert sha(ROOT/k)==v
    tr=lock['tr'];ts=lock['ts'];r=[rr[i]for i in ts];n=np.array([o['n']for o in r]);q=Panel(r)
    assert ts==read(p/'audit.json')['ix']
    A,T,V=inputs37(fit);truth=[np.load(p/k,mmap_mode='c')for k in ['P.npy','D.npy','V.npy']]
    G=cut(p,n);W=np.load(I/'weights.npz')
    Z=np.load(I/'ghat.npy',mmap_mode='r')[ts]
    vp=np.load(I/'vhat.npy')[ts]
    y,z=np.load(p/'y.npy').astype(float);d=center(z-y)
    b={k:v[ts] for k,v in np.load(I/'base.npz').items()}
    e={k:v[ts] for k,v in np.load(I/'effect.npz').items()}
    assert np.allclose(e['PDV_x14'],deriv(Z,vp))
    E={};diag=defaultdict(list)
    for j,key in enumerate(['mean','length','x0','x8','x14']):
        w=dev(W[key][ts]);proxy=dev(np.load(early/('proxy'+key[1:]+'.npy')))if key[0]=='x'else t.zeros(len(rr),11,1024,device='cuda')
        errors=[]
        for i in range(0,len(r),32):
            a=slice(i,i+32);at,dd,v=step(w[a],A,T,V,proxy[ts[a]],proxy[tr],dev(n[a]).long())
            P0,D0,V0=[dev(x[a])for x in truth];gh=rebuild(at,dd)
            if key=='x14':
                assert (gh-dev(Z[a])).abs().max()<.0002
                for tag,gg,vv in [('P',rebuild(P0,dd),v),('D',rebuild(at,D0),v),('V',gh,V0),('PD',dev(G[a]),v),('PDV',dev(G[a]),V0)]:
                    diag[tag].append(deriv(gg.cpu().numpy(),vv.cpu().numpy()))
            def sq(x):return x.flatten(1).square().sum(1)
            t0=dev(n[a]);errors.append(t.stack([sq(at-P0)/t0,sq(dd-D0)/(t0+6),sq(v-V0)/t0,sq(gh-dev(G[a]))/t0],1).cpu().numpy())
        E[key]=np.concatenate(errors)
        s.log('check '+key,10+14*j)
    out={'parts':{},'panels':{},'steps':{},'flip':{}}
    for i,label0 in enumerate(['P','D','V','G']):
        out['parts'][label0]={k:dict(mean=q.gain(a[:,i],E['mean'][:,i]),length=q.gain(a[:,i],E['length'][:,i]))for k,a in E.items()}
    for k,v in diag.items():e['true'+k]=np.concatenate(v)
    errs=lambda v,w:{k:pair(a-w)**2 for k,a in v.items()}
    eb=errs(b,y);ee=errs(e,d)
    for m,x in [('start',eb),('delta',ee)]:
        out[m]={k:dict(vsMean=q.gain(a,x['mean'],.05/3),vsChar=q.gain(a,x['char'],.05/3),vs14=q.gain(a,x['x14'],.05/3),rms=float(q.agg(a).mean()**.5))for k,a in x.items()}
    u=y.argmax(-1);v=z.argmax(-1);rank=np.argsort(y)[:,-2:];flip=v!=u
    third=flip&(v!=rank[:,0]);gold=np.array([o['gold']for o in r])
    for key,pre in b.items():
        post=pre+e['PDV_x14'];a=metrics(r,y,pre);a['post']=metrics(r,z,post)
        a['top2']=int((np.argsort(pre)[:,-2:]==rank).all(-1).sum())
        a['gapRms']=q.rms(np.diff(np.take_along_axis(pre-y,rank,1),axis=1));out['steps'][key]=a
    for tag in ['all','old','new','extra','fresh']:
        m=np.array([tag=='all'or o['origin']==tag for o in r])
        qs=Panel([o for o,w in zip(r,m)if w])
        tot=lambda z:int((m&z).sum())
        a=dict(N=int(m.sum()),species=len(set(qs.ids)),families=len(qs.ff),correct=tot(u==gold),flip=tot(flip),third=tot(third),base=qs.gain(eb['x14'][m],eb['mean'][m]),change=qs.gain(ee['PDV_x14'][m],ee['mean'][m]),startHits=tot(b['x14'].argmax(1)==u))
        out['panels'][tag]=a
    for k,h in e.items():
        pre=b['x14'].argmax(1);post=(b['x14']+h).argmax(1);called=pre!=post;cond=(y+h).argmax(1)
        out['flip'][k]=dict(detect=int(sum(called&flip)),fp=int(sum(called&~flip)),exact=int(sum((pre==u)&(post==v)&flip)),thirdExact=int(sum((pre==u)&(post==v)&third)),given=int(sum((cond==v)&flip)),givenFP=int(sum((cond!=u)&~flip)))
    out['natural']=np.bincount(u,minlength=11).tolist()
    out['actual']=np.bincount(v,minlength=11).tolist()
    write(s.out/'summary.json',out)
if __name__=='__main__':launch(run)
