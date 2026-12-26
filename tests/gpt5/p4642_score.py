from p4642_base import *
def cos(a,b):return (flat(a)*flat(b)).sum(1)
def centre(y):return y-y.mean(-1,keepdims=True)
def effects(y):
    v=centre(y.astype(float));v[:,1:]-=v[:,:1]
    return v
def cnt(x):return x.sum(0).tolist()
def ci0(f,v):return ci34(f,v)if len(set(f))>=2 else [float(np.mean(v)) if len(v)else None,None,None]
def score(tag):
    check_write(A,1<<25)
    p=valid42(tag[0]+'map1');idx=read(p/'index.json')
    panel=read(A/'panel.json');ix=idx['test'];rr=[panel[i]for i in ix];m=len(rr)
    y=np.load(p/'y.npy');d=effects(y)
    fg=np.array([r['group']for r in rr]);f=fg[::2];n=np.array([o[tag]['end']-o[tag]['start']for o in rr]);k=np.array([o[tag]['k']for o in rr])
    gold=np.array([o['gold']for o in rr]);labels=y.argmax(2);b=labels[:,0];ok=(gold==b)
    l=n[::2]==n[1::2];w=k[::2]==k[1::2]
    a=np.stack([cos(d[::2,j],d[1::2,j])for j in range(5)],1)
    tie=ok[::2]&ok[1::2]
    out=dict(n=m,families=len(set(f)),hits=cnt(ok.reshape(-1,2)),eligible=int(tie.sum()),arms=['base','end','first','word','random'],groups={})
    ia={i:j for j,i in enumerate(ix)}
    sw=np.array([ia[i]for i in idx['swap']])
    for name,take in dict(all=l|~l,eligible=tie,length=l,lastcount=w,both=w&l,two=np.isin(np.arange(0,m,2),sw),roleShort=k[1::2]==1,roleLong=k[1::2]>1).items():
        out['groups'][name]=dict(n=int(take.sum()),families=len(set(f[take])),negative=cnt(a[take]<0),ci=[ci0(f[take],u)for u in a[take].T],wordMinusRandom=ci0(f[take],a[take,3]-a[take,4]),wordMinusEnd=ci0(f[take],a[take,3]-a[take,1]))
    dd=effects(np.load(p/'swap.npy'));z=d[sw];g=fg[sw]
    # effect follows original last token (now earlier) vs same absolute position (now different token)
    pos=cos(z[:,1],dd[:,1]);follow=cos(z[:,1],dd[:,4]);word=cos(z[:,3],dd[:,3])
    assert (k[sw]<n[sw]).all()
    out['swap']={}
    for name,take in dict(all=g==g,sci=np.arange(len(sw))%2==0,alias=np.arange(len(sw))%2==1,wordEqual=2*k[sw]==n[sw],stable=z[:,0].argmax(1)==dd[:,0].argmax(1)).items():
        ff=g[take];out['swap'][name]=dict(n=len(ff),families=len(set(ff)),fixed=ci0(ff,pos[take]),follow=ci0(ff,follow[take]),word=ci0(ff,word[take]),gain=ci0(ff,(follow-pos)[take]),negative=cnt(np.stack([pos,follow,word],1)[take]<0))
    # original balanced matched pairs. Use the same eligibility for all arms.
    a0=np.load(M/'pairs.npz')['pp'][read(M/'challenge.json')['keep']]
    lookup={o['index']//4:j for j,o in enumerate(rr)if j%2==0}
    pairs=np.array([[lookup[i],lookup[j]]for i,j in a0 if i in lookup and j in lookup])
    left,right=pairs.T;out['identity']={}
    for key,h in dict(all=left>=0,correct=tie[left//2]&tie[right//2]).items():
        i,j=pairs[h].T;v=[]
        for u in d.transpose(1,0,2):
            v.append(cos(u[i]-u[j],u[i+1]-u[j+1]) if len(i) else np.array([]))
        out['identity'][key]=dict(pairs=len(i),families=len(set(fg[i])),ci=[ci0(fg[i],o)for o in v])
    models=dict(np.load(p/'forecast.npz'));ff={key:x[ix]for key,x in models.items()if not key.endswith('_rank')}
    ff['givenStart']=np.concatenate([d[:,:1],ff['joint'][:,1:]],1)
    ff['givenEffect']=np.concatenate([ff['joint'][:,:1],d[:,1:]],1)
    loss={key:cluster(fg,((v-d)**2).sum(2)/5) for key,v in ff.items()}
    flip=b[:,None]!=labels[:,1:]
    t4=np.argsort(-y[:,0],1)[:,:4];real=(t4[:,None]==labels[:,1:,None]).any(-1)
    tiny=np.diff(np.sort(y[:,0])[:,-2:],axis=1)[:,0]<=.25
    out.update(flips=cnt(flip),outside=cnt(~real),near=int(tiny.sum()),nearFlip=cnt(flip[tiny]),models={})
    exact={}
    for name,v in ff.items():
        init=v[:,0].argmax(1);end=(v[:,:1]+v[:,1:]).argmax(2)
        change=end!=init[:,None];hit=(end==labels[:,1:])&(init==b)[:,None]&flip
        exact[name]=hit
        rec=dict(start=int(sum(init==b)),end=cnt(end==labels[:,1:]),both=cnt(hit),fp=cnt(change&~flip),fpr=(cnt(change&~flip)/np.maximum(1,(~flip).sum(0))).tolist(),rms=np.sqrt(loss[name].mean(0)).tolist())
        for ref in ['char','h14']:
            rec[ref]=[interval(c-h,c,.025)for c,h in zip(loss[ref].T,loss[name].T)]
        if name+'_rank'in models:
            r4=np.argsort(-models[name+'_rank'][ix],1)[:,:4]
            rec.update(overlap=float((t4[:,None]==r4[:,:,None]).any(2).mean()),covered=cnt((r4[:,None]==labels[:,1:,None]).any(2)&flip))
        out['models'][name]=rec
    out['pass']=all(out['models']['joint'][ref][j][1]>0 and exact['joint'][:,2].sum()>exact[ref][:,2].sum()for ref in ['char','h14']for j in [0,3])and out['models']['joint']['fpr'][2]<=.05
    j=next(i for i,u in enumerate(rr)if u['name']=='Vachellia collinsii')
    out['example']=dict(idx=j,n=n[j:j+2].tolist(),k=k[j:j+2].tolist(),gap=(y[j:j+2,:,10]-y[j:j+2,:,9]).tolist(),labels=labels[j:j+2].tolist())
    write(A/(tag+'.json'),out)
    np.savez(A/(tag+'.npz'),align=a,good=tie,f=f,n=n,k=k,sw=sw,fixed=pos,follow=follow,word=word,flip=flip,exact=exact['joint'],pairs=pairs)
    print(tag,out['groups']['all'],out['flips'],out['pass'])
if __name__=='__main__':score(sys.argv[1])
