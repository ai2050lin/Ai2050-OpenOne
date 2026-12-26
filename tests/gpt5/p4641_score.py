from p4641_base import *
def truth():
    f=valid41('hold1');r=read(M/'design.json')['rows']
    ix=np.array(read(f/'audit.json')['ix']);assert ix.tolist()==[i for i,z in enumerate(r) if not z['train']]
    v=np.load(f/'y.npy').astype(float);a,b=np.load(M/'matrix.npy').reshape(-1,2,11)[ix].astype(float).transpose(1,0,2)
    assert abs(a-v[0]).max()<.002
    d=np.stack([a,b-a,v[1]-v[0],v[2]-v[0]],1);d-=d.mean(2,keepdims=True)
    return [r[i]for i in ix],ix,d
def loss(x):return (x**2).sum(-1)/5
def wins(x):return (x[:,:1]+np.concatenate([np.zeros_like(x[:,:1]),x[:,1:]],axis=1)).argmax(2)
def evaluate(rows,ids,d,fore,suffix):
    f=np.array([t['group']for t in rows])
    z={k.removesuffix('_sci'):v[ids]for k,v in fore.items()if k.endswith('_sci')==bool(suffix)}
    raw=z['full'];z['givenStart']=np.concatenate([d[:,:1],raw[:,1:]],1)
    z['givenEffect']=np.concatenate([raw[:,:1],d[:,1:]],1)
    z['givenPieces']=d.copy();z['givenPieces'][:,1]=d[:,2]+d[:,3]
    z['givenWholeEnd']=d.copy();z['givenWholeEnd'][:,3]=d[:,1]-d[:,2]
    z['zero']=np.zeros_like(d);z['zero'][:,0]=d[:,0]
    labels=wins(d)
    flip=labels[:,1:]!=labels[:,:1]
    runner=d[:,0].argsort(1)[:,-2,None]
    close=np.diff(np.sort(d[:,0])[:,-2:],axis=1).ravel()<=.25
    def cnt(x):return np.asarray(x).sum(0).tolist()
    out=dict(n=len(f),families=len(set(f)),correct=int(sum(labels[:,0]==np.array([o['gold']for o in rows]))),flips=cnt(flip),third=cnt(flip&(labels[:,1:]!=runner)),near=int(close.sum()),nearFlip=cnt(flip[close]),models={})
    err={k:cluster(f,loss(v-d))for k,v in z.items()}
    exact={}
    for k,v in z.items():
        pred=wins(v);change=pred[:,1:]!=pred[:,:1]
        match=pred==labels
        exact[k]=match[:,1:]&match[:,:1]&flip
        rec=dict(rms=np.sqrt(err[k].mean(0)).tolist(),start=int(sum(match[:,0])),hit=cnt(match[:,1:]),detect=cnt(change&flip),both=cnt(exact[k]),fp=cnt(change&~flip),fpr=((change&~flip).sum(0)/(~flip).sum(0)).tolist())
        for ref in ['full','x14','mean']:
            rec[ref]=[interval(a-b,b,.0125)for a,b in zip(err[k].T,err[ref].T)]
        out['models'][k]=rec
    for k in ['r4','r16','r64','r256','full']:
        row=out['models'][k]
        row['eligible']=bool(max(a[2]for a in row['full'])<=.1 and max(a[2]for a in row['x14'])<0 and max(row['fpr'])<=.05 and (exact[k].sum(0)>exact['x14'].sum(0)).all())
    return out
def main():
    check_write(Z,1<<26);rows,ix,d=truth();fore=dict(np.load(Z/'forecast.npz'))
    out={}
    for tag,pos,sc in [('C',slice(0,None,2),False),('D',slice(1,None,2),False),('aliasD',slice(3,None,4),True)]:
        out[tag]=evaluate(rows[pos],ix[pos],d[pos],fore,sc)
    # Contrast norms and the part of question effects specific to the name.
    f=np.array([o['group']for o in rows[::4]])
    def factors(a):
        z=a.reshape(-1,2,2,4,11);H=np.array([[1,1],[1,-1]])/2
        return np.einsum('ia,jb,nabkc->nijkc',H,H,z)
    h=factors(d);p=factors(fore['full'][ix])
    energy=cluster(f,loss(h));error=cluster(f,loss(p-h))
    out['shares']=(energy.mean(0)/energy.mean(0).sum((0,1))).tolist()
    out['skill']=(1-error.mean(0)/energy.mean(0)).tolist()
    no_interaction=d-(h[:,1,1][:,None]*np.array([1,-1,-1,1])[None,:,None,None]).reshape(d.shape)
    both=wins(d);flip=both[:,1:]!=both[:,:1]
    ab=wins(no_interaction)
    out['interaction']=dict(all=flip.sum(0).tolist(),lost=((ab[:,1:]==ab[:,:1])&flip).sum(0).tolist(),extra=((ab[:,1:]!=ab[:,:1])&~flip).sum(0).tolist())
    v=d[:,1]-d[:,2]-d[:,3]
    out['nonadditivity']=(cluster(f.repeat(4),loss(v)).mean()/cluster(f.repeat(4),loss(d[:,1])).mean()).item()
    write(Z/'summary.json',out)
    print(out['D']['flips'],out['D']['models']['full'])
if __name__=='__main__':main()
