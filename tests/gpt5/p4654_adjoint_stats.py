"""Symmetrized two-factor angular contributions for propagated gradients."""
from p4654_paths import *
def run(tag):
    check_write(B,20<<20);p=stage(tag,4)
    ds=read(O53/'qualification.json')['dirs'];g=np.array([o['block']for o in ds])
    seeds=np.load(p/'seed.npz')
    S=seeds['b'].astype('d')
    assert abs(S.sum(-1)).max()<.00001
    b=np.ones_like(S);b[:,:,1]=0
    y=seeds['scores'].astype(float)
    w=np.exp(y-y.max(-1,keepdims=True))*b
    b=-w/w.sum(-1,keepdims=True);b[:,:,1]=1
    assert abs(b-S).max()<.00001
    arrays={}
    for h in ['D',0,4,8,14,20,26,32,36,40]:
        v=np.load(p/('adj'+str(h)+'.npy')).astype(float)
        for role,ix in [('name',0),('end',1)]:
            arrays[str(h)+role]=v[:,:,:,ix]
    arrays['b']=np.broadcast_to(S[:,None],(len(ds),4,4,11))
    def dist(x,y):
        return 1-(normalized(x)*normalized(y)).sum(-1)
    out={};rows=[]
    for name,v in arrays.items():
        if np.linalg.norm(v,axis=-1).min()<=1e-20:continue
        stats={}
        for key,pairs in [('prefix',[(0,2),(1,3)]),('tail',[(0,1),(2,3)]),('both',[(0,3)])]:
            h=[]
            for i,j in pairs:
                a,b,c,d=v[:,i,i],v[:,j,i],v[:,i,j],v[:,j,j]
                total=dist(a,d)
                fixB=.5*(dist(a,b)+dist(c,d))
                fixJ=.5*(dist(a,c)+dist(b,d))
                path=.5*(total+fixB-fixJ)
                h.append(np.stack([total,path,total-path,fixB,fixJ]))
            vals=np.mean(h,0)
            keys=['total','J','b','fixedB','fixedJ']
            stats[key]={k:bootstrap(z,g) for k,z in zip(keys,vals)}
            for i,o in enumerate(ds):
                rows.append(dict(target=o['a'],block=g[i],layer=name,factor=key,**{k:z[i]for k,z in zip(keys,vals)}))
        out[name]=stats
    write(B/(tag+'_adjoint.json'),out);dump(tag+'_adjoint.csv',rows)
    for k,v in out['Dname'].items():print(tag,k,v)
    print('both',[(k,round(v['both']['total'][0],3),round(v['both']['fixedB'][0],3))for k,v in out.items() if k.endswith('end')])
if __name__=='__main__':run(sys.argv[1])
