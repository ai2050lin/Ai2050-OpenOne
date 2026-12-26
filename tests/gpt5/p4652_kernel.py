"""Exploratory partition of exact B0 weight-gradient inner products by source tokens and Q/K/V."""
from p4652_atlas import *
def decompose(tag):
    check_write(B,40<<20)
    t=tag[0]+'1'
    a=read(B/(tag+'.json'))
    w=np.load(L/t/'plantsteps.npz');g=np.load(L/t/'plantgrad.npz')
    j=np.load(B/t/'atlas.npz')
    old=read(B/(tag+'_grad.json'))
    x=w['uj'];u=x[:,:x.shape[1]//2];del x
    x=w['dj'];d=x[:,:x.shape[1]//2];del x
    v,e=j['u'],j['d']
    rows=[];summary={}
    hits,alias,tail,head=masks(a)
    def identifiers(role):
        names=[];tok=[]
        for o in a:
            r=o['rows'][role]
            names.append((np.arange(u.shape[1])>=r['start'])&(np.arange(u.shape[1])<r['end']))
            tok.append(r['ids']+[-1]*(u.shape[1]-len(r['ids'])))
        return np.array(names),np.array(tok)
    def split(x):return np.split(x,[g['q'].shape[-1],g['q'].shape[-1]+g['k'].shape[-1]],axis=-1)
    m,i=identifiers(0)
    h=g['z'][:,0].sum(1)
    energy=h.reshape(64,-1)**2
    energy=energy/energy.sum(1,keepdims=True)
    summary['native_E']=dict(top1=ci(energy.max(1)),pr=ci(1/(energy**2).sum(1)),n90=ci((np.cumsum(np.sort(energy,axis=1)[:,::-1],1)<.9).sum(1)+1))
    vals={}
    for role in (0,2,4,5,6,7,8,9):
        if role in [0,4]:
            ix=I if role==0 else pair
            U,D=u[ix],d[ix]
        else:
            ix=(pair if role==5 else I)*5+[2,6,7,8,9].index(2 if role==5 else role)
            U,D=v[ix],e[ix]
        other,tok=identifiers(role)
        denom=np.sqrt(kernel(u,d,u,d)*kernel(U,D,U,D))
        kernel_pos=(u@U.swapaxes(-2,-1))/denom[:,None,None]
        names=m[:,:,None]&other[:,None,:]
        eq=tok[:,None,:]==i[:,:,None]
        bg=~(m[:,:,None]|other[:,None,:])
        cats={'id':names&eq,'different':names&~eq,'frame':bg,'cross':~(names|bg)}
        parts={}
        for key,du,dv in zip('QKV',split(d),split(D)):
            K=kernel_pos*(du@dv.swapaxes(-2,-1))
            for cat,mask in cats.items():parts[cat+key]=(K*mask).sum((1,2))
        total=sum(parts.values())
        assert abs(ci(total)[0]-old[str(role)]['W'][0])<1e-5
        for cat in cats:parts[cat]=sum(parts[cat+key]for key in 'QKV')
        parts['total']=total;vals[role]=parts
        summary[str(role)]={k:ci(r)for k,r in parts.items()}
        rows.extend(dict(item=o['item'],role=role,**{k:r[n]for k,r in parts.items()})for n,o in enumerate(a))
    for key,l,r,mask in [('alias',2,5,alias),('tail',6,7,tail),('head',8,7,head)]:
        summary[key]={k:ci(vals[l][k]-vals[r][k],mask)for k in parts}
    sheet(tag+'_kernel.csv',rows)
    write(B/(tag+'_kernel.json'),summary)
    print(tag,summary['native_E'])
    for role in ['0','2','4','7','9','tail']:print(role,[round(summary[role][k][0],5)for k in ['id','different','frame','cross','total']])
if __name__=='__main__':decompose(sys.argv[1])
