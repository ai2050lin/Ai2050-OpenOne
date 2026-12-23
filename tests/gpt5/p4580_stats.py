"""Pair every head intervention against the same row, source states and output target."""
from p4580_base import *
def dist(a):return (a*a).sum(-1)
def gather(x,h):
    return np.take_along_axis(x,h[...,None,None],2)[:,:,0]
def ag(x):return x.reshape(N,4,*x.shape[1:]).sum(1)
def detail(f):
    x=take('score',f).astype(float)
    h=take('heads',f)
    mag=take('mag',f).astype(float).sum(-1)
    need(np.array_equal(h[:,:,:3],np.repeat(assignment()[:,None],2,1)),'heads')
    raw=x[:,:,8:].reshape(-1,2,4,7,11)
    repeated=h[:,:,:3]==h[:,:,3,None]
    need((raw[:,:,:3]==raw[:,:,3:4])[repeated].all(),'duplicates')
    wins=mag[:,:,6].argmax(-1)
    need((np.take_along_axis(mag[:,:,6],h[:,:,3:],2)[:,:,0]>=mag[:,:,6].max(-1)*(1-2e-6)-1.e-14).all(),'winner')
    y=center11(x)
    target=y[:,::-1,:1]
    dif=dist(target-y[:,:,:1])
    red=dif-dist(y-target)
    by=red[:,:,8:].reshape(-1,2,4,7)
    return x,h,mag,dif,red,by
def table(f,chosen=None):
    x,h,mag,dif,red,by=detail(f)
    pop=h[:,:,:3,None]==np.arange(40)
    full=red[:,:,1:8]
    lab=list(np.array(names)[1:]);out={}
    for key,ids in splits.items():
        rows=(ids[:,None]*4+np.arange(4)).ravel()
        w=pop[rows].astype(float)
        num=np.einsum('rdah,rdab->dhb',w,by[rows,:,:3])
        den=np.einsum('rdah,rdx->dh',w,dif[rows])
        per=num/den[:,:,None]
        if chosen is None:
            need(key=='old' and f==0,'selection')
            chosen=int((num.sum(0)[:,-1]/den.sum(0)).argmax())
        active=h[:,:,:3]==chosen
        incl=active.any(-1)
        single=(by[:,:,:3]*active[:,:,:,None]).sum(2)
        ctrl=(by[:,:,:3].sum(2)-single)*.5
        bmean=by[:,:,:3].mean(2);win=by[:,:,3]
        m=mag[:,:,6]
        match=np.take_along_axis(m,h[:,:,:3],-1)
        second=match.argmax(-1)
        tied=(h[:,:,:3]==h[:,:,3:4]).any(-1)
        near=gather(by,second)
        def sums(x):return boot(ag(x),ids).reshape(4001,*x.shape[1:])
        def metrics(item,keep):
            denom=sums(dif*keep[:,:,None])
            return sums(item*keep[:,:,None])/denom.clip(min=1e-16)
        result={'heads':per.tolist(),'count':w[:,0].sum((0,1)).astype(int).tolist(),
                'rows':len(rows),'selected':int(incl[rows,0].sum()),'duplicates':tied[rows].sum(0).tolist(),
                'selectedFamilies':int(len(np.unique(fam[rows[incl[rows,0]]//4]))),
                'power':(mag[rows].sum(0)/mag[rows].sum((0,3))[:,:,None]).tolist()}
        for k,val,keep in [('all',full,np.ones_like(tied)),('balanced',bmean,np.ones_like(tied)),('max',win,np.ones_like(tied)),
                           ('max_minus_bal',win-bmean,np.ones_like(tied)),('max_minus_active',win-near,~tied),
                           ('ranked',single,incl),('ranked_minus_ctrl',single-ctrl,incl)]:
            a=metrics(val,keep)
            v=np.concatenate([a,np.stack([a[:,:,3]-a[:,:,0],a[:,:,3]-a[:,:,1],a[:,:,5]-a[:,:,3],a[:,:,6]-a[:,:,5]],2)],2)
            result[k]=dict(zip(lab+['V-Q','V-K','KV-V','QKV-KV'],np.array(ci(v.reshape(4001,-1))).reshape(2,-1,3).transpose(1,0,2).tolist()))
        pred=x.argmax(-1)
        result['changes']=(pred[rows]!=pred[rows,:,:1]).sum(0).tolist()
        result['match']=(pred[rows]==pred[rows,::-1,:1]).sum(0).tolist()
        result['gold']=(pred[rows]==gold[rows//4,None,None]).sum(0).tolist()
        delta=center11(x-x[:,:,:1])
        result['amplitude']=np.sqrt(dist(delta[rows]).sum(0)/dif[rows].sum(0)).tolist()
        # Signed response reconstruction vs one arm and inclusion-exclusion.
        ab=delta[:,:,1:8]
        item=np.concatenate([ab,delta[:,:,8:].reshape(-1,2,4,7,11)[:,:,:3].mean(2)],2)
        tests={}
        for j,key2 in enumerate(('all','balanced')):
            q,k,qk,v,qv,kv,total=np.moveaxis(item[:,:,7*j:7*(j+1)],2,0)
            opts=np.stack([q,k,qk,v,qv,kv,q+k+v,qk+kv+qv-q-k-v],2)
            g=1-sums(dist(opts-total[:,:,None]))/sums(dist(total)[:,:,None]).clip(min=1e-20)
            tests[key2]=np.array(ci(g.reshape(4001,-1))).reshape(2,8,3).tolist()
        result['closure']=tests
        out[key]=result
    save80(f'stats{f}.json',dict(chosen=chosen,panels=out))
    for k in ['all','new']:
        a=out[k]
        print(f,k,chosen,a['selected'],np.round(np.array(list(a['all'].values()))[:,:,0].T,5))
        print({v:np.round(a[v]['QKV'],5).tolist()for v in ['balanced','max','max_minus_bal','ranked_minus_ctrl']})
if __name__=='__main__':
    f=int(sys.argv[-1])
    table(f,None if not f else jsonread(B/'stats0.json')['chosen'])
