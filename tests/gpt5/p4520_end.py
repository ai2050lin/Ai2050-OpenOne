"""Stage zero. Quantify whether last-token analysis would omit most of the signal."""
from p4520_base import *
def end20(q,log):
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    addr,orig=prefix20(p);W,eps=weight20(q)
    x=B17(old20(m,p,29)).astype(float)
    mask=genus20(m,p,h,k)
    end=np.array([r['pos'][0]for r in p]);idx=np.arange(len(p))
    need(np.array_equal(addr[idx,end],idx),'last mapping')
    proj=(x@W.T)/np.sqrt(np.mean(x*x,1,keepdims=True)+eps)
    v=B17(np.load(D19/'gqa.npz')['v']).astype(float)
    err=float(np.linalg.norm(proj-v[idx,end])/np.linalg.norm(v[idx,end]))
    need(err<.01,'value reconstruction')
    pairs=pairs20(m,p,h,te);g=groups20(m,pairs)
    i,j=pairs.T
    a=np.load(A19/'local/panel.npz')
    w=a['weights'][:,[4,0]]
    full=a['mask'][:,1]
    rows=[];rep=[];log('value',1,3)
    for d in range(2):
        u,o=h[i,0,d],h[j,0,d]
        genus=mask[i,d];last=np.arange(42)[None,:]==end[u,None]
        stem=full[u]&~last&~genus
        need(np.array_equal(full[u],full[o])and np.array_equal(genus,mask[j,d])and not (genus&last).any(),'spans')
        dv=v[u]-v[o]
        need(abs(dv[genus]).max()==0,'causal identical')
        for hh,head in enumerate([14,10]):
            bar=(w[u,hh]+w[o,hh])*.5
            terms=bar[:,:,None]*dv
            ww=(w[u,hh]-w[o,hh])[:,:,None]*(v[u]+v[o])*.5
            pieces=[genus,stem,last,~full[u]]
            component=np.stack([(terms*r[:,:,None]).sum(1)for r in pieces],1)
            byW=np.stack([(ww*r[:,:,None]).sum(1)for r in pieces],1)
            value=component[:,:3].sum(1)
            frac=shares20(value,component[:,:3],g)
            allparts=np.concatenate([component,byW],1)
            actual=a['components'][u,[4,0][hh]].sum(1)-a['components'][o,[4,0][hh]].sum(1)
            shares=shares20(actual,allparts,g)
            for r,label in enumerate(['genus','epithetBeforeEnd','end','other']):
                rows.append(dict(form=['NP','PN'][d],head=head,position=label,n=len(i),genera=len(g),families=len({s[0]for s,a0 in g}),
                    valueOnly=float(frac[0,r]) if r<3 else '',V=shares[0,r],QK=shares[0,r+4],combined=shares[0,r]+shares[0,r+4]))
            y=ci17(frac[:,2])
            rep.append(dict(form=['NP','PN'][d],head=head,last=y[0],lo=y[1],hi=y[2],needPrefix=y[0]<.90))
        log('aligned',d+2,3)
    archive20(E20,addr=addr,orig=orig,pairs=pairs,genus=mask)
    return dict(error=err,gate=any(v['needPrefix']for v in rep),results=rep,unique=len(p)+len(orig)),rows,rep
if __name__=='__main__':stage20(E20,end20,SPEC20)
