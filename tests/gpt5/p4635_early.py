from p4635_base import *
def aligned(x,n):
    j=t.arange(11,device=x.device)[None,:]
    return x[t.arange(len(n),device=x.device)[:,None],(n[:,None]+2-j)%s.W]*(j<n[:,None])[:,:,None]
def restore(z,n):
    r=t.arange(s.W,device=z.device)[None,:]
    j=n[:,None]+2-r
    return z[t.arange(len(n),device=z.device)[:,None],j%11]*((j>=0)&(r>=3))[:,:,None]
def paired(x,n):
    idx=t.arange(len(x)-2,device=x.device).repeat_interleave(2)
    j=t.stack([idx,(len(x)-2)+t.arange(len(idx),device=x.device)%2],1).flatten()
    return x[j],t.full_like(j,3),n[j]+3
@t.no_grad()
def run(doc):
    rr=doc['rows']+doc['refs'];x,last=inp(rr)
    n=t.tensor([r['n']for r in rr],device=x.device)
    mask=mask35(rr)
    feat={};N=len(rr)-2
    for j in range(15):
        if j in (0,8,14):
            feat['x'+str(j)]=t.stack([s.pool(x,mask),x[t.arange(len(n),device=x.device),2+n]],1)[:N].cpu().numpy()
            if j:np.save(s.out/('hs%d.npy'%j),x.cpu().numpy())
        if j==14:break
        if j==8:
            d=x.new_zeros((3,2*N,s.W,s.H))
            comp=t.zeros_like(d)
            check=[]
        with s.layers(j)as ls:
            l=ls[0];y=t.cat([s.block(l,w)for w in x.split(32)])
            if j>=8:
                b,start,stop=paired(x,n);bb=paired(y,n)[0]
                for i in range(0,len(b),32):
                    r=slice(i,i+32);u=slice(i//2,i//2+16)
                    for arm in [1,2,3]:
                        add=(change(l,b[r],start[r],stop[r],arm)-bb[r])[::2]
                        comp[arm-1,u]+=add
                        a,c=jvp(t.stack((b[r][::2],d[arm-1,u])),l)
                        if i==0 and arm==1:check.append(float(abs(a-bb[r][::2]).max()))
                        d[arm-1,u]=c+add
                del b,bb
        x=y
        s.log('early B'+str(j),2+3*j if j<8 else 25+11*(j-7))
    print('check',check)
    assert max(check)<.002 and t.isfinite(d).all()
    k=n[:N].repeat_interleave(2)
    for name,v in [('local',comp),('jet',d)]:
        out=t.stack([aligned(w,k)for w in v])
        np.save(s.out/(name+'.npy'),out.cpu().numpy())
        feat[name]=t.stack((out.sum(2)/k[None,:,None],out[:,:,0]),2).cpu().numpy()
    np.savez(s.out/'feature.npz',**feat)
    write(s.out/'audit.json',dict(error=check,design=sha(J/'design.json')))
if __name__=='__main__':launch35(run)
