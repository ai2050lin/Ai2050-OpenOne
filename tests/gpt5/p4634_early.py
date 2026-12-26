from p4634_extra import *
@t.no_grad()
def run(rr):
    n=len(rr);rr=combined()['rows'];check_write(F,9<<30)
    x,last,start,stop=inputs(rr);r=t.arange(s.W,device=x.device)[None,:]
    mask=((r>=start[:,None])&(r<stop[:,None])).unsqueeze(-1)
    def feat(x,a,b,msk):
        return t.stack([(x*msk).sum(1)/(msk.sum(1)),x[t.arange(len(x),device=x.device),b-1]],1)
    pack={}
    for j in range(14):
        if j in (0,8):
            pack['x'+str(j)]=feat(x[1:2*n:2],start[1:2*n:2],stop[1:2*n:2],mask[1:2*n:2]).cpu().numpy()
        if j==8:
            np.save(s.out/'hs8.npy',x.cpu().numpy())
            z=t.zeros((3,n,2,x.size(-1)),device=x.device,dtype=x.dtype)
        with s.layers(j)as ls:
            l=ls[0]
            for i in range(0,len(x),32):
                sl=slice(i,i+32);h=x[sl]
                b=s.block(l,h)
                if j>=8 and i<2*n:
                    ii=slice(i,min(2*n,i+32));sel=slice(i//2,min(n,i//2+16))
                    for k in [1,2,3]:
                        d=(change(l,x[ii],start[ii],stop[ii],k)-b[:len(x[ii])])[::2]
                        z[k-1,sel]+=feat(d,start[ii][::2],stop[ii][::2],mask[ii][::2])
                h.copy_(b)
        s.log('natural B'+str(j),int(94*(j+1)/14))
    err=float((x[::2][[i for i,o in enumerate(rr)if not o['frame']and not o['tf']]]-x[0]).abs().max())
    print('copy check',err);assert err<.002
    np.save(s.out/'hs14.npy',x.cpu().numpy())
    np.savez(s.out/'features.npz',**pack,z=z.cpu().numpy())
    write(s.out/'audit.json',dict(n=len(rr),error=err,design=sha(F/'combined.json')))
if __name__=='__main__':launch34(run)
