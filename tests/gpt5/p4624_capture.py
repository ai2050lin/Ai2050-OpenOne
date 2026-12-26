from p4624_base import *
def gradients(h,last,labs):
    with t.no_grad():
        _,x=tap(h);del _
        cache=fwd(x,True,41,.9)
        y=s.score(x,last).cpu().numpy()
    g=backward(x,last,np.arange(len(h)),labs,cache,61,7)
    return y,g
def pack(g,last):
    return t.cat([g[:,:9],g[t.arange(len(g))[:,None],last[:,None]+t.arange(-5,1,device='cuda')]],1).cpu().numpy()
def run():
    d=read(Z/'design.json');v=panel()
    rows=d['rows']+[r for p in v for r in p['rows'][8:16]]
    with t.no_grad():
        x,last=engine.inputs([r['ids'] for r in rows])
        assert s.W==28
        end=t.tensor([r['end']for r in d['rows']]+[d['rows'][i*16+j%4]['end']for i in range(48)for j in range(8)],device='cuda')
        ix=t.arange(len(rows))
        mask=(t.arange(s.W,device='cuda')[None,:]<=end[:,None])&(t.arange(s.W,device='cuda')[None,:]>=9)
        fs=[]
        for j in range(20):
            if j in [0,8,14,19]:
                avg=(x*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
                fs.append(t.stack([avg,x[ix,end],x[ix,last]],1).cpu().numpy())
            if j==19:break
            s.fwd(x,j,36)
            if j%2==0:s.log('early B'+str(j),j*2+2)
        h=x[:768]
        print('prefix max',float((h.view(48,4,4,s.W,-1)[:,:,:,:9]-h.view(48,4,4,s.W,-1)[:,:,:1,:9]).abs().max()))
        assert (h.view(48,4,4,s.W,-1)[:,:,:,:9]-h.view(48,4,4,s.W,-1)[:,:,:1,:9]).abs().max()<.002
        np.save(s.out/'inputs.npy',np.stack(fs))
        np.save(s.out/'h19.npy',h.cpu().numpy())
        cal=d['ids'][:16]
        z=(np.array(cal)[:,None]*16+np.arange(4)).flatten()
        lab=np.array([[1,v[i]['gold']]for i in cal]).repeat(4,0)
    y,g=gradients(h[z],last[z],lab)
    np.savez(s.out/'fit.npz',d=pack(g,last[z]),y=y)
if __name__=='__main__':start24(run)
