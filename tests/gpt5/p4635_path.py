from p4635_base import *
def readj(x,last):
    a,b=x[:,t.arange(len(last),device=x.device),last]
    n=s.net.model.norm
    r=(a.square().mean(-1,keepdim=True)+n.variance_epsilon).reciprocal()
    z=(a*r.sqrt()*n.weight)@s.head.T
    d=((b-a*((b*a).mean(-1,keepdim=True)*r))*r.sqrt()*n.weight)@s.head.T
    size=list(map(len,s.cols))[:11]
    return t.stack([t.stack([u.logsumexp(-1),(u.softmax(-1)*v).sum(-1)]) for u,v in zip(z.split(list(map(len,s.cols)),-1)[:11],d.split(list(map(len,s.cols)),-1)[:11])],-1)
@t.no_grad()
def run(doc):
    n=138
    p=np.load(F/'statepred.npz');idx=p['test'][:n];rr=read(F/'design.json')['rows']
    order=read(F/'test1/audit.json')['ix']
    x,last=inp([{'ids':rr[i]['ids'][0]}for i in idx]);del x
    a=t.from_numpy(np.load(F/'early1/hs14.npy',mmap_mode='r')[2*idx]).cuda()
    e=t.zeros_like(a)
    a[:,:14]+=t.from_numpy(p['pred'][:n]).cuda()
    e[:,:14]=t.from_numpy(np.load(F/'test1/gr.npy')[[order.index(i)for i in idx]]-p['pred'][:n]).cuda()
    points=[0,.5,.5-.5/np.sqrt(3),.5+.5/np.sqrt(3)]
    z=t.stack([t.stack([a+c*e,e])for c in points],1).flatten(1,2)
    base=t.cat([a,a+e,a+.51*e,a+.49*e])
    magn=[]
    for j in range(14,40):
        with s.layers(j)as ls:
            for b in z.split(20,1):b.copy_(jvp(b,ls[0]))
            for b in base.split(32):b.copy_(s.block(ls[0],b))
        magn.append(z[1,t.arange(n,device='cuda'),last].norm(dim=-1).cpu().numpy())
        s.log('path B'+str(j),3+int((j-13)*3.6))
    jets=readj(z,last.repeat(4)).reshape(2,4,n,11).cpu().numpy()
    truth=s.score(base,last.repeat(4))[:,:11].reshape(4,n,11).cpu().numpy()
    score=np.load(F/'transfer1/y.npy')[[2,3],:n]
    err=max(abs(truth[:2]-score).max(),abs(jets[0,0]-score[0]).max())
    fd=(truth[2]-truth[3])/.02
    chk=float(np.linalg.norm(fd-jets[1,1])/np.linalg.norm(jets[1,1]))
    print(err,chk);np.savez(s.out/'raw.npz',jets=jets,truth=truth,magn=magn,idx=idx)
    assert err<.002 and chk<.04
    fam=np.array([rr[i]['group']for i in idx])
    true=score[1].astype(float)-score[0];d=jets[1].astype(float)
    est=np.stack([true*0,d[0],d[1],d[2:].mean(0)])
    out=dict(error=float(err),fd=chk,methods=['zero','start','center','GL2'])
    for k in ['Y','third','all']:
        def extract(v):
            if k=='Y':return v[...,10]-v[...,9]
            if k=='third':return v[...,10]-v[...,np.arange(n),score[0,:,:9].argmax(-1)]
            return v-v.mean(-1,keepdims=True)
        w=(extract(est)-extract(true))**2
        if k=='all':w=w.mean(-1)
        out[k]=dict(rms=np.sqrt(cluster(fam,w.T).mean(0)).tolist(),gain=[relative(fam,v,w[0])for v in w],overStart=relative(fam,w[3],w[1],.05/3))
    write(s.out/'summary.json',out)
if __name__=='__main__':launch35(run)
