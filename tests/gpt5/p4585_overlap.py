"""Exploratory comparison of forward-write bases with B13 parameter updates. CPU only."""
from p4585_effects import *
def link():
    m=jsonread(MAT)
    keep=np.array([all(not z['train']for z in m['examples'][i])for i in m['selected']])
    def read(f):return t.load(f,weights_only=True,map_location='cpu')
    t.manual_seed(4585)
    basis={'S':read(TR/'basis.pt')['U'],'E':read(R83/'axis1/local/basis.pt')['U']}
    for i in range(4):
        basis['random'+str(i)]=t.linalg.qr(t.randn(5120,256)).Q
    a,g=read(GR/'B13D.pt')
    need(a.shape[0]==52,'N')
    state=read(verify85('train1')/'adapter3.pt')
    full=t.from_numpy(un(np.load(DEV/'s12.npy')))-t.from_numpy(un(references('h8')))
    full-=full.mean(0)
    norm=full.square().sum()
    result={}
    for label,U in basis.items():
        def inner(A,B):return ((A@A.transpose(1,2))*(B.transpose(1,2)@B)).sum((1,2))
        d=result[label]=dict(devEnergy=float((full@U).square().sum()/norm))
        for j,key in enumerate(['g',*ARMS85]):
            if j==0:A,B=a,g.transpose(1,2)
            else:A,B=[state[k][(j-1)*52:j*52]for k in ['A','B']]
            P=U.T@B
            energy=inner(A,P)/inner(A,B)
            def effect(i,b):
                return ((a[i]@A.transpose(1,2))*(g[i]@b)).sum((1,2))
            x=t.arange(52)
            b=U@P
            src,neigh=effect(x,B),effect(x^1,B)
            srcP,neighP=effect(x,b),effect(x^1,b)
            q={}
            for subset,filt in [('all',np.ones(26,bool)),('outside',keep)]:
                filt=t.from_numpy(filt).repeat_interleave(2)
                avg=lambda z:float(z[filt].mean())
                q[subset]=dict(energy=avg(energy),target=avg(srcP)/avg(src),neighbor=avg(neighP)/avg(neigh),contrast=avg(srcP-neighP)/avg(src-neigh))
            if j==0:need(t.allclose(src,inner(A,B),rtol=2.e-4,atol=1.e-4) and t.allclose(srcP,inner(A,P),rtol=2.e-4,atol=1.e-4),'self')
            d[key]=q
        print(label,d['devEnergy'],d['g']['outside'],d['svd_sci']['outside'])
    save(R85/'overlap.json',result)
if __name__=='__main__':link()
