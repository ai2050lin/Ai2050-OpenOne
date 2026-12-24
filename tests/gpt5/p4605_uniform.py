"""Global diagnostic control. The same eleven offsets apply to every plant in each replica."""
from p4605_learn import *
def run(tag):
    raw=np.load(ok5(tag)/'scores.npz')
    sel,pairs,z,*_=ids5();gold=np.array([p['gold']for p in pairs])
    result={}
    for k,n in methods:
        label=k+str(n);p0=['right0','wrong0','none0'][pos(k)]
        ref=rel(np.repeat(raw['none0'][:,None],2,axis=1)).argmax(-1)
        base=rel(np.repeat(raw[p0][:32,None],2,axis=1)).astype(float)
        y=rel(np.stack([raw[name(k,n,j)][:32]for j in range(2)],1))
        ix=np.arange(32);d=y-base
        gain=d[ix,:,0,z]-d[ix,:,0,gold]
        # Least squares for global change in target-vs-original margins, even when a target is itself an old colour.
        M=np.eye(11)[z]-np.eye(11)[gold]
        offs=np.linalg.lstsq(M,gain,rcond=None)[0].T
        out=(base+offs[None,:,None]).argmax(-1)
        ok=out==z[:,None,None];bad=out!=ref;strict=ok[:,:,target].all(-1)&~bad[:,:,protected].any(-1)
        result[label]=dict(offset=offs.tolist(),target=float(ok[:,:,target].mean()),damage=float(bad[:,:,protected].mean()),
             directions=int(strict.sum()),both=int(strict.all(1).sum()))
        print(label,*(round(result[label][v],4)for v in ('target','damage','directions','both')))
    save(U/'uniform.json',result)
if __name__=='__main__':run(sys.argv[1])
