"""Diagnostic substitution of known pair means, differences, and treatment. Does not train or select a predictor."""
from p4645_score import *
def run(tag):
    check_write(Y,1<<24)
    p=verified45(tag[0]+'map1');z=np.load(p/'index.npz')
    pred=np.load(p/'predictions.npz')['h14'][z['test']]
    y=centre(np.load(p/'test.npy').astype(float));n=len(y);flip=np.arange(n)^1
    b=y[:,0];d=y[:,7]-b
    b0=pred[:,0];d0=pred[:,7]
    common=lambda v:(v+v[flip])*.5
    M=lambda v:(v-v[flip])*.5
    truth=b.argmax(1);final=y[:,7].argmax(1);changes=truth!=final
    panel=read(Y/'panel.json')['rows'];f=np.array([panel[i]['family']for i in z['pairs'][z['test'],0]])
    out={}
    for bits in range(8):
        u=common(b if bits&1 else b0)+M(b if bits&2 else b0)
        v=d if bits&4 else d0
        first=u.argmax(1);end=(u+v).argmax(1)
        out[str(bits)]=dict(both=int(sum((first==truth)&(end==final)&changes)),incorrect=int(sum((first!=end)&~changes)),start=int(sum(first==truth)),end=int(sum(end==final)),loss=float(cluster(f,sq(u-b)).mean()))
    assert out['7']['both']==changes.sum() and out['7']['incorrect']==0
    out['fraction']=ratio(f,sq(M(b0)-M(b)),sq(b0-b))
    write(Y/(tag+'_components.json'),out);print(out)
if __name__=='__main__':run(sys.argv[1])
