"""Error localization only, using measured outputs AFTER forecast evaluation."""
from p4698_score import *
def run(tag):
    a=np.load(R/tag[0]/'arms.npz')
    b=np.load(R/tag[0]/'blind.npz')
    fmt=lambda v:center(v).reshape(56,24,4,11)[:40,:16].reshape(-1,11)
    x=fmt(a['base']);h=fmt(b['jointBase'])
    j=np.arange(len(x))^1
    y=x[j];p=h[j]
    z=fmt(a['dynamic']);r=z-y
    f=fmt(b['joint']);u=f-p
    mask=gap(y)<=1
    t=mask&(win(z)!=win(x))&(win(z)!=win(y))&(win(x)!=win(y))
    nz=mask&(win(z)!=win(x))
    variants={'direct':p,'joint':f,'knownSupply':y+u,'knownCorrection':p+r,'supplyOnly':y,'both':z}
    def counts(pred):
        v=win(z)==win(pred)
        dominant=np.arange(len(x))
        margin=lambda q:q[dominant,win(z)]-q[dominant,win(y)]
        return dict(end=int(v[mask].sum()),flip=int(v[nz].sum()),third=int(v[t].sum()),
                    marginMAE=float(abs(margin(z)-margin(pred))[t].mean()),
                    thirdOverDon=int((margin(pred)[t]>0).sum()))
    stats={k:counts(val)for k,val in variants.items()}
    write(R/f'{tag}_oracle.json',stats);print(tag,[(k,v['flip'],v['third'])for k,v in stats.items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
