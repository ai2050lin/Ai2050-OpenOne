"""Post-hoc identity: separate scale mismatch and the remaining angular penalty."""
from p4698_score import *
def compute(arms,pfx):
    base=arms[pfx+'base']
    def get(k):return center(arms[pfx+k].astype(float)-base).reshape(len(groups),-1,4,11)[:n]
    y=get('dynamic')
    pool=lambda v:agg(v.mean(2))
    en=pool(sq(y))
    def costs(k):
        x=get(k)
        norm=np.sqrt(pool(sq(x))/en)
        cosine=pool((x*y).sum(-1))/(en*norm)
        scale=(norm-1)**2
        angle=2*norm*(1-cosine)
        assert np.allclose(scale+angle,pool(sq(x-y))/en,atol=1e-6)
        return norm,cosine,scale,angle
    a=costs('end12');b=costs('end6')
    amp=a[2]-b[2];ang=a[3]-b[3]
    raw=pool(sq(y-get('end12'))-sq(y-get('end6')))
    assert np.allclose(amp+ang,raw/en,atol=1e-6)
    return (amp,ang,raw,amp+ang),[dict(f=k,ratio12=a[0][0][k],cos12=a[1][0][k],ratio6=b[0][0][k],cos6=b[1][0][k],scale=amp[0,k],angle=ang[0,k])for k in range(en.shape[1])]
def run(tag):
    a=np.load(R/tag[0]/'arms.npz')
    natural,rows=compute(a,'');swap,sw=compute(a,'swap')
    data={}
    for key,v,w in zip(['scale','angularCost','rawNumerator','W'],natural,swap):
        matched=(v[:,[19,23]]-v[:,[16,20]]).mean(1)
        reversed=(w[:,1::2]-w[:,::2]).mean(1)
        data[key]=dict(diagonal=ci(v[:,22]-v[:,16]),state=ci((matched-reversed)/2),cache=ci((matched+reversed)/2))
    write(R/f'{tag}_geometry.json',dict(natural=rows,swap=sw,parts=data))
    print(tag,{k:[round(s[0],4)for s in v.values()]for k,v in data.items()})
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:run(tag)
