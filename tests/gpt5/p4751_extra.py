"""Descriptive post hoc specificity checks. Cluster resample pairs, report row estimates."""
from p4751_score import *
import re
def check(k):
    rows=read(R/(k+'.json'))['test']
    y=np.load(R/k/'test.npz')['logits'].reshape(2,19,1024,15)[...,:11].astype(float)
    hit=y.argmax(3)==np.array([r['gold']for r in rows])
    clean,eq,eqd=eligible(rows)
    good=hit[0,0].reshape(-1,4).all(1).repeat(4)
    l=np.array([len(r['N']) for r in rows]);match=clean&eqd
    grams=[]
    for r in rows:
        w=re.sub('[^a-z]','',r['name'].lower())
        grams.append({w[i:i+3]for i in range(len(w)-2)})
    clear=np.array([not(g&(grams[i^1]|grams[i^3]))for i,g in enumerate(grams)])
    strict=match&(l==l[np.arange(len(rows))^1])
    e=energy(y-y[:,:1]).mean(0)
    a=e[14]-e[13];b=e[16]-e[15]
    direct=energy(y[:,15:17]-y[:,13:15]).mean(0)
    # Expand E(d+u)-E(d)=E(u)+2<d,u> in the 55-margin metric.
    i,j=np.triu_indices(11,1)
    g=y[:,:,:,i]-y[:,:,:,j]
    dot=2*((g[:,13:15]-g[:,:1])*(g[:,15:17]-g[:,13:15])).mean((0,3))
    np.testing.assert_allclose(a-b,direct[0]-direct[1]+dot[0]-dot[1],atol=1e-10)
    vals=np.stack([a,b,a-b,direct[0]-direct[1],e[10]-e[12],e[18]-e[17],dot[0]-dot[1]],1)
    out={}
    for name,m in dict(matched=match,allLengths=strict,matchedCorrect=match&good,strictCorrect=strict&good,
            noTrigram=match&clear,noTrigramCorrect=match&clear&good,all=l>0).items():
        sums=(vals*m[:,None]).reshape(-1,4,7).sum(1);counts=m.reshape(-1,4).sum(1)
        j=np.where(counts)[0]
        if not len(j):out[name]={'n':0};continue
        w=dict(n=int(m.sum()),pairs=len(j),est=vals[m].mean(0).tolist())
        if len(j)>=20:
            freq=np.random.default_rng(4751).multinomial(len(j),np.ones(len(j))/len(j),size=10000)
            w['interval95']=np.quantile(freq@sums[j]/(freq@counts[j])[:,None],[.025,.975],axis=0).T.tolist()
        out[name]=w
    return out
if __name__=='__main__':
    write(R/'specificity.json',dict(columns=['gapIntact','gapBroken','gapLost','directTrueMinusFalse','nativeVminusRoPE','fixFirstMinusFixLast','crossTrueMinusFalse'],
          models={k:check(k)for k in MODELS}))
