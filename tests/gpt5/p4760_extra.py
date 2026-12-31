"""Post hoc diagnostics. Separate the first distinguishable token and keep semantic item provenance."""
from p4760_score import *
def extra(k):
    f,lp,m=phrases(k)
    ids=f['tokens'].reshape(N,2,-1)
    assert np.all((ids[:,0]!=ids[:,1]).any(-1))
    first=(ids[:,0]!=ids[:,1]).argmax(-1)
    q=np.arange(N)
    onset=lp[:,q,0,first]-lp[:,q,1,first]
    y=m['full'][:,test]
    h=np.load(R/k/'h8.npy').astype(float)
    a,b=h[:,1].reshape(2,-1,2,2,h.shape[-1])
    x=a[:,:,0]-a[:,:,1];w=b[:,:,0]-b[:,:,1]
    val={}
    for name,u in [('word',x),('work',w),('diff',x-w)]:
        v=unit(u[:,0])@unit(u[:,1]).T
        ss=np.diag(v)
        val[name]=dict(cos=ci(ss),rank1=int((v.argmax(1)==np.arange(len(v))).sum()),
            minusAllFoils=ci(ss-(v.sum(1)-ss)/(len(v)-1)),
            wrongOrientation=int((ss<=0).sum()))
    ed=np.load(R/k/'edits.npz')['delta'].astype(float)
    ratio=np.linalg.norm(ed[[6,7]][:,test],axis=-1)/np.linalg.norm(ed[1,test],axis=-1)
    lengthsBack=ratio.reshape(2,-1,2).mean(-1)
    # ||d + r|| / ||d|| = sqrt(2 - 2 cos(d,-r)) for equal norm. Match this to original directions.
    for i,reference in enumerate((x[:,0],w[:,1])):
        np.testing.assert_allclose(lengthsBack[i],np.sqrt(2-2*(unit(reference)*unit(x[:,1])).sum(1)),atol=.0001)
    val['remaining']=dict(same=ci(lengthsBack[0]),work=ci(lengthsBack[1]),closer=int((lengthsBack[0]<lengthsBack[1]).sum()),fartherThanDamage=int((lengthsBack[0]>1).sum()))
    contrast=np.sum(unit(x[:,1])*unit(w[:,1]),1)
    val['other']=ci(contrast);val['discrimination']=ci((unit(x[:,1])*unit(x[:,0])).sum(1)-contrast)
    lengths=f['mask'].sum(-1).reshape(N,2)
    eq=(lengths[:,0]==lengths[:,1]).reshape(-1,4).all(1)
    p=rows()
    family=[]
    for g in range(N//4):
        j=2*g
        v=y[:,j:j+2];mean=v.mean(1);r=p[g*4:g*4+4]
        family.append(dict(word=r[0]['word'],topics=[a['scene']for a in r],both=m['full'][0,g*4:g*4+4].min()>0.,
          rawCos=float((unit(x[g,1])*unit(x[g,0])).sum()),specificCos=float((unit(x[g,1]-w[g,1])*unit(x[g,0]-w[g,0])).sum()),
          loss=float(mean[0]-mean[1]),blocked=float(mean[2]-mean[3]),C=float(mean[2]-mean[3]-mean[0]+mean[1]),
          distance=float(lengthsBack[0,g]),kv=float(mean[4]-mean[1]),across=float(mean[6]-mean[1]),adv=float(mean[6]-mean[7])))
        family[-1]['both']=bool(family[-1]['both'])
    spread=(y[0]-y[1]).reshape(-1,2).mean(1)
    gains=(y[6]-y[7]).reshape(-1,2).mean(1)
    return dict(far=measures(m['full'],test,lengthsBack[0]>1),onset=measures(onset),suffix=measures(m['body']-onset),period=measures(m['full']-m['body']),
        equal=measures(m['full'],test,eq),sharedFirst=int((first[test]>0).sum()),direction=val,family=family,
        positiveDamage=int((spread>0).sum()),positiveRepair=int((gains>0).sum()))
if __name__=='__main__':
    for k in sys.argv[1:] or MODELS:
        z=extra(k)
        write(R/f'{k}_extra.json',z)
        print(k,'onset, suffix, stop',*[round(z[n]['ci']['open'][0],4)for n in ['onset','suffix','period']],z['equal']['n'],z['direction']['discrimination'])
