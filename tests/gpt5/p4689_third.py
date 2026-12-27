"""Supplementary decomposition of observed mistakes. Uses true ranks only for scoring."""
from p4689_review import *
def run(tag,field):
    rows,y,p=load(tag,field)
    answer={}
    for f in [1,2]:
        i=np.array([k for k,r in enumerate(rows)if r['frame']==f])
        j=i-2*f
        y0=y[j,0];y1=y[i,0];p0=p['14'][j,0];p1=p['14'][i,0]
        w,s=y0.argsort(-1)[:,[-1,-2]].T
        t,u=y1.argsort(-1)[:,[-1,-2]].T
        a=p0.argmax(-1);b=p1.argmax(-1)
        fp=(a!=b)&(w==t)
        fn=(a==b)&(w!=t)
        rev=(b!=t)&(b==u)
        third=(b!=t)&(b!=u)
        exact=(w!=t)&(a==w)&(b==t)
        masks=dict(real=w!=t,realOutsideOriginalTwo=(t!=w)&(t!=s),realSecond=t==s,
            wrongSecond=rev,wrongOther=third,wrong=b!=t,exact=exact,
            FP=fp,fpInitialRight=fp&(a==w),fpInitialRightOther=fp&(a==w)&third,
            fpInitialWrong=fp&(a!=w),FN=fn,fnOutside=fn&(t!=w)&(t!=s))
        assert np.array_equal(third|rev,b!=t)
        result={k:int(v.sum())for k,v in masks.items()}
        result['n']=len(i)
        result['topPredicted']=dict(collections.Counter(colors[r]for r in b))
        result['topReal']=dict(collections.Counter(colors[r]for r in t))
        answer[f]=result
    write(B/f'{tag}_{field}_third.json',answer)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:
        for field in ['food','plant']:run(tag,field)
