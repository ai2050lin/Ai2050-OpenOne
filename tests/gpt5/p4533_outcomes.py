"""After prediction freeze only: independently extract the held views and truth."""
import p4524_base
from p4533_forecast import *
from p4532_forecast import N32
def outcomes33(q,log):
    m=panel28(M33);s=panel28(A33);r=readcsv16(M31);p={};cases=[];rows=[];ex=panel28(V32)
    for step,side in enumerate(SIDES33):
        a,b=panels33(m,side);n=len(a);v=s[side+'L']
        j=np.arange(n);maxError=0.;native=[]
        for h,name in enumerate(s['Lkeys']):
            L=panel28(F32)[str(name)];vals=[]
            for k in range(3):
                for t in range(2):
                    ix=m['bg'][t,b-164].ravel()
                    x=L[k][np.ix_(a,ix)];P=np.exp(x);P/=1+P.sum(0)
                    y=np.log(P.reshape(n,len(b),2).max(2));vals.append(y)
                    maxError=max(maxError,float(abs(y-v[cell33(k,t),:,:,h]).max()))
            if name=='native':native=np.stack(vals)
        need(maxError<1.e-10,'replay')
        positive=labels33(a,m);p[side+'Positive']=positive
        truth=native[np.arange(6)^1];p[side+'Truth']=truth
        same=m['gen'][a,None]==m['gen'][b]
        p[side+'Same']=same
        if side=='evaluation':
            high=np.exp(truth.max(2).reshape(3,2,n).max(1))
            need(abs(high-ex['native_competition'][2]).max()<1e-12,'P4532')
            original=panel28(N32)['margin'][a].T
            need(np.array_equal(positive[:,:,1],original),'natural')
        for h,y in enumerate(truth):
            top=y.argmax(1);M=y.max(1)
            tied=M-np.partition(y,-2,axis=1)[:,-2]<=1e-7
            bad=M>=positive[h//2,:,0]-1e-7
            rows.append(dict(side=side,h=h,n=n,choices=len(b),replay=maxError,truthTie=int(tied.sum()),
                 same=int(same[j,top].sum()),harm=int(bad.sum()),different=len(set(top))))
            for g,i in enumerate(a):
                cases.append(dict(side=side,h=h,code=r[i]['code'],rival=r[b[top[g]]]['code'],same=bool(same[g,top[g]]),
                    tie=bool(tied[g]),score=np.exp(M[g]),own=np.exp(positive[h//2,g,0]),colorMargin=positive[h//2,g,1],
                    conflict=bool(bad[g]),six=bool(r[i]['six']=='True')))
        log(side,step+1,2)
    archive20(E33,**p)
    return dict(forecast=check33(F33),limit='Worst rival on other name compared with weaker of two queries of held primary target name. Conflict = rival at least as strong up to 1e-7 log tolerance. Never equate with actual editing or flower output.'),cases,rows
if __name__=='__main__':stage33(E33,outcomes33,'Opposite background maximum independently recovered from old logits. Compare with primary positive, not additional historical synonyms. Full 2-view background checked against P4532.',[M33,A33,F33],['p4533_forecast.py','p4533_surfaces.py'])
