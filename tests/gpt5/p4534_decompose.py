"""Signal sign, amplitude and actual hue-pair errors, with matched species swaps."""
import p4524_base
from p4534_contrast import *
def decompose34(q,log):
    m=panel28(M34);e=panel28(E34);s=panel28(S34);x=e['x'];D=e['D'];T=e['T']
    groups=['primary','strict','strong','shared','same']
    cases=[];rows=[];pan={};report=[]
    for h,scope in enumerate(groups):
        mask=m['scope_'+scope];idx,W=weight34(m,mask)
        X=T[mask,0];Y=T[mask,1]
        rawx=D[mask,0];rawy=D[mask,1]
        def calc(A):return W@agg34(A.mean(1),idx)
        def corr(a,b):return calc(a*b)/np.sqrt(calc(a*a)*calc(b*b))
        row=dict(scope=scope,n=int(mask.sum()),gen=len(W[0]))
        for name,A in [('cosine',corr(X,Y)),('raw',corr(rawx,rawy)),('swapOrder',corr(X,Y[:,::-1])),
             ('taxonOrder',corr(X[:,0,None],X[:,1,None])),('aliasOrder',corr(Y[:,0,None],Y[:,1,None])),
             ('energyRatio',np.sqrt(calc(Y*Y)/calc(X*X))),
             ('trueLeft',calc((rawx>EPS34).astype(float))),('trueRight',calc((rawy>EPS34).astype(float)))]:
            ci21(row,name,A)
        report.append(row)
        for name in ['letters','h12','h20','last28','last34','pooled','carry','output','sameNameOtherOrder']:
            raw,res,u,v=s[name][:,mask];ax=np.stack([u,v],-1)
            for t in range(2):
                R=T[mask,t];P=res[:,t]
                good=signs34(R,P).all(1);wrong=signs34(R,-P).all(1)
                ok=signs34(x[mask,t],ax[:,t]).all((1,2))
                # Forced choice can assign either plant to c or d, requiring both orders.
                signL=x[mask,t,:,0];signR=x[mask,t,:,1]
                head=(signL>EPS34)&(signR< -EPS34)
                onlyOne=((signL>EPS34)&(signR>EPS34))|((signL< -EPS34)&(signR< -EPS34))
                fixedError=onlyOne.all(1)&((signL[:,0]*signL[:,1])>0)
                joint=good&ok
                v0=np.stack([good.astype(float)-wrong,joint,ok.astype(float),fixedError,fixedError&ok,head.all(1),head.all(1)&ok],1)
                z=W@agg34(v0,idx)
                entry=dict(scope=scope,method=name,t=t,n=len(R),oneWrong=int(fixedError.sum()),
                    exactWrong=int((ok&fixedError).sum()),bothRight=int(head.all(1).sum()),exactBoth=int((ok&head.all(1)).sum()))
                for key,A in [('advantage',z[:,0]),('cosine',corr(P,R)),('joint',z[:,1]),('energyRatio',np.sqrt(calc(P*P)/calc(R*R)))]:
                    ci21(entry,key,A)
                rows.append(entry)
                if scope=='primary':
                    pan[name+str(t)]=v0
        log(scope,h+1,len(groups))
    for name in ['pooled','carry','sameNameOtherOrder']:
        for t in range(2):
            v=pan[name+str(t)];cases.append(dict(method=name,t=t,positive=int((v[:,0]>0).sum()),negative=int((v[:,0]<0).sum()),
                    undecided=int((v[:,0]==0).sum()),joint=int(v[:,1].sum())))
    archive20(D34,**pan)
    return dict(results=report,limit='Cosine = equal genus dot of fixed signed D over pairs and orders divided by both rms. Not correlation about empirical mean. Same-hue c vs default d has no assignment truth. oneWrong requires one and the same member loses in both orders. Matched opposition compares prediction to its sign reversal.'),cases,rows
if __name__=='__main__':stage34(D34,decompose34,'After seeing weak MAE. Are sign concordance and residual energy distinct? Equal-genus cosine, same name order baseline, two-order sign advantage over reversing labels and both-sides forced-choice error patterns. Descriptive.',[M34,E34,S34],['p4534_contrast.py','p4534_behavior.py','p4534_prediction.py','p4534_features.py'])
