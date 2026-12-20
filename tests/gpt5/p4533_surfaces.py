"""Compile the information visible in one panel only. One rival register per panel."""
import p4524_base
from p4533_base import *
from collections import Counter
NAMES33=['spelling','mean','native','tokensOnly']
K33=SPELL32+['span0','span12','span20','twoHeads','z33','late12','late20']
def make33(a,b,k,v,m,sim,weights,words):
    u=m['u'];cols=m['bg'][v,b-164]
    roles=np.flatnonzero(np.arange(3)!=k)
    own=u[roles][:,a]
    refs={};X={};Y={}
    # Only the chosen background view is indexed. No query side of any target.
    for key in K33:
        s=sim[key]
        # Pairwise reference agreement, same and opposite prompt orders.
        d=s[roles[0],a[:,None,None],np.arange(2)[None,:,None],own[1,:,None,:]]
        Y[key+'_avg']=d.mean((1,2));Y[key+'_min']=d.min((1,2))
        x=np.stack([s[g,a[:,None,None,None],np.arange(2)[None,:,None,None],cols[None,None,:,:]]for g in roles]).max(2)
        high=x.max(0);low=x.min(0)
        refs[key]=(high,low)
        X[key+'_avg']=high.mean(2);X[key+'_min']=low.min(2)
        X[key+'_crowd']=high.mean(2)-high.mean((0,2))[None,:]
    n=len(a);g=len(b)
    prices={}
    for name in NAMES33:
        w=weights[name];L=np.full((n,g,2),w[0])
        for t,key in enumerate(METHODS32[name]):
            first,second=refs[key]
            L+=w[2*t+1]*first.astype(float)+w[2*t+2]*second.astype(float)
        Z=L-np.logaddexp(0.,logsumexp(L,axis=0))
        M=Z.max(2);prices[name]=M
        X[name+'_logmax']=M;X[name+'_logmin']=Z.min(2)
        X[name+'_margin']=M-rivals31(M)
        Y[name+'_nearest']=M.max(1);Y[name+'_ten']=np.partition(M,-10,axis=1)[:,-10:].mean(1)
        Y[name+'_mass']=logsumexp(M,axis=1)
    # Candidate string frequency proxies use only allowed names within this panel.
    seq=[words[j].lower().split()for j in np.r_[cols[:,0],own[:,:,0].ravel()]]
    for side,i in [('prefix',0),('suffix',-1)]:
        counts=Counter(x[i]for x in seq)
        freq=np.log([counts[x[i]] for x in seq])
        X[side+'_frequency']=np.broadcast_to(freq[None,:g],(n,g))
        Y[side+'_frequency']=freq[g:].reshape(2,n).mean(0)
    return X,Y,prices

def arrays33():
    s=panel28(S32);t=panel28(T32);w=panel28(F32)
    return {key:(s if key in s else t)[key]for key in K33},{n:w[n+'_coef']for n in NAMES33},[v['name']for v in docs31()]
def surfaces33(q,log):
    m=panel28(M33);p={};cases=[];rows=[];args=arrays33()
    for side in SIDES33:
        a,b=panels33(m,side);X=[];Y=[];L=[]
        for k in range(3):
            for v in range(2):
                x,y,pri=make33(a,b,k,v,m,*args)
                X.append(np.stack(list(x.values()),-1))
                Y.append(np.stack(list(y.values()),-1))
                L.append(np.stack(list(pri.values()),-1))
                cases.append(dict(side=side,k=k,v=v,n=len(a),m=len(b),min=float(L[-1].min()),max=float(L[-1].max())))
                log(side,len(cases),12)
        for name,data in [('X',X),('Y',Y),('L',L)]:
            D=np.stack(data);need(np.isfinite(D).all(),'finite')
            p[side+name]=D;rows.append(dict(side=side,array=name,shape=str(D.shape)))
    p.update(Xkeys=np.array(list(x)),Ykeys=np.array(list(y)),Lkeys=np.array(list(pri)))
    archive20(A33,**p)
    return dict(X=list(x),Y=list(y),L=list(pri),limit='Per panel only. Each opposite-background price is reserved for scoring or dev labels. Visible prices are algebraic controls. No hidden target outcome in features. Prior P4532 coefficients and centering use development only.'),cases,rows
if __name__=='__main__':stage33(A33,surfaces33,'Make 6 disjoint views per side. For each support feature, higher and lower agreement and relative crowding. Whole name, token late interaction, lexical similarity, frequency, native and reference-only summaries. Store exact prices separately.',[M33])
