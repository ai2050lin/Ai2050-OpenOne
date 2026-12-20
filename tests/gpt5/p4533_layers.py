"""Cross-alias rivals, layer by layer. One similarity rule, no refitting."""
import p4524_base
from p4533_score import *
POS33=[(0,'name'),(2,'joint'),(3,'last')]
def vectors33(raw):
    # Average the unit vectors from the two question orders, retaining a common scale.
    z=unit23(B17(raw))
    return unit23(z.reshape(-1,2,5120).mean(1))
def risk33(X,m,ids,b):
    u=m['u'][:,ids,0]//2;bg=m['bg'][:,b-164,0]//2
    keys=X[u]
    sim=X[bg.reshape(-1)]@keys.reshape(-1,5120).T
    sim=sim.T.reshape(3,len(ids),2,len(b))
    return np.stack([(sim[(k+1)%3,:,v]+sim[(k+2)%3,:,v])*.5 for k in range(3)for v in range(2)])
def layers33(q,log):
    m=panel28(M33);E=panel28(E33);pan={};score=[];rows=[];cases=[]
    mask={};truth={};used={}
    for side in SIDES33:
        ids,b=panels33(m,side)
        used[side]=(ids,b);truth[side]=E[side+'Truth'];sg=E[side+'Same']
        mask[side]=(np.ones_like(sg),sg)
    for l in range(35):
        check_write(L33,2**30)
        for pos,name in POS33:
            X=vectors33(fetch30(m['origin'],l,pos))
            for side in SIDES33:
                ids,b=used[side];Z=risk33(X,m,ids,b)
                allhit=[]
                for label,U in zip(['all','genus'],mask[side]):
                    ok=U.sum(1)>=2
                    win,five,rank,y,tie=metric33(Z[:,ok],truth[side][:,ok],U[ok])
                    row=dict(side=side,position=name,layer=l,scope=label,n=int(win.size),hit=int(win.sum()),
                        five=int(five.sum()),median=float(np.median(rank)),joint=int(win.all(0).sum()))
                    cases.append(row)
                    if label=='all':allhit=win
                    pan[side+label+name+str(l)]=rank.astype(np.int16)
                if side=='development':score.append((int(allhit.sum()),l,name))
        if l%2==0:log('hs'+str(l),l+1,35)
    # Fixed tie break: earliest layer, then name, joint, last.
    F=panel28(F33);a,b=used['evaluation'];sg=mask['evaluation'][1]
    for method in ['overall','name','joint','last']:
        cnt,l,name=max((z for z in score if method=='overall'or z[2]==method),key=lambda z:z[0])
        for label,U in zip(['all','genus'],mask['evaluation']):
            region=U.sum(1)>=2;W=family33(a[region])
            L=truth['evaluation'][:,region]
            valid=np.where(U[region][None],L,-np.inf)
            unique=valid.max(2)>np.partition(valid,-2,axis=2)[:,:,-2]+1e-7
            def value(t):
                z=pan['evaluation'+label+name+str(t)]
                return ((z==1)&unique).mean(0)
            x=value(l)
            row=dict(method=method,selectionDevHits=cnt,position=name,layer=l,scope=label,hit=int(round(x.sum()*6)),n=int(6*len(x)))
            ci21(row,'hitRate',W@x)
            for base in ['spelling','native','mixed','mean']:
                ok=metric33(F[base][:,region],L,U[region])[0]
                ci21(row,base,W@(x-ok.mean(0)))
            ci21(row,'vs0',W@(x-value(0)))
            rows.append(row)
    archive20(L33,**pan)
    return dict(limit='At each readout, normalize full states, average two orders and normalize again. Equal weight on two allowed references. Last at hs0 is constant. Development top1 only for selection. No use of test scores for choice. P4532 external score depends on intermediate and late layers, so matching it is not causal localization.'),cases,rows
if __name__=='__main__':
    stage33(L33,layers33,'Equal mean cosine to visible rival. Name end, first joint position and prompt end, all hs0..34. Choose best global top1 on development (earliest, name then joint then last). Compare held choice to embedding, spelling, mean, native carry and mixed, full and genus conditional. Diagnostic curves only.',[M33,F33,E33,S33],['p4533_score.py'])
