"""Conditional atlas for each of the sixteen native units and fixed-head transfer tests."""
from p4785_stats import *
def main():
    valid=~np.isin(slot,read(R/'audit.json')['excluded'])
    pred=dict(np.load(R/'prediction.npz'))
    u=[];b=[];d=[];ctrl=[];atlas=[];A=read(C/'arms.json')
    for kind in ['word','code']:
        pp=list(stream(kind));arms=A[kind];j=arms.index
        if not pp:continue
        ids=np.concatenate([p['index']for p in pp])
        cat=lambda k:np.concatenate([p[k]for p in pp],axis=1)
        gate=cat('gate');up=cat('up');z=cat('z');op=np.concatenate([p['option']for p in pp]).astype(float)
        i=np.arange(len(ids));mar=op[i,:,idx[ids]]-op[i,:,idx[ids]^1];pos={k:i for i,k in enumerate(ids)}
        for k,unit in enumerate(units):
            m=valid[ids];x=ids[m]
            for a in ['clean','off8','off24','off27','offPair','wrong24','wrong27','lockPair']+(['swap24','swap27','same24','same27']if kind=='code'else []):
                h=j(a);g=gate[h,m,k];v=up[h,m,k];val=z[h,m,k];dz=val-z[0,m,k];y,l,t=ci(dz,x)
                u.append(dict(kind=kind,node=unit,frozen='P4776'if k<8 else 'control',arm=a,n=len(x),gate=g.mean(),up=v.mean(),
                    product=val.mean(),change=y,lo=l,hi=t,absChange=ci(abs(dz),x)[0],upReversal=int((v*up[0,m,k]<0).sum())))
            for a in ['mean','h0','h8','h14','h17']:
                f=pred[a][x,k];targ=z[0,m,k];intr=abs(f-targ)
                atlas.append(dict(kind=kind,node=unit,feature=a,n=len(x),mae=ci(intr,x)[0],rmse=ci(intr**2,x)[0]**.5,
                                  sameSign=int((f*targ>0).sum())))
        for name,p in [('pred1','zero1'),('pred8','zero8'),('cutPred','off8')]:
            for arm in [p,name]:
                lp=op[i,j(arm),idx[ids]]-np.concatenate([p0['lse']for p0 in pp])[:,j(arm)]
                ref=op[i,0,idx[ids]]-np.concatenate([p0['lse']for p0 in pp])[:,0]
                m=valid[ids];y,l,h=ci((lp-ref)[m],ids[m])
                ctrl.append(dict(kind=kind,arm=arm,n=int(m.sum()),changeInLogProbability=y,lo=l,hi=h))
        if kind!='code':continue
        # Strictly paired changes of schedule for the same test question, keeping the answer fixed.
        paired=np.array([r for r,k in enumerate(ids)if valid[k] and same[k] and k+(18 if schedule[k]==0 else -18)in pos],int)
        counter=np.array([pos[ids[r]+(18 if schedule[ids[r]]==0 else -18)]for r in paired],int)
        if len(paired):
            assert np.array_equal(idx[ids[paired]],idx[ids[counter]])
            for arm in ['off24','off27','swap24','swap27','same24','same27','wrong24','wrong27']:
                eff=mar[:,0]-mar[:,j(arm)];x=ids[paired];a,l,h=ci(eff[paired]-eff[counter],x)
                b.append(dict(arm=arm,pairs=len(x),frames=frame(x),sameLoss=ci(eff[paired],x)[0],
                            differentLoss=ci(eff[counter],x)[0],sameMinusDifferent=a,lo=l,hi=h))
        for tag in ['24','27','Pair']:
            a=mar[:,j('same'+tag)];m=valid[ids];x=ids[m]
            for name,y in [('rule',a-mar[:,j('swap'+tag)]),('speaker',a-mar[:,j('wrong'+tag)]),('baseline',mar[:,0]-a),
                           ('speakerMinusRule',mar[:,j('swap'+tag)]-mar[:,j('wrong'+tag)])]:
                v,l,h=ci(y[m],x);d.append(dict(head=tag,comparison=name,n=len(x),frames=frame(x),value=v,lo=l,hi=h))
    for k,q in [('native',u),('units',atlas),('matchedSchedule',b),('heads',d),('logProbability',ctrl)]:table(k,q)
if __name__=='__main__':main()
