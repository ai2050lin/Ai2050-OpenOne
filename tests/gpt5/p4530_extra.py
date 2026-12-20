"""Does a raw trajectory feature actually add separation? Same supervised QR budget and held names."""
import p4524_base
from p4530_base import *
def score30(R,owner):
    # shape M x (every recorded alias and outside prompt). Add the ideal interpolation constraints.
    pos=[];safe=[];wins=[]
    for i in range(len(R)):
        t=owner==i
        pos.append(min(1.,float(R[i,t].min())))
        safe.append(float(abs(R[i,~t]).max()))
        wins.append(bool((R[i,t]>np.delete(R[:,t],i,axis=0).max(0)+1e-7).all()))
    return np.stack((pos,safe,wins))
def dominate30(V,owner,sub):
    # Simultaneous nonnegative excess on all scores for some positive/negative pair.
    answer=[]
    for i in range(164):
        p=np.vstack([V[i,owner==i],np.ones(V.shape[2])])
        z=(owner!=i)&sub[i]
        if not z.any():answer.append(-1.e8);continue
        neg=np.vstack([V[i,z],np.zeros(V.shape[2])])
        answer.append(float((neg[:,None,:]-p[None,:,:]).min(-1).max()))
    return np.array(answer)
def extra30(q,log):
    r,m=samples29();a=layout16();orig=panel28(O29);base=orig['response'];x,y=base.transpose(2,0,1);owner=orig['owner']
    M=panel28(M30);P=panel28(S29);w=m['who'][:164];outside=P['outside']
    _,t,_,get=bank27(q);desired=np.vstack([np.repeat(np.eye(164),4,axis=0),np.zeros((155*4,164))])
    fit={};test={}
    for j,l in enumerate((20,27,33,34)):
        H=get(l,3)
        fit[l]=np.concatenate([H[w],state27(t,l,3)]).reshape(-1,5120)
        test[l]=np.concatenate([B17(slice26(a,m['slots'][:,1].ravel(),l)[:,3]).astype(float),H[outside].reshape(-1,5120)])
        log('hs'+str(l),j+1,10)
    need(abs(P['answer34_W']@unit23(test[34]).T-y).max()<1e-10,'order')
    ref=P['product_pass'];six=m['six'][:164];pan={};cases=[];rows=[];summary={}
    sub=dict(all=np.ones_like(x,bool),near=M['same']&M['gen'])
    for k,(key,l,a0)in enumerate([('end34',34,None),('end27',27,None),('end33',33,None),('earlyDelta',27,20),('lateDelta',34,27)]):
        def features(F):return unit23(F[l]if a0 is None else F[l]-F[a0])
        W,err=fit_address23(features(fit),desired)
        z=W@features(test).T
        if key=='end34':need(abs(z-y).max()<1.e-9,'baseline')
        pan[key]=z;pan[key+'_W']=W
        for pool,mask in sub.items():
            double=dominate30(np.stack((x,z),2),owner,mask)
            triple=dominate30(np.stack((x,y,z),2),owner,mask)
            eligible=double>-1.e7
            if key=='end34':need((double>1.e-7).sum()==[112,69][pool=='near'],'base')
            b=pan['end34_'+pool+'_two'] if k else double
            need(not ((triple>b+1.e-8)&eligible).any(),'nest')
            pan[key+'_'+pool+'_two']=double;pan[key+'_'+pool+'_three']=triple
            summary[key+'_'+pool]=dict(n=int(eligible.sum()),two=int((double>=0).sum()),three=int((triple>=0).sum()),
              removed=int(((b>=0)&(triple<0)).sum()),sixRemain=int(((triple>=0)&six).sum()),ambiguous=int((abs(triple)<1e-7).sum()))
        for op,value in [('alone',z),('replace',x*z),('append',x*y*z)]:
            values=score30(value,owner);lo,high,rank=values;good=(lo>=.5)&(high<=.1)
            bound=(lo>0)&(lo>=high*5)
            if k==0 and op=='replace':need(np.array_equal(good,ref),'match')
            pan[key+'_'+op]=values
            rows.append(dict(feature=key,method=op,fitError=err,rankAll=int(rank.sum()),on=int((lo>=.5).sum()),safe=int((high<=.1).sum()),
                passed=int(good.sum()),retained=int((good&ref).sum()),novel=int((good&~ref).sum()),gainedUpper=int(bound.sum()),
                joint=int((good&six).sum()),passCodes=' '.join(r[i]['code']for i in np.flatnonzero(good))))
            for i in range(164):
                cases.append(dict(feature=key,method=op,code=r[i]['code'],six=six[i],minTarget=lo[i],maxOther=high[i],
                    passes=good[i],upper=bound[i],two=pan[key+'_all_two'][i],three=pan[key+'_all_three'][i]))
        log(key,5+k,10)
    archive20(X30,**pan);log('end',10,10)
    return dict(dominance=summary,limit='Upper bound has access to every evaluation record and does not define a predictor. Positive minimum includes every historical record. Append means multiply old two scores by z, replace means keep x and replace y with z. No parameter editing.'),cases,rows
if __name__=='__main__':
    stage30(X30,extra30,SPEC30['branch']+' For each control report z alone, xz and xyz, all aliases x orders, full same .5/.1 threshold and arbitrary positive gain bound. Count surviving simultaneous dominance for x,z vs x,y,z including same color/genus. Adding a coordinate can only weaken this necessary condition. Freeze all choices and report losses.',[M30],['p4523_address.py'])
