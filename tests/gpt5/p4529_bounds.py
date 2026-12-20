"""Necessary separation tests using two fixed probe scores only. No parameter changes."""
import p4524_base
from p4529_selectors import *
O29=R29/'bounds'
def bounds29(q,log):
    r,m=samples29();P=panel28(S29);w=P['owner'];n=len(r)
    f,t,_,get=bank27(q);outs=P['outside']
    rb=[f['a'][j] for j in outs];I=np.arange(164)
    # Leave the two scores signed and synchronized at the same question.
    def branch(tag,l,p):
        H=unit23(get(l,p)[outs])
        z=P[tag+'_W']@H.reshape(-1,5120).T
        z=z.reshape(len(I),len(outs),4)
        need(abs(abs(z).max(2)-P[tag+'_bank']).max()<1.e-10,'outside')
        return z
    aa=branch('name12',12,0);log('name12',1,6)
    bb=branch('answer34',34,3);log('answer34',2,6)
    candidates=np.concatenate([np.stack([P['name12'],P['answer34']],-1).reshape(164,-1,2),
                np.stack([aa,bb],-1).reshape(164,-1,2)],axis=1)
    original=np.array([x['code'] for x in r]);catalog=r+rb
    label=np.r_[np.repeat(np.arange(n),2),np.repeat(n+np.arange(len(outs)),4)]
    color=np.array([v['color']for v in catalog])[label]
    genus=np.array([v['family']+'-'+v['genus'] for v in catalog])[label]
    y=np.r_[np.repeat(w,2),np.full(4*len(outs),-1)]
    cases=[];stats=[];pan=dict(response=candidates,label=label,owner=y)
    for g,pool in enumerate(('history','genusSame','same','all')):
        answers=[]
        for i,o in enumerate(r[:164]):
            positive=y==i;negative=~positive
            if pool=='history':negative&=label<n
            if pool in ('genusSame','same'):negative&=color==o['color']
            if pool=='genusSame':negative&=genus==o['family']+'-'+o['genus']
            # Include ideal training positives (1,1) and training negatives (0,0).
            # These points are defined by the interpolation problem up to roundoff.
            P0=np.vstack([candidates[i,positive],[1.,1.]])
            jx=np.flatnonzero(negative);Q=np.vstack([candidates[i,jx],[0.,0.]])
            prod=P0.prod(1);wrong=Q.prod(1);lo=prod.min();hi=abs(wrong).max()
            scale=bool(lo>0 and lo>=5*hi)
            # If a negative has both larger components than some positive, no coordinatewise
            # nondecreasing response of these two signed features can meet a strict gap.
            Z=Q[:,None,:]-P0[None,:,:];strength=Z.min(2)
            j,k=np.unravel_index(strength.argmax(),strength.shape);bad=float(strength[j,k])
            dom=bad>=0
            rect=bool(((Q-P0.min(0)).min(1)<0).all())
            # Any convex combination (scalar offset arbitrary), require strict ranking.
            slope=Z[:,:,0]-Z[:,:,1];off=Z[:,:,1]+1.e-7
            left=max(0.,float((-off[slope<0]/slope[slope<0]).max(initial=-np.inf)))
            right=min(1.,float((-off[slope>0]/slope[slope>0]).min(initial=np.inf)))
            weight=(left+right)*.5
            mix=bool(left<right and (off+weight*slope).max()<0)
            need(not dom or not(rect or mix),'bounds')
            def desc(ix):
                if ix<0:return 'fit-zero'
                b=int(label[ix])
                if b<n:return r[b]['historical']
                return rb[b-n]['taxon' if (ix-2*n)%4<2 else 'alias']
            witness=int(jx[j])if j<len(jx)else -1
            item=dict(pool=pool,code=o['code'],target=o['taxon'],history=o['historical'],eligible=bool(len(jx)),nNeg=len(jx),
                six=bool(m['six'][i]),epithet=o['epithet']=='True',low=lo,high=hi,raw=bool(lo>=.5 and hi<=.1),
                scale=scale,productOrder=bool(lo>wrong.max()+1e-7),rect=rect,mix=mix,monotone=not dom,
                strictDominated=bad>1.e-7,nearTie=abs(bad)<=1.e-7,doubleNegative=bool((P0.min(1)<0).any()and lo>0),
                witness=desc(witness),pIndex=int(k),qIndex=witness,minDifference=bad,
                primaryA=P0[k,0],primaryB=P0[k,1],opponentA=Q[j,0],opponentB=Q[j,1])
            answers.append(item);cases.append(item)
        if pool=='all':need(np.array_equal(np.array([v['raw']for v in answers]),P['product_pass']),'product')
        for group,mask in [('all',I>=0),('six',m['six'][:164]),('other',~m['six'][:164]),
          ('noEpithet',np.array([v['epithet']=='False'for v in r[:164]]))]:
            selected=[v for j,v in enumerate(answers)if v['eligible'] and mask[j]]
            stats.append(dict(pool=pool,group=group,n=len(selected),**{k:sum(v[k]for v in selected)for k in
                  ['raw','scale','productOrder','rect','mix','monotone','strictDominated','nearTie','doubleNegative']}))
        log(pool,g+3,6)
    archive20(O29,**pan)
    return dict(total=len(y),historical=2*n,other=4*len(outs),limit='Post hoc per-target oracle bounds against recorded queries only. Product scale preserves fixed .5 and .1 gates, signed product ranking and arbitrary monotone two-input tests are different hypothesis classes. Existence never counts as an actual held-out selector. Same filters for negative scoring only, positives include all historical forms. Near ties separate.'),cases,stats
if __name__=='__main__':
    stage29(O29,bounds29,'Post hoc after observed product width. Retain all 164 and both orders. Compare fixed product, arbitrary positive gain under same .5/.1 gate, arbitrary increasing scalar score of signed product, rectangle, convex weighted sum and arbitrary coordinatewise nondecreasing function of the paired signed name12 and answer34 scores. Include interpolation constraints. No new threshold accepted. Report witnesses, signed simultaneous responses, absolute product, natural six, epithet and negative pools.',[M29,S29],['p4529_selectors.py'])
