"""Exact token-weight and value accounting inside the B29 group, no deletion."""
from p4519_lookup import *
from scipy.special import softmax
ROLES19=['prefix','name','flower','between','tail','last']
def token19(p):
    args=np.load(D19/'gqa.npz');q,k,v=[B17(args[tag]).astype(float)for tag in ['q','k','v']]
    pos=np.arange(k.shape[1]);mask=np.zeros((len(q),6,len(pos)),bool)
    for i,r in enumerate(p):
        a,b=r['spans']['N'],r['spans']['P'];last=r['pos'][-1]
        need(last==args['last'][i]==len(r['ids'])-1,'visible')
        mask[i,0,:min(a+b)]=True;mask[i,1,a]=True;mask[i,2,b]=True
        mask[i,3,min(max(a),max(b))+1:max(min(a),min(b))]=True
        mask[i,4,max(a+b)+1:last]=True;mask[i,5,last]=True
    need(np.array_equal(mask.sum(1),pos[None,:]<=args['last'][:,None]),'partition')
    logits=q@k.transpose(0,2,1)*book(G19)['scaling']
    probs=softmax(np.where(mask.any(1)[:,None,:],logits,-np.inf),axis=2)
    mass=probs@mask.transpose(0,2,1)
    comp=np.stack([(probs*mask[:,None,r])@v for r in range(6)],2)
    return probs,v,mass,comp,mask
def pairs19(m,p,h,te):
    pairs=[(a,b)for _,g in bygen17(m,te)for a,b in itertools.combinations(g,2)]
    return np.array(pairs)
def attention19(q,log):
    m,p,h,tr,te=addresses19();prob,v,mass,z,mask=token19(p)
    truth=act18(29)[0][:,10:15].astype(float);err=z.sum(2)-truth
    errors=np.linalg.norm(err,axis=(0,2))/np.linalg.norm(truth,axis=(0,2));need(errors.max()<.01,'reconstruction')
    rows=[];summary=[];log('reconstruct',1,6)
    for role in range(2):
        for d in range(2):
            ids=h[te,role,d]
            for hd in (0,4):
                for i,j in enumerate(te):
                    row=dict(taxon=m['a'][j]['taxon'],form=['NP','PN'][d],role=['taxon','common'][role],head=10+hd)
                    row.update({r:mass[ids[i],hd,n]for n,r in enumerate(ROLES19)})
                    rows.append(row)
    pairs=pairs19(m,p,h,te);u,w=pairs.T
    groups=defaultdict(list)
    for a,j in enumerate(u):groups[group16(m,j)].append(a)
    # Fixed alignments include absolute position (not padding an extra name token). Match lengths within role.
    for count,(reg,d) in enumerate(itertools.product([0,1],repeat=2)):
        l,r=h[u,reg,d],h[w,reg,d]
        keep=(mask[l]==mask[r]).all((1,2))
        i=l[keep];j=r[keep];same=m['y'][u[keep]]==m['y'][w[keep]]
        equal=mask[i]
        for hd in [0,4]:
            dh=z[i,hd].sum(1)-z[j,hd].sum(1)
            deltaW=(prob[i,hd]-prob[j,hd])[:,:,None]*((v[i]+v[j])*.5)
            deltaV=((prob[i,hd]+prob[j,hd])*.5)[:,:,None]*(v[i]-v[j])
            full=np.stack([equal@term for term in [deltaW,deltaV]],1)
            need(abs(full.sum((1,2))-dh).max()<1e-9,'ledger')
            dots=np.einsum('ncjk,nk->ncj',full,dh);den=(dh**2).sum(1)
            dst=h[te,reg,d];mean=ratings19(te,m,mass[dst,hd])[0][0]
            for tag,sel in [('length',np.ones(len(i),bool)),('sameColor',same),('differentColor',~same)]:
                group=defaultdict(list)
                for q0 in np.flatnonzero(sel):group[group16(m,u[keep][q0])].append(q0)
                group={a:g for a,g in group.items()if den[g].sum()>0}
                fam=[k[0]for k in group]
                coef=np.stack([dots[g].sum(0)/den[g].sum()for g in group.values()])
                need(abs(coef.sum((1,2))-1).max()<1e-7,'sum')
                for rn,name in enumerate(ROLES19+['total']):
                    stat=coef[:,:,rn] if rn<6 else coef.sum(-1)
                    ss=ci16(stat.sum(1),fam)
                    summary.append(dict(role=['taxon','common'][reg],form=['NP','PN'][d],head=10+hd,scope=tag,
                        n=int(sel.sum()),genera=len(group),families=len(set(fam)),part=name,meanMass=float(mean[rn])if rn<6 else 1.,
                        QK=float(stat[:,0].mean()),V=float(stat[:,1].mean()),total=ss[0],lo=ss[1],hi=ss[2]))
        log('aligned '+str(count),count+2,6)
    archive19(A19,weights=prob,mass=mass,components=z,mask=mask)
    return dict(errors=errors.tolist(),roles=ROLES19,rawCount=len(pairs),massPopulation='453 species, equal genus. Signed shares use equal-length pairs within genus. Share above one or below zero is possible.'),rows,summary
if __name__=='__main__':
    stage19(A19,attention19,dict(common=SPEC19,method='Softmax of recorded rotated QK times scaling in FP64, aligned natural head differences second vs first at identical spans only. Split delta w times mean v vs mean w times delta v; signed dot with total normalized by genus sum squared. Include negative and cancelling terms. Raw role masses use every evaluation species, not only matching lengths. Conditional pair comparisons, not causal.'),[G19,L19],['p4519_lookup.py'])
