"""Test common sensitivity without a source-species derivative. Decompose selected Q/K changes."""
from p4519_transfer_fixed import *
S19=BASE19/'shared'
def shared19(q,log):
    m,p,h,tr,te=addresses19()
    J=np.load(J19/'local/partial.npz')['mlp29'].reshape(*h.shape,2,256).astype(float)
    trgroup=bygen17(m,tr)
    mean=np.mean([J[g].mean(0)for _,g in trgroup],0)
    common=mean.mean((0,1))
    x=act18(29)[0][h][:,:,:,[14,10]].reshape(*h.shape,-1).astype(float)
    resp=np.load(T19/'local/panel.npz')
    i,j=resp['ij'].T;diff=x[i]-x[j]
    same=m['y'][i]==m['y'][j]
    send=np.einsum('nijk,ijlk->nijl',diff,mean)
    total=diff@common.T
    dirs=dict(globalMean=total,layoutMean=send,full=resp['full'],fixed=resp['fixed'],other=resp['other'])
    report=[]
    for group,mask in [('all',np.ones(len(i),bool)),('same',same),('different',~same)]:
        temp=defaultdict(list)
        for a in np.flatnonzero(mask):temp[group16(m,i[a])].append(a)
        g=[(k,np.array(l))for k,l in temp.items()]
        for r,src in enumerate(['taxon','common']):
            for t,dst in enumerate(['taxon','common']):
                y=resp['zeroOrder'][:,t,::-1]
                fit={k:predict17(v[:,r],y,g)[0] for k,v in dirs.items()}
                for tag,val in fit.items():
                    z=ci17(val);d=ci17(fit['full']-val)
                    report.append(dict(group=group,source=src,target=dst,method=tag,n=int(mask.sum()),genera=len(g),families=len(set(a[0]for a in temp)),
                         R=z[0],lo=z[1],hi=z[2],fullMinus=d[0],diffLo=d[1],diffHi=d[2]))
    log('shared',1,5)
    # Straight logit path for the Q and K contributions to softmax. Values use symmetric split.
    Z=np.load(D19/'gqa.npz')
    a=np.load(A19/'local/panel.npz')
    Q=B17(Z['q'][:,[4,0]]).astype(float);K=B17(Z['k']).astype(float);V=B17(Z['v']).astype(float)
    w=a['weights'][:,[4,0]];mask=a['mask']
    scale=book(G19)['scaling'];nodes,weights=np.polynomial.legendre.leggauss(32)
    pairs=[];worst=0.
    for r,src in enumerate(['taxon','common']):
        for d,form in enumerate(['NP','PN']):
            u,v=h[i,r,d],h[j,r,d]
            keep=(mask[u]==mask[v]).all((1,2));l,o=u[keep],v[keep];valid=mask[l].any(1)[:,None,:]
            left=scale*(Q[l]@K[l].transpose(0,2,1));right=scale*(Q[o]@K[o].transpose(0,2,1))
            dq=(Q[l]-Q[o])@((K[l]+K[o])*.5).transpose(0,2,1)*scale
            dk=((Q[l]+Q[o])*.5)@(K[l]-K[o]).transpose(0,2,1)*scale
            need(abs(left-right-dq-dk).max()<1.e-9,'qk')
            def sw(z,ds):return z*(ds-(z*ds).sum(-1,keepdims=True))
            da=np.zeros_like(dq);db=np.zeros_like(dk)
            for node,weight in zip(nodes,weights):
                pw=softmax(np.where(valid,right+(left-right)*(.5+node*.5),-np.inf),axis=-1)
                da+=sw(pw,dq)*(.5*weight);db+=sw(pw,dk)*(.5*weight)
            worst=max(worst,float(abs(da+db-(w[l]-w[o])).max()))
            avg=(V[l]+V[o])*.5
            parts=np.stack([da@avg,db@avg,((w[l]+w[o])*.5)@(V[l]-V[o])],1)
            den=parts.sum(1)
            groups=defaultdict(list)
            for n,id0 in enumerate(i[keep]):groups[group16(m,id0)].append(n)
            fam=[k[0]for k in groups]
            # The B34 quantities below are sensitivity estimates; compare signed shares only.
            contrasts=[('H14',parts[:,:,0]),('H10',parts[:,:,1])]
            for tag,mat in [('fixed',np.load(R18/'local/panel.npz')['effective'].T),('shared',common)]:
                projected=parts.reshape(len(parts),3,-1)@mat.T
                contrasts.append((tag,projected))
            for tag,terms in contrasts:
                t0=terms.sum(1);E=(t0**2).sum(1)
                dots=(terms*t0[:,None]).sum(-1)
                for c,label in enumerate(['Q','K','V']):
                    ci=ci16([dots[idx,c].sum()/E[idx].sum()for idx in groups.values()],fam)
                    pairs.append(dict(role=src,form=form,unit=tag,source=label,pairs=len(l),genera=len(groups),families=len(set(fam)),
                       signed=ci[0],lo=ci[1],hi=ci[2]))
            log(src+form,2+2*r+d,5)
    need(worst<1.e-8,'integration')
    archive19(S19,globalMean=common,layoutMean=mean)
    return dict(maxSoftmaxError=worst,sourceGenera=len(trgroup),limits='Q/K split depends on the path. Discovery-mean tangent is conditioned on the preselected pair and study names. No unique attribution.'),report,pairs
if __name__=='__main__':
    stage19(S19,shared19,dict(common=SPEC19,posthoc='Follow up on strong wrong-derivative control. Compute a single operator from the 18 discovery families only, equal genus, pooled layouts and name types. Same target, slopes and scope. Also diagnostics for equal spans. Symmetric logits split into query and key; integrate along linear logit segment with 32 Gauss-Legendre nodes to tolerance 1e-8; natural V with mean weights. Signed shares need not be probabilities.'),[G19,A19,T19,J19],['p4519_transfer_fixed.py','p4519_attention.py','p4519_lookup.py'])
