"""Retrospective retrieval from the actually read token content and QK controls."""
from p4519_attention import *
V19=BASE19/'readers'
def readers19(q,log):
    m,p,h,tr,te=addresses19()
    file=np.load(A19/'local/panel.npz')
    v=B17(np.load(D19/'gqa.npz')['v']).astype(float)
    r=np.arange(len(p))
    mask=file['mask'][:,1];comp=file['components'][:,[4,0]]
    u=comp[:,:,1];s=file['mass'][:,[4,0],1]
    def flat(a):return a.reshape(len(a),-1)
    nameEnd=mask.shape[1]-1-mask[:,::-1].argmax(1)
    raw=flat(comp.sum(2))
    methods=dict(raw=raw,native=flat(act18(29)[0][:,[14,10]].astype(float)),name=flat(u),nameUnit=flat(u/s[:,:,None]),
        weightOnly=s,other=raw-flat(u),flower=flat(comp[:,:,2]),
        equal=np.einsum('ij,ijk->ik',mask,v)/mask.sum(1,keepdims=True),
        last=v[r,nameEnd],first=v[r,mask.argmax(1)],tail=flat(comp[:,:,4]),final=flat(comp[:,:,5]))
    rows=[];summ=[];target={j:i for i,j in enumerate(te)}
    for count,(group,ix,idx,side)in enumerate(sets19(m,p,h,te)[:3]):
        expected=np.array([target[j]for j in ix])
        same=np.array([m['a'][j]['genus']for j in te])
        loc=same[expected,None]==same[None,:]
        val=np.empty((len(ix),len(methods),2,2))
        def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-20)
        for k,(tag,x)in enumerate(methods.items()):
            def known(d):return h[te,1-side,1-d],h[tr,1-side,1-d]
            for d in [0,1]:
                z=h[tr,side,d];a,b0=known(d)
                left=norm(x[idx[:,d]]-x[z].mean(0));right=norm(x[a]-x[b0].mean(0))
                sim=left@right.T
                if d==0:picks=[None,None]
                picks[d]=a[sim.argmax(1)]
                for c,match in enumerate([sim,np.where(loc,sim,-np.inf)]):
                    hi=match.max(1);true=match[np.arange(len(ix)),expected]
                    val[:,k,c,d]=(hi==true)/(match==hi[:,None]).sum(1)
            for j,i in enumerate(ix):
                rows.append(dict(group=group,method=tag,taxon=m['a'][i]['taxon'],name=p[idx[j,0]]['name'],NP=val[j,k,0,0],PN=val[j,k,0,1],
                    NPname=p[picks[0][j]]['name'],PNname=p[picks[1][j]]['name']))
        for c,gallery in enumerate(['global','genus']):
            score,n,ng,nf=ratings19(ix,m,val[:,:,c].mean(-1))
            for k,tag in enumerate(methods):
                z=ci17(score[:,k]);delta=ci17(score[:,k]-score[:,1])
                summ.append(dict(group=group,method=tag,gallery=gallery,n=n,genera=ng,families=nf,top=z[0],lo=z[1],hi=z[2],
                     vsNative=delta[0],gainLo=delta[1],gainHi=delta[2]))
                if c==0 and tag=='native':need(abs(z[0]-book(L19)['globalScores'][group]['heads'])<1e-10,'native')
        log(group,count+1,3)
    return dict(scope='Readout-only ranking, no ablation. Equal and last use shared B29 values before attention. H14 and H10 read same K/V group. No claim of causal sufficiency.'),rows,summ
if __name__=='__main__':
    stage19(V19,readers19,dict(common=SPEC19,posthoc='Given dominant value shares. Compare same P4518 split, same cosine protocol, name-only raw and mass-normalized vs uniform within-name or final name token V, outside-name, weight masses and full read. Use fixed labeled name spans; no parameter fit. Embedded context already in V.'),[G19,L19,A19],['p4519_lookup.py','p4519_attention.py'])
