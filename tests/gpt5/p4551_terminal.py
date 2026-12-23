"""Post-hoc. Exact repeated endings as readouts with the input token, position and before-name frame controlled."""
from p4551_base import *
from p4551_native import ARMS
from p4551_identity import single
from p4551_measure import parts
def run(d,store):
    p=roster();items=p['items'];n=len(items)
    z=np.load(D/'native/local/field.npz')
    donors=single(p,z)
    last=np.array([v['ids'][v['pos'][5]]for v in p['styles']['alone']]).reshape(n,2,2,2)
    same=last[:,:,0,0]==last[:,:,0,1];main=np.arange(n)<80
    a=unpack(z['terminal']).reshape(n,2,2,2,2,5120)
    b=unpack(np.stack([donors[s,1-r][-1] for v in items for r in [0,1]for s in v['subj']])).reshape(n,2,2,2,5120)
    sep=a[:,:,:,0]-a[:,:,:,1];sv=b[:,:,0]-b[:,:,1]
    delta=np.any(sep[...,0,:]!=0,axis=-1).all(2);solo=np.any(sv[...,0,:]!=0,axis=-1)
    require(np.all(sep[same][:,:,1,:]==0)and np.all(sv[same][:,1,:]==0),'causal equal ending')
    # Compare matched task contrasts across prompts. Test relative associations where the final token alone cannot help.
    sim=(unit(sep[...,0,:])*unit(sv[...,0,:])[:,:,None,:]).sum(-1).mean(2)
    unitSim=(unit(sv[:,0,0])*unit(sv[:,1,0])).sum(-1)
    l=parts(z,n)[2];D0=signed(l)
    sig=score49(D0[:,:,0,0]);cut=score49(D0[:,:,1,0])
    rows=[];detail=[]
    for m0,name in [(main,'core'),(main&np.array([v['plain']for v in items]),'plain'),(np.array([v['group']=='same'for v in items]),'sameColor')]:
        m=m0&same[:,0]
        if m.any():
            subset=[v for j,v in enumerate(items)if m[j]]
            agg=group49(subset)
            entry=dict(group=name,**meta49(subset),standalone=int(solo[m,0].sum()),bothOrders=int(delta[m,0].sum()),cutSeparate=0)
            vals=dict(context=sim[m,0],cross=score49(unitSim[m]),cosine=unitSim[m],natural=sig[m,0],cut=cut[m,0],shift=sig[m,0]-cut[m,0])
            for j,arm in enumerate(ARMS):
                vals[arm+'Score']=score49(D0[m,0,j,0])
            rows.append(summary49(entry,agg,vals))
    for i in range(n):
        detail.append(dict(i=i,alias=items[i]['names'][0][1],other=items[i]['names'][1][1],
             token=int(last[i,0,0,0]),same=bool(same[i,0]),separate=bool(delta[i,0]),alone=bool(solo[i,0]),
             listCos=float(sim[i,0]),cross=float(unitSim[i]),D=float(D0[i,0,0,0]),cutD=float(D0[i,0,1,0])))
    check41(d,'terminal.csv',rows,store);check41(d,'example.csv',detail,store)
    print('same end in core',same[main].sum(0),'covered',len(detail))
if __name__=='__main__':
    spec=dict(SPEC,posthoc='Repeated alias terminal token in 72 of 80 congeneric primary pairs, position and donor membership held. Test exact h12 identity under cut (structural necessity), contrast persistence across list vs single, alignment with scientific terminal difference, later D in all conditions. Descriptive only, cosine of terminal differences not a causal survival metric.')
    calc(protocol('terminal',spec,['native','identity','measure','terminal'],['native','measure','identity']),run)
