"""Post-hoc diagnostics. Complete directed response matrices, removal of label,
held-out directions without a shared reference, strict behavior intersections."""
from p4744_score import *
def run():
    data={};masks={}
    for k in MODELS:
        d=R/k;doc=read(R/f'{k}.json');L=loadmat(d);s=np.load(d/'scores.npz')
        m,good,hit=qualify(doc,L,s);masks[k]=m;data[k]=(doc,L,good,hit)
    common={key:np.logical_and.reduce([masks[k][key] for k in MODELS]) for key in ['known','full','hard','clean','prior']}
    output={}
    for k,(doc,L,good,hit) in data.items():
        d=R/k;rows=doc['rows'];a=np.load(d/'matrix.npz')
        gold=np.array([r['gold']for r in rows]);idx=np.arange(len(rows))
        def response(key):
            return np.stack([L[key+x]-L['free_omit'] for x in axes],axis=1)
        B,G=response('free_'),response('g_')
        def gram(x,y):return x@y.transpose(0,2,1)/5
        gramBB=gram(B,B);gramBG=gram(B,G);gramGG=gram(G,G)
        matrix=gramBG/gramBB.diagonal(axis1=1,axis2=2)[:,:,None]
        assert np.max(abs(matrix.diagonal(axis1=1,axis2=2)-a['truth'][:,:,0]))<1e-7
        np.savez(d/'directed.npz',BB=gramBB,BG=gramBG,GG=gramGG,cross=matrix)
        raw=a['truth'][:,:,0];base=a['base']
        def skill(pred,q):return 1-(((pred-raw[:,1])[q])**2).mean()/(((base-raw[:,1])[q])**2).mean()
        def err(key,drop=False):
            v=L[key]-L['free_own']
            if not drop:return mse(v)
            return dot(center(v[np.arange(11)!=gold[:,None]].reshape(-1,10)),center(v[np.arange(11)!=gold[:,None]].reshape(-1,10)))/4.5
        outcomes={}
        same= np.array([r['family'] for r in rows])
        for name,q in {**masks[k],**{'joint_'+t:z for t,z in common.items()},
                       'joint_prior8':common['known']&common['prior'],
                       'matched':(same==same[idx^4])&(same==same[idx^2])&masks[k]['clean'],
                       'known_clean_fresh':masks[k]['hard']&masks[k]['fresh']}.items():
            if not q.any():outcomes[name]=None;continue
            out=dict(n=int(q.sum()),groups=np.unique(idx[q]//8).tolist(),hit=int(good[q].sum()),
                full=int(hit[q].sum()),skill=[skill(p,q)for p in [raw[:,0],raw[:,2],raw[:,3:].mean(1),a['shared']]],
                gram=matrix[q].mean(0).tolist())
            for drop in (False,True):
                om=err('free_omit',drop);e=err('eq_free_alias',drop)
                third=err('eq_free_third',drop);gap=third-e
                gate=gap-err('eq_g_third',drop)+err('eq_g_alias',drop)
                out['minusGold'if drop else 'all']=[v[q].mean()/om[q].mean()for v in [om-e,gap,gate]]
            eligible=q&(L['free_omit'].argmax(1)!=L['free_own'].argmax(1))
            out['damaged']=int(eligible.sum())
            out['restored']=int((eligible&(L['eq_free_alias'].argmax(1)==L['free_own'].argmax(1))).sum())
            outcomes[name]=out
        output[k]=outcomes
    write(R/'common.json',output)
if __name__=='__main__':run()
