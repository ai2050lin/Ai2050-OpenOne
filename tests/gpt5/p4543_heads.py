"""B0 attention sufficiency and an embedding-only model of the first residual update."""
import p4543_replay as runner
from p4543_base import *
NAMES='F W P restore top8 rest32 rand8 norm8 map8 map40 static40 static8 noAttn flatAlpha noBeta shiftedAlpha'.split()
SPEC=dict(SCOPE,arms=NAMES,followup='Exploratory. Choose 8 natural heads by discovery mean diagonal attention >.70, frozen before any evaluation of these new arms. K/Q natural donor. Starting from P, switch natural attention outputs to W on these eight, complement, 8 random excluding selected, or top eight by O Frobenius norm. Map8 and Map40 approximate only the change P to W by constant diagonal weight times token V difference, before O. No oracle z. Model predicts entire B0 output in static40 etc: changed positions from donor E only using O(beta+alpha*V) and MLP, unchanged from F (zero predicted change). No comparison labels used, no actual donor Q or K needed in predictor. Compare static8 retaining mean beta for all heads, zero attention, scalar diagonal, no beta, alpha shifted by one head. Test changed and same positions separately.',
 decision='Prefer top8 when primary R lower>.5 and rest32 upper<.5 and paired gains vs norm and random lower>0, native and read, both orders. Prefer static40 if lower>.5 and beats shiftedAlpha, flatAlpha and noAttn with lower gain >0. No score after exposure used to change these gates. Other arms descriptive. Fit uses only dev paired calibration. Same original controls and exactness. Limit 3000s.')
def groups():
    f=np.load(D/'rank/local/fixed.npz')
    idx=np.flatnonzero(f['alpha']>.7)
    require(len(idx)==8,'frozen heads')
    rest=np.setdiff1d(np.arange(40),idx)
    return idx,rest,np.random.default_rng(4543).choice(rest,8,False)
def initial(t,net,layer,x,mask,rot,kk,ii,fit):
    peer=ii^1;loc=ii[:,None];sub=kk[:,:-1];w=sub.shape[1]
    q,k,v,h,b,op,fn=parts(t,net,layer,x,mask,rot)
    vf=v.float();a=fit['alpha'];beta=fit['beta'];O=layer.self_attn.o_proj.weight
    if 'headsets'not in fit:
        i,r,c=groups()
        n=O.float().reshape(5120,40,128).square().sum((0,2)).topk(8).indices
        fit['headsets']=[t.tensor(s,device=x.device) for s in (i,r,c)]+[n]
    H,rest,rand,norm=fit['headsets']
    def get(z):return z[peer[:,None],sub]
    def residual(y):return y+fn(y)[3]
    natural=x+op(h);f=residual(natural);p=x+op(b)
    require(t.equal(f,layer(x,attention_mask=mask,position_embeddings=rot,use_cache=False)),'native')
    base=f[loc,sub];want=get(f)
    out=[base,want,get(residual(p)),get(p+fn(natural)[3])]
    for ind in fit['headsets']:
        hv=b.clone();hv[:,ind]=h[:,ind]
        out.append(get(residual(x+op(hv))))
    bank=t.zeros_like(a);bank[:,H]=a[:,H]
    for weight in (bank,a):
        hv=b.float()+weight*(vf-vf[peer])
        out.append(get(residual(x+op(hv.to(x.dtype)))))
    switched=(x[loc,sub]!=get(x)).any(-1,keepdim=True)
    # Fixed operator on each changed embedding. All unmodified embeddings keep original state.
    proposals=[beta+a*vf,beta+bank*vf,None,beta+a.mean()*vf,a*vf,beta+t.roll(a,1,1)*vf]
    for proj in proposals:
        y=residual(x if proj is None else x+op(proj.to(x.dtype)))
        out.append(t.where(switched,get(y),base))
    # Signed contribution per head to the native attention write and to its energy.
    hd=get((h.float()-b.float()).transpose(1,2).flatten(2))
    d=hd@O.float().T
    par=(d@O.float()).reshape(8,w,40,128)
    amount=(hd.reshape(8,w,40,128)*par).sum(-1)
    selfpart=(get((a*(vf-vf[peer])).transpose(1,2).flatten(2)).reshape(8,w,40,128)*par).sum(-1)
    E=t.stack(out,1)
    endpoint=f[ii,kk[:,-1]][:,None,None].expand(-1,len(NAMES),-1,-1)
    choices=t.zeros(4,40,device='cuda')
    for z,s in enumerate(fit['headsets']):choices[z,s]=1
    return t.cat([E,endpoint],2),dict(amount=amount,energy=sq(d),selfpart=selfpart,groups=choices[None,None].expand(8,w,-1,-1).byte())
if __name__=='__main__':
    layout=layout42();p=protocol(sys.argv[1],SPEC,['intervene','replay','heads'],['rank','replay'])
    p.update(rows=layout[1].tolist(),heads=[v.tolist()for v in groups()],nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'],'power')
    # The driver is shared; only the B0 branch factory and width differ. Restore globals after the isolated run.
    before=runner.ARMS,runner.initial
    try:
        runner.ARMS,runner.initial=NAMES,initial
        gpu(p,runner.run,layout)
    finally:runner.ARMS,runner.initial=before
