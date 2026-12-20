"""Post hoc on residual coordinate 731. Score terms, RMS and length; never a neuron or model KO."""
import p4524_base
from p4528_base import *
J28=R28/'coordinate'
def coord28(q,log):
    m,t,correct,get=bank27(q)
    n=len(correct);focus=731;beta=coeff28()[8:]
    F=panel28(F28);C=F['centered'];offset=F['bias'];base=C.sum(0)
    A=panel28(T28);coords=A['coords'];X=panel28(C28);span=X['bases'][0];W=X['directions']
    # One fixed coordinate across sites. Also second-highest development energy per site and an unconditional random coordinate.
    rng=np.random.default_rng(4528731)
    rules=['drop731','dropSecond','dropRandom','renorm731','removeRadius','removeRegister']
    allscores={k:base.copy()for k in rules}
    cases=[];rows=[];data={};errors=[]
    for a,(name,l,p)in enumerate(SITES27):
        raw=get(l,p);Y=unit23(raw);train=unit23(state27(t,l,p));mu=train.mean(0)
        centered=Y-mu
        energy=np.mean(train**2,axis=(0,1,2));order=np.argsort(-energy,kind='stable')
        rank=int(np.argmax(order==focus))+1
        compare=int(order[1]if order[1]!=focus else order[0]);rnd=int(rng.integers(5120))
        red=Y.copy();red[...,focus]=0.;red=unit23(red)
        temp=train.copy();temp[...,focus]=0.;red-=unit23(temp).mean(0)
        for o in (0,1):
            i=Y[:,0,o];j=Y[:,1,1-o];u=mu[0,o];v=mu[1,1-o]
            for key,z in [('drop731',focus),('dropSecond',compare),('dropRandom',rnd)]:
                allscores[key][o]-=beta[a]*np.outer(i[:,z]-u[z],j[:,z]-v[z])
            allscores['renorm731'][o]+=beta[a]*(red[:,0,o]@red[:,1,1-o].T)-C[a+1,o]
            for d,(x,local,other)in enumerate([(i,u,v),(j,v,u)]):
                # Exact decomposition of the separable candidate bias into same-bank radius + displacement of the reference mean.
                dev=x-local;radius=np.linalg.norm(dev,axis=1)
                radial=beta[a]/2*(1-local@local-radius**2)
                residual=beta[a]*(dev@(other-local))
                bias=offset[a+1,o,d]
                errors.append(float(abs(radial+residual-bias).max()))
                contribution=beta[a]*dev[:,focus]*other[focus]
                def ratio(x,y):return float(np.corrcoef(x,y)[0,1])
                power=float((x[:,focus]**2).mean())
                cases.append(dict(site=name,order=o,side=d,rank=rank,nextCoord=compare,random=rnd,
                    power731=power,centeredFraction=float((dev[:,focus]**2).sum()/(radius**2).sum()),
                    biasSD=float(np.std(bias)),radialSD=float(np.std(radial)),shiftSD=float(np.std(residual)),
                    residualSD=float(np.std(bias-contribution)),corrBias=ratio(contribution,bias),corrRadius=ratio(radius,dev[:,focus]),
                    corrLength=ratio(radius,np.array([len(v[d])for v in m['seq']])),
                    originalMean=float(raw[:,d,o^d,focus].mean()),originalSD=float(raw[:,d,o^d,focus].std())))
                # Compare removing only radial part or only the reference displacement part; lexical centering identical.
                allscores['removeRadius'][o]+=residual[None,:]if d else residual[:,None]
                allscores['removeRegister'][o]+=radial[None,:]if d else radial[:,None]
        data[name+'_devEnergy']=energy
        data[name+'_input']=raw[...,focus];data[name+'_unit']=Y[...,focus]
        log(name,a+1,13)
    need(max(errors)<1.e-10,'bias decomposition')
    log('full recomputation',6,13)
    orig=unique28(base);D=panel28(D28);lost=D['A_lost'];held=D['A_base']&~lost
    for k,key in enumerate(rules):
        S=allscores[key]
        rank=ranks28(S);yes=(rank==1).all((0,2))
        rows.append(dict(method=key,total=int(yes.sum()),added=int((yes&~orig).sum()),removed=int((orig&~yes).sum()),
            joint=int((yes&correct).sum()),recovered20=int(yes[:895][lost].sum()),retain54=int(yes[:895][held].sum()),
            maxChange=float(abs(S-base).max()),sdChange=float(np.std(S-base))))
        data[key]=rank
        log(key,7+k,13)
    # Direct terminal token-group consequence only. Compare both frozen denominator and recomputed RMS in grouped scores.
    from safetensors import safe_open
    root=grid.parent.MDL;index=read(root/'model.safetensors.index.json')['weight_map']
    fname=index['lm_head.weight']
    need(file_sha(root/fname)==q['snapshot']['hashes'][fname],'head')
    ids=book(C28)['ids']
    with safe_open(root/fname,framework='pt',device='cpu')as s:
        weights=s.get_tensor('lm_head.weight')[ids].double().numpy()*s.get_tensor('model.norm.weight').double().numpy()
    need(abs(weights[1:]-weights[:1]-W).max()<1e-10,'same rows')
    v=get(40,3).reshape(-1,5120);t0=read(root/'config.json')['rms_norm_eps']
    scale=lambda x:1/np.sqrt((x*x).mean(1,keepdims=True)+t0)
    cuts=np.cumsum([0]+[len(v)for v in q['design']['choices']])
    def groups(L):return np.stack([np.logaddexp.reduce(L[:,j:k],axis=1)for j,k in zip(cuts,cuts[1:])],1)
    T0=scale(v);basehead=groups((v@weights.T)*T0)
    changed=v.copy();changed[:,focus]=0
    results={}
    for label,scale0 in [('fixedDenominator',T0),('repeatNorm',scale(changed))]:
        H=groups((changed@weights.T)*scale0)
        results[label]=dict(changed=int((H.argmax(1)!=basehead.argmax(1)).sum()),total=len(H),meanAbs=float(abs(clr26(H-basehead)).mean()),maxAbs=float(abs(clr26(H-basehead)).max()))
        data[label]=H
    data['originalGroups']=basehead
    archive20(J28,**data)
    log('terminal',13,13)
    return dict(coord=focus,projectionFraction=float((span[focus]**2).sum()),checks=max(errors),
        nLargest={tag:int((abs(coords[i]).argmax(1)==focus).sum()) for i,tag in enumerate(LABEL28[1:])},terminal=results,
        limit='Post hoc residual-coordinate diagnostic using raw unit scores and pre-LM-head unnormalized hs40, ideal float64. Only group logits are evaluated here, not full-vocabulary decisions, training content or native causal effects. Removing radial/shift terms is applied across all five sites.'),cases,rows
if __name__=='__main__':
    stage28(J28,coord28,'Post hoc after trace showed repeated absolute extremes at 731. Compare subtracting the same raw coordinate term to development second-energy and a seeded random coordinate at each site, versus removing 731 before re-uniting both states and bank. Split each candidate offset into same-side radius and register mean displacement. Compare ideal final group scores at fixed RMS denominator and recomputed denominator on 1776x4. Do not change model activation or select for promotion.',[F28,T28,C28,D28])
