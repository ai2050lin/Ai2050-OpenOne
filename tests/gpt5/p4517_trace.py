"""Post hoc B34 direct parameter replay using stored natural states, no solver or intervention."""
from p4517_units import *
from scipy.special import expit
TR17=BASE17/'trace';TST=[9998,7339,8362,15391,1703,14017,10669,13945]
def load17(q):
    from safetensors import safe_open
    folder=grid.parent.MDL;ix=read(folder/'model.safetensors.index.json')['weight_map']
    keys=['model.layers.34.'+v+'.weight' for v in ['post_attention_layernorm','mlp.gate_proj','mlp.up_proj','mlp.down_proj']]
    path=ix[keys[0]]
    need(all(ix[k]==path for k in keys)and file_sha(folder/path)==q['snapshot']['hashes'][path],'weight identity')
    with safe_open(str(folder/path),framework='pt',device='cpu') as f:
        gamma=f.get_tensor(keys[0]).float().numpy().astype(float)
        W=np.stack([np.stack([f.get_slice(k)[j:j+1,:].float().numpy()[0] for j in TST]) for k in keys[1:3]]).astype(float)
        down=f.get_tensor(keys[3])[:,TST].float().numpy()
    return W*gamma,down
def trace17(q,log):
    m=layout16();prompts=read(D17/'questions.json');ids=np.array([x['j']for x in prompts])
    W,down=load17(q);eps=read(D17/'header.json')['eps'];forward=np.load(D17/'readout.npy')
    with np.load(D17/'b34.npz') as r:
        measured=np.stack([B17(r[k][:,TST])for k in ['gate','up','z']],1)
        d=r['down'][:,TST]
    dError=float(abs(d-forward.astype(float)@down.astype(float)).max())
    need(dError<1.e-4,'output projection')
    gamma=np.add.reduceat(d.astype(float),np.cumsum([0,*map(len,q['design']['choices'][:-1])]),axis=0)/np.array(list(map(len,q['design']['choices'])))[:,None]
    template=zero16(gamma.T)
    stamps=[];norms=[]
    def readstate(h):
        wt=h.astype(float)
        norms.append(1/np.sqrt(np.mean(wt*wt,1)+eps))
        stamps.append((wt@W.reshape(-1,5120).T).reshape(len(wt),2,-1))
    # hs0, mid0, hs1 ... hs34, mid34
    for i in range(35):
        readstate(raw17(m,ids,i))
        with np.load(D17/('b%d.npz'%i))as r:readstate(B17(r['mid']))
        if i%3==0:log('projection'+str(i),i+1,35)
    norms=np.stack(norms);stamps=np.stack(stamps)
    ideal=stamps[-1]*norms[-1,:,None,None];err=abs(ideal-measured[:,:2])
    relative=float(np.linalg.norm(err)/np.linalg.norm(measured[:,:2]))
    need(relative<.01,'effective rows')
    data=dict(gamma=template,measured=measured,norms=norms,raw=stamps)
    path=TR17/'local'/'projection.npz'
    if sys.argv[1]=='local':np.savez(path,**data)
    with np.load(path)as f:need(all(np.array_equal(v,f[k])for k,v in data.items()),'projection')
    p=readcsv16(L17)
    start=np.array([int(v['old'])for v in p]);end=np.array([int(v['new'])for v in p])
    c=np.load(L17/'local'/'components.npz');sec=c['coef'];avg=c['rms']
    t0=np.array([inv.HUES.index(v['reference']) for v in p]);t1=np.array([inv.HUES.index(v['competitor'])for v in p])
    s=norms[-1];scale=(s[end]+s[start])*.5
    rows=[];summary=[];key=np.arange(len(p));worst=0
    for k,unit in enumerate(TST):
        projected=stamps[:,:,:,k];g,u,z=measured[:,:,k].astype(float).T
        gate=g*expit(g)
        value=np.add.reduceat(sec*d[:,k],np.cumsum([0,*map(len,q['design']['choices'][:-1])]),axis=1)
        proj=(value[key,t0]-value[key,t1])*avg
        dz=(z[end]-z[start]);write=dz*proj
        gateTerm=(gate[end]-gate[start])*(u[end]+u[start])/2*proj
        upTerm=(u[end]-u[start])*(gate[end]+gate[start])/2*proj
        factor=(gate[end]+gate[start])/2*proj
        raw=projected[:,:,1]
        scaled=(raw[-1,end]+raw[-1,start])/2*(s[end]-s[start])
        pathDiff=np.diff(raw,axis=0)
        flow=(pathDiff[:,end]-pathDiff[:,start])*scale[None,:]
        original=u[end]-u[start]
        gap=original-flow.sum(0)-scaled
        need(abs((raw[-1,end]*s[end]-raw[-1,start]*s[start])-flow.sum(0)-scaled).max()<1.e-8,'split')
        worst=max(worst,float(abs(gap).max()))
        summary.append(dict(unit=unit,**{name:float(x)for name,x in zip(inv.HUES,template[k])},
             main=inv.HUES[abs(template[k]).argmax()],sign=int(np.sign(template[k][abs(template[k]).argmax()])),
             share=float(np.max(template[k]**2)/np.sum(template[k]**2))))
        if unit not in [9998,7339]:continue
        sections=[(0,20),(20,28),(28,31),(31,34),(34,35)]
        for i,r in enumerate(p):
            row=dict(taxon=r['taxon'],name=r['name'],role=r['role'],layout=r['layout'],group=r['group'],unit=unit,gold=r['reference'],alternative=r['competitor'],
              gateBase=g[start[i]],gateFull=g[end[i]],upBase=u[start[i]],upFull=u[end[i]],zBase=z[start[i]],zFull=z[end[i]],
              term=write[i],gateComponent=gateTerm[i],upComponent=upTerm[i],bfProduct=write[i]-gateTerm[i]-upTerm[i],upFactor=factor[i],
              dUp=original[i],upScale=scaled[i],upRound=gap[i],peakBlock=int(np.argmax(abs(flow[:,i]))//2),
              peakKind=['A','M'][int(np.argmax(abs(flow[:,i]))%2)],peakValue=flow[abs(flow[:,i]).argmax(),i])
            for lo,hi in sections:
                row['att'+str(lo)]=flow[2*lo:2*hi:2,i].sum()
                row['mlp'+str(lo)]=flow[2*lo+1:2*hi:2,i].sum()
            rows.append(row)
    return dict(units=TST,referenceError=relative,downError=dError,upMax=worst,scope='Raw parameter sums on natural states. Displayed A/M values are changes of the pre-product up projection, not logit effects.'),rows,summary
if __name__=='__main__':stage17(TR17,trace17,dict(scope='After the observed 56 folds all selected 7339. Revisit earlier 7339/9998 with P4516 natural flower-only genus changes. No new forward. Prior P4509 bridge was conditioned on interventions with other inputs. Treat selection as discovery; held family tests are internal robustness only.',
  formula='At final token project every stored pre and post-attention residual through actual B34 norm weights times gate and up rows, before local rescaling. Decompose measured up difference using symmetric endpoint scale and raw projected increments, keep BF16 gap. Relative projection error <1%. Split real product change and report exact group contrast. Static all-color output profile is mean within group then centered across groups. No single-unit or weight causal claim. CPU <900s 512 MiB.'),[G17,L17,U17],['p4517_native.py','p4517_account.py','p4517_scores.py','p4517_units.py'])
