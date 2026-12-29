"""Independent readback from coordinates and all candidate margins. No intervention search."""
from p4723_score import *
from pathlib import Path
def rms(v):return np.sqrt(np.mean(v*v))
def checktag(tag):
    folder=R/tag
    assert material(tag,pairs)==read(R/f'{tag}.json')
    assert read(folder/'plan.json')['seal']==sha(R/'seal.json')
    d=np.load(folder/'natural.npz')
    D=len(d['hs']);r=read(folder/'results.json')
    history=(folder/'progress.log').read_text().splitlines()
    before=next(i for i,row in enumerate(history)if 'sealed hs14' in row)
    assert ' B13 'in history[before-1] and ' B14 ' in history[before+1]
    pred=np.load(folder/'forecast.npz')
    assert all(np.allclose(pred[k],v,rtol=1e-9,atol=1e-11) for k,v in predict(tag).items())
    checks={}
    # independently normalize each cross-question pair and recompute dot products
    for k in [D-4,D-1]:
        src=np.load(folder/f'raw{k}.npz')
        for f,name in [('z','z'),('attention','att')]:
            v=src[f].astype(float)
            a=v[:,0]-v[:,1]
            b=a/np.sqrt(np.sum(a*a,axis=-1,keepdims=True))
            dot=np.einsum('nfak,nfbk->nfab',b,b)
            delta=np.max(np.abs(dot-d[name][k]))
            assert delta<.0001
            checks[f+str(k)]=float(delta)
    scores=np.load(folder/'gain.npy').astype(float)
    full=d['base'][:16*m].reshape(m,2,2,4,17)
    checks['gain_replay']=float(abs(full-scores[0]).max())
    est=np.load(folder/'errors.npz')
    alt=[];diag=[];format_delta=[]
    for b,(l,h) in enumerate(ranges):
        u=scores[:,:,0,:,b,l:h]-scores[:,:,1,:,b,l:h]
        p,q=np.triu_indices(h-l,k=1)
        u=u[...,p]-u[...,q]
        for a in range(4):
            i=a*8+1
            if a==b:
                diag.append(np.abs(u[i+1]-u[0]).max())
                continue
            alt.append(((u[i:i+8]-u[0])**2).sum(-1)/(h-l))
            format_delta.append(float(abs(pred['h14'][:,0,a,b]-pred['h14'][:,1,a,b]).mean()))
    alt=np.array(alt)
    checks['pairwise_score']=float(abs(alt-est['sq']).max())
    checks['diagonal']=float(max(diag))
    assert checks['pairwise_score']<1e-6 and max(diag)<.005
    # Hold measured dose endpoints fixed. Sensitivity of linear interpolations to object assignment.
    x2,xy,y2=est['deltas'].transpose(1,0,2,3)
    expected=est['oracle']
    info={}
    for key in ['h0','h8','h14']:
        lam=np.stack([pred[key][:,:,a,b]for b in range(4)for a in range(4)if a!=b])
        chosen=lam-lam.mean(1,keepdims=True)
        target=expected-expected.mean(1,keepdims=True)
        corr=np.sum(chosen*target)/(np.linalg.norm(chosen)*np.linalg.norm(target))
        delta=(2*chosen*xy-(lam**2-(lam**2).mean(1,keepdims=True))*x2).sum(1)/y2.sum(1)
        info[key]=dict(lambda_sd=float(lam.std(1).mean()),corr=float(corr),object_advantage_linear=float(delta.mean()),mad_to_fixed=float(abs(lam-np.stack([pred['fixed'][a,b] for b in range(4)for a in range(4)if a!=b])[:,None,None]).mean()))
    checks['hs14_format_mad']=float(np.mean(format_delta))
    branch={}
    for k in [D-4,D-1]:
        v=np.load(folder/f'ab{k}.npy').astype(float)
        checks[f'ab{k}']=float(abs(v[7]-full).max())
        # RMS of per-genus change of the pairing contrast and signed scalar product; differences stay separate per attribute
        acc=[]
        for b,(l,h) in enumerate(ranges):
            y=centered(v[:,:,0,:,b,l:h]-v[:,:,1,:,b,l:h])
            ref=y[7]
            df=np.stack([ref-y[idx] for idx in [3,5,6,9,8,10]])
            norm=np.sum(ref**2,(0,2))
            acc.append(np.sum(df*ref,(1,3))/norm)
        np.testing.assert_allclose(np.mean(acc,axis=(0,2)),[r[f'B{k}'][n]['projection']for n in ['attention_direct','gate','up','product','attention_recompute','joint']],atol=1e-8)
        def contrast(a,b):
            num=[];den=[]
            for y in vec(v):
                num.append(((y[7]-y[a])**2-(y[7]-y[b])**2).sum(-1))
                den.append(np.square(y[7]).sum(-1))
            num=np.stack(num,1).reshape(m,-1);den=np.stack(den,1).reshape(m,-1)
            return interval(float((num.sum(0)/den.sum(0)).mean()),((W@num)/(W@den)).mean(1))
        branch[str(k)]=dict(product_vs_attention=contrast(9,3),gate_vs_up=contrast(5,6),product_vs_total=contrast(9,8))
    z=read(folder/'results.json')['depth']['z']
    print(tag,'errors',max(checks[k]for k in checks if not k.startswith('hs14')),info['h14'],branch)
    write(folder/'readback.json',dict(checks=checks,diagnostics=info,branch=branch))
if __name__=='__main__':
    for f,h in read(R/'seal.json').items():assert sha(ROOT/f)==h
    assert prepare()==pairs
    assert len(set(x['g']for x in pairs[:m]))==m and not set(x['g']for x in pairs[:m])&set(x['g']for x in read(prev/'pairs.json'))
    for tag in sys.argv[1:]or MODELS:checktag(tag)
