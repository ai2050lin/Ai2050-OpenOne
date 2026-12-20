"""P4509 accounting only. Three static gate and up rows against previously saved terminal states."""
from p4509_split import *
from p4496_verify import score0,eq
from scipy.special import expit
from safetensors import safe_open
B=BASE9/'bridge';P=B/'local'
def proposal():
    return dict(scope=SCOPE9,receipt=None,parent=file_sha(BASE9/'audit.json'),code=file_sha(Path(__file__)),trio=TRIO,
        target='Observed BF16 product changes of 8362,7339,15391 when clamping B28/H6 and B30/H5. Retrospective algebra, not prediction or a tested edge.',
        method='Symmetric RMS factorization from saved B34 inputs, direct head and other attention vs six measured MLP increments. Static gate/up rows times post-attention normalization weights. Symmetric product rule and SiLU secant. Keep the two projection rounding terms and product rounding. No forward. No threshold optimization.',
        criteria='Check exact reconstruction of both projections and product, R and signed projection by source. Inspect remainder relative norm <=.15 required before interpreting gates for each unit and contrast. Cancellations possible. Two frames, singles/doubles, family intervals. 128MiB CPU output.')
def rows(q):
    s=q['snapshot'];folder=HERE.parent.parent/'models'/'hf'/s['model']
    index='model.safetensors.index.json'
    need(file_sha(folder/index)==s['hashes'][index],'mapping')
    a=read(folder/index)['weight_map'];pre='model.layers.34.'
    keys=[pre+k+'.weight' for k in ['post_attention_layernorm','mlp.gate_proj','mlp.up_proj']]
    path=a[keys[0]]
    need(all(a[k]==path for k in keys) and file_sha(folder/path)==s['hashes'][path],'snapshot')
    with safe_open(str(folder/path),framework='pt',device='cpu') as f:
        gamma=f.get_tensor(keys[0]).float().numpy().astype(float)
        W=np.stack([np.stack([f.get_slice(k)[j:j+1,:].float().numpy().reshape(-1) for j in TRIO]) for k in keys[1:]]).astype(float)
    return W*gamma,read(folder/'config.json')['rms_norm_eps']
def decompose(q):
    W,eps=rows(q);x=f64(np.load(D/'x.npy')).astype(float)
    c=1/np.sqrt(np.mean(x*x,2)+eps)
    delta=lambda y:y[:,1]-y[:,0]
    def project(v):return (v@W.reshape(6,-1).T).reshape(N,2,3)
    def read09(k):return f64(np.load(D/(k+'.npy'),mmap_mode='r')[:,:,TRIO]).astype(float)
    g,u,z=[read09(k) for k in ['gate','up','product']]
    dr=np.load(D/'direct.npy').astype(float)
    parts={'D28':dr[:,0],'D30':dr[:,1]}
    for j in range(28,34):
        m=np.load(D/f'step{j}.npy',mmap_mode='r')
        parts['B'+str(j)]=delta(f64(m[:,1]))-delta(f64(m[:,0]))
    parts['otherAtt']=delta(x)-sum(parts.values())
    contrib={k:project(v)*c.mean(1)[:,None,None] for k,v in parts.items()}
    contrib['rms']=project(x.mean(1))*delta(c)[:,None,None]
    eq(sum(contrib.values()),project(x[:,1])*c[:,1,None,None]-project(x[:,0])*c[:,0,None,None])
    true=np.stack([delta(g),delta(u)],1)
    contrib['roundInput']=true-sum(contrib.values())
    eq(sum(contrib.values()),true)
    a=g*expit(g);s=expit(g[:,0])
    slope=np.divide(delta(a),delta(g),out=s+g[:,0]*s*(1-s),where=delta(g)!=0)
    terms={k:np.stack([w[:,0]*slope*u.mean(1),w[:,1]*a.mean(1)],1) for k,w in contrib.items()}
    eq(sum(terms.values()).sum(1),delta(a*u))
    signal=delta(z);roundZ=signal-delta(a*u)
    eq(sum(terms.values()).sum(1)+roundZ,signal)
    plus={k:u0.sum(1) for k,u0 in terms.items()}
    agg=lambda labels:sum(plus[k] for k in labels)
    mlp=agg(['B'+str(i) for i in range(28,34)])
    late=agg(['B31','B32','B33'])
    residual=plus['roundInput']+roundZ
    clean=sum(v for k,v in terms.items() if k!='roundInput')
    data=dict(**plus,roundProduct=roundZ,error=residual,gate=clean[:,0],up=clean[:,1],M=mlp,early=mlp-late,late=late,
              direct=plus['D28']+plus['D30'])
    eq(data['gate']+data['up']+data['error'],signal)
    eq(data['M']+data['direct']+data['otherAtt']+data['rms']+residual,signal)
    return signal,data
def evaluate(q):
    signal,data=decompose(q)
    report={};summary=[]
    for j,fr in enumerate(FRAMES):
        for kind in ['single','double']:
            for r,k in enumerate(TRIO):
                def view(v):return segment(v[:,r:r+1],j,kind)
                t=view(signal);den=(flat(t)**2).sum(1)
                error=float(np.linalg.norm(view(data['error']))/np.linalg.norm(t))
                g='_'.join([fr,kind,str(k)]);res=report[g]=dict(relativeError=error,valid=error<=.15,terms={})
                for label,v in data.items():
                    p=view(v);stat=ratio((flat(t)*flat(p)).sum(1),den,fam(q))
                    res['terms'][label]=dict(signed=stat,R=float(score0(t,p)))
                    summary.append(dict(target=g,term=label,projection=stat[0],lo=stat[1],hi=stat[2],R=score0(t,p),valid=error<=.15))
    tab=[dict(case=t['case_id'],noun=t['noun'],cell=k,dz=float(signal[i,r]),**{a:float(v[i,r]) for a,v in data.items()})
          for i,t in enumerate(testrows(q)) for r,k in enumerate(TRIO)]
    return report,tab,summary
@threadpool_limits.wrap(limits=3)
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['local','verify']);first=p.parse_args().action=='local'
    bind();quota(BASE9);plan=proposal();start=parent.now()
    if first:B.mkdir(exist_ok=True);b.host.freeze(B/'offline_plan.json',plan);P.mkdir()
    need(plan==read(B/'offline_plan.json') and src.inventory(D)==read(D/'index.json')['files'],'input')
    b.host.write(P,*evaluate(plan9()[1]),first=first)
    if first:save(P/'index.json',dict(plan=digest(plan),start=start,end=parent.now(),files=src.inventory(P)))
    ix=read(P/'index.json');need(ix['plan']==digest(plan) and ix['files']==src.inventory(P),'checksum')
    print(parent.now(),file_sha(P/'index.json'))
if __name__=='__main__':main()
