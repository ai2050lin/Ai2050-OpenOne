"""P4529 local consistency checks. Independent formulas for same-genus conditional
count distribution, input/forecast alignment, separation witnesses and pair intervals."""
import p4524_base
from math import comb,perm
from p4529_natural import *
from p4529_bridge import B29
from p4529_competition import Z29

def moments29(y,z):
    # E[(1+t)^hits] by distinct matching positions of each reference class.
    coeff=np.asarray([1.])
    for hue in set(y):
        a=int((y==hue).sum());b=int((z==hue).sum())
        coeff=np.convolve(coeff,[comb(b,k)*perm(a,k)for k in range(min(a,b)+1)])
    result=np.zeros(len(z)+1)
    for k,g in enumerate(coeff):
        for h in range(k+1):result[h]+=(-1)**(k-h)*comb(k,h)*g/perm(len(y),k)
    return result
def audit29():
    print(parent.now(),'lineage',flush=True);q=prior29()
    roots=[M29,G29,D29,T29,Z29,W29,S29,B29,O29,P29,N29]
    stages={r.name:check29(r)for r in roots}
    for r in roots:
        v=read(r/'offline_plan.json')
        need(v['design']==q['design']and v['snapshot']==q['snapshot'] and all(stages[x]==y for x,y in v['inputs'].items()),'lineage')
    r,m=samples29();old=panel28(Y28);f=panel28(G29);u=panel28(T29);natural=panel28(N29)
    score=m['obs'];idents={v:j for j,terms in enumerate(q['design']['choices'])for v in terms}
    codes=np.array([idents.get(int(t[11]),-1)if t[13]>t[14] else -1 for t in score.reshape(-1,16)]).reshape(242,3,2)
    need(np.array_equal(m['top'],codes),'top')
    prompts=templates25();physical=[read(d/'questions.json')for d in [DG,OD,RD,D16]]
    physical[1]=[v for v in physical[1]if v['old']<0]
    keys=set();tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    for k,row in enumerate(r):
        for j,lab in enumerate(['taxon','historical','common']):
            for o,p in enumerate(prompts):
                bank,pos=m['origin'][k,j,o];v=physical[bank][pos]
                t=p['text'].replace(p['taxon'],row[lab]);keys.add(t)
                need(t==v['text']and tok.encode(t,add_special_tokens=False).ids==v['ids'],'input')
                i,b,c,d=v['pos'];need((i<b)==(o==0) and c==max(i,b)+1 and d==len(v['ids'])-1,'positions')
    need(len(keys)==1140,'coverage')
    groups=np.array([x['family']+' '+x['genus']for x in r[:164]])
    law=np.array([1.]);y=m['gold'][:164]
    for name in np.unique(groups):
        ix=groups==name
        law=np.convolve(law,moments29(y[ix],natural['stable'][ix]))
    p=natural['primary_six'];err=float(abs(np.pad(p,(0,len(law)-len(p)))-law).max())
    need(err<1.e-11,'null')
    print(parent.now(),'inputs and permutation',flush=True)
    ge=0.
    for key in ['reference','candidate']:
        rank=f[key+'_rank'];gap=f[key+'_gap']
        need(np.array_equal(rank==1,gap>1.e-7),'tie')
        for d,b,o in itertools.product(range(2),repeat=3):
            need(np.array_equal(rank[d,b,o,1-o,:164],old[key][b,0,o,:,d]),'rank')
        for d in range(2):
            Z=panel28(Z29)[key+str(d)]
            ge=max(ge,float(abs(Z[...,6]-Z[...,7]-(gap[d,1]-gap[d,0]).reshape(4,-1)).max()))
    need(ge<1.e-9,'margin')
    P=panel28(P29);h=f['candidate_gap'][0];change=h[1]-h[0]
    for v in readcsv16(P29,'pairs.csv'):
        if v['scope']!='primary':continue
        g=P[v['method']+'_pred'];z=g[1]-g[0]
        R=1-np.linalg.norm((z-change)[:,:,:164])**2/np.linalg.norm(change[:,:,:164])**2
        need(abs(R-float(v['changeR']))<1.e-10,'forecast')
    br=panel28(B29);a1,b1=br['answer34']
    possible=(a1[:,:,None,None,:]+b1[None,None,:,:,:]>2.e-7).all((0,1,2,3))
    need(np.array_equal(br['pairs'],u['pairs']),'pair order')
    sam=u['clean']&u['same']
    counts=[int(sam.sum()),int(((a1+b1>1.e-7).all((0,1))&sam).sum()),int((possible&sam).sum()),
             int(((np.minimum(a1,b1)>1.e-7).all((0,1))&sam).sum())]
    need(counts==[100,48,11,2],'pair interval')
    o=panel28(O29);s=panel28(S29);vals=o['response'];owners=o['owner']
    raw=[];scale=[];dom=[];safe=[]
    for k,A in enumerate(vals):
        a1=A[owners==k];b1=A[owners!=k]
        a1=np.vstack((a1,[1.,1.]));b1=np.vstack((b1,[0.,0.]))
        sign=a1[:,0]*a1[:,1];limit=float(abs(b1[:,0]*b1[:,1]).max())
        raw.append(bool(min(sign)>=.5 and limit<=.1))
        scale.append(bool(min(sign)>0 and .5/min(sign)<=.1/max(limit,1.e-15)))
        bad=any(np.any(np.logical_and(b1[:,0]>=x,b1[:,1]>=y0))for x,y0 in a1)
        dom.append(bad)
        safe.append(bool((b1[:,0]<min(a1[:,0])).astype(int).sum()+int((b1[b1[:,0]>=min(a1[:,0]),1]<min(a1[:,1])).sum())==len(b1)))
    need(np.array_equal(raw,s['product_pass']),'raw')
    flags=[sum(raw),sum(scale),sum(dom),sum(safe),int((m['six'][:164]&dom).sum())]
    need(flags==[3,7,112,52,15],'dominance')
    idx=np.arange(164);R=s['product'][:,:164];Y=abs(R).max(-1);Y[idx,idx]=0
    need(int(((Y>.1)&s['close'][:,:164]&s['same'][:,:164]).sum())==3,'collisions')
    need(abs(np.min(vals[:,:484].reshape(164,242,2,2).prod(-1)[:,:164][idx,idx],1)-R[idx,idx].min(1)).max()<1e-11,'same instance')
    printed=[v for v in readcsv16(O29)if v['pool']=='all']
    need(all(v['strictDominated']==str(dom[k])for k,v in enumerate(printed)),'witness')
    bank=meta28();roster={v['alias']for v in bank};future=set(v[x]for v in r for x in ['taxon','historical'])&roster
    info=dict(phase=4529,scope=MODE15,receipt=None,parent=[HEAD,ISO29],stages=stages,
      snapshot=q['snapshot']['model_snapshot'],code={p.name:file_sha(p)for p in sorted(HERE.glob('p4529_*.py'))},
      checks=dict(totalPrompts=len(keys),scientificAndGalleryOverlap=sorted(future),nullError=err,marginError=ge,
        sameClean=counts,separation=flags,conditionalTail=float(law[19:].sum())),
      limit='One host. No unseen new species or model intervention. Retrospective split and bounds. Independent equations are not independent data.')
    out=R29/'audit.json';emit28(out,info)
    print(parent.now(),file_sha(out),info['checks'],flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=3):audit29()
