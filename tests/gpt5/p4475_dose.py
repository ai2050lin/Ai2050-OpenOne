"""Same per-block residual norm, orthogonal index shift controls and signed responses."""
import p4475_causal as c
import p4474_rescue as util
from p4475_causal import (fc,nat,p,BASE,h,oldn,mat,k,late,n,need,read,save,src,execute,file_sha,digest,validate_plan,lines,np,
     floats,natural,check_write,HERE,HUES,b,parent,logger,threadpool_limits,make,ci,Counter,Tokenizer)
import networkx as nx
ROOT=BASE/'dose';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='ab780d510c5aecd81e9cbc972df108ffbe1897e0fbf4b75353ad5eaa7a1a7e4d'
ARMS=['base']+[j+u for j in ['H','Z'] for u in ['+','-','R+','R-']]+['A+','A-','B+','B-','HZ+','HZ-']
RULE=('Post-hoc diagnostic of negligible part vs larger species head effect. Use same 390 questions and '
 'original mate minus self A=28H6 B=30H5 pre-O and Z=34U9998 z projected with actual frozen output columns. '
 'Only query terminal add signed fixed RMS targets in each residual branch after O or down, before BF16 '
 'residual addition: A Euclidean length 3, B 4 (RSS 5), Z 5. H both heads, R circular shift by 1, '
 'HZ heads plus restore natural 9998 at product. Zero direction stays zero and reported, assess common '
 'nonzero support. Require RMS after BF16 within 5% on target and corresponding wrong controls. '
 'For each paired stimulus use central signed response half difference of + and - donor-minus-receiver '
 'color gaps (not divided by original gap). Compare to shift controls. Compare new vs old fruit on one '
 'pair per new genus: NP first, match fruit without replacement, exact white involvement, natural logit '
 'reference ratio <=1.25. Maximum count then least absolute log-ratio. Allow different hue pairs, order or '
 'names; no inference to pure part causation. Require >=12 matched pairs, paired 95% lower >0 and >=.10 '
 'excess signed H response in new over fruit, separately report Z and effect of reset. All descriptive since '
 'data reused. Include uniform fixed column vs white, do not treat sign oracle as deployable edit. '
 'GPU 12GiB RAM9GiB disk 2GiB 1800s. Genus resamples 4000 seed4475.')
def design():
    q=read(c.D/'questions.json')
    return make(__file__,'dose','P4475 同属异色和同物花果的同强度正反向写入与 9998',
      '同等局部扰动下两候选头对不同物名的效应仍高于同物部位。','固定每层输出长度，配正反向及错位对照，匹配天然分差和白色条件。',RULE,
      q,dict(arms=ARMS,ref=REF,nx=nx.__version__,seed=4440),['p4475_natural.py','p4475_forecast.py','p4475_cuda.py','p4475_causal.py'],
      True,list(range(28,41)),'Native post-O and post-down residual, query only, exact projected norms and signed control.')
def prior():
    need(file_sha(c.D/'index.json')==REF,'causal')
    b.prior(c)
    for name in ['main_prefix.npy']:
        need(read(nat.D/'index.json')['files'][name]==file_sha(nat.D/name),'source')
def match(rows):
    cases=lines(c.D);G=nx.Graph()
    base=c.groups(rows)
    ix=np.arange(len(rows))
    def pool(kind):
        data=list(np.where(base[kind]&(ix%2==0))[0]);out={}
        for i in sorted(data,key=lambda j:(rows[j]['order']!='NP',j)):out.setdefault(rows[i]['genus'],int(i))
        return list(out.values())
    def white(j):return 9 in [rows[j]['gold'],rows[j+1]['gold']]
    for i in pool('new'):
        for j in pool('fruit'):
            if white(i)!=white(j):continue
            cost=abs(np.log(cases[i]['ref']/cases[j]['ref']))
            if cost<=np.log(1.25):G.add_edge(i,j,weight=-float(cost))
    return sorted([sorted(x) for x in nx.max_weight_matching(G,maxcardinality=True)])
def signals():
    out={}
    for j,l,a in [('A',28,3),('B',30,4),('Z',34,5)]:
        z=np.load(c.D/f'block{l}.npz')
        if j=='Z':
            x=floats(z['z'][:,0,None])
            W=floats(np.load(c.D/'mlp34.npz')['down'])[:,None]
        else:
            x=floats(z['heads'][:,0])
            W=floats(np.load(c.D/f'weights{l}.npz')['O'])
        d=(x[np.arange(len(x))^1]-x).astype(float)@W.astype(float).T
        out[j]=(a*d/np.maximum(1e-20,np.linalg.norm(d,axis=1,keepdims=True))).astype(np.float32)
    return out
def run(q,s):
    t,old,log=n.runner(D,1800,12);t.backends.cuda.matmul.allow_tf32=False
    ix=read(c.D/'selection.json');orig=q['cases'];L=len(orig)
    save(D/'questions.json',q);save(D/'matched.json',match(orig))
    fresh=np.load(nat.D/'main_prefix.npy',mmap_mode='r')[ix['fresh']]
    oldpref=np.load(c.D/'control_prefix28.npy')
    full=orig+orig[:(-L)%8]
    with threadpool_limits(limits=3):v=signals()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        h0=t.from_numpy(np.concatenate([fresh,oldpref,fresh[:(-L)%8]])).view(t.bfloat16).cuda()
        X=[[x]*len(ARMS) for x in h0.split(8)]
        meta=[old.inputs(net,full[i:i+8])[1:3] for i in range(0,len(full),8)]
        for l in range(28,40):
            if l%4==0:check_write(D,2**29)
            hs=[];units=[];doses=[];tag={28:'A',30:'B',34:'Z'}.get(l)
            with net.block(l) as layer:
                if tag:
                    z=t.from_numpy(np.concatenate([v[tag],v[tag][:len(full)-L]])).cuda()
                    def modify(_,args,out):
                        family=arm[:-1].rstrip('R')
                        active=family==tag or (family in ('H','HZ') and tag in 'AB')
                        y=out[:,-1];before=y.float()
                        if active:
                            u=z[cut]
                            if 'R' in arm:u=u.roll(1,-1)
                            y.copy_(before+u*(1 if arm[-1]=='+' else -1))
                        track.append((y.float()-before).norm(dim=1))
                        return out
                    def capture(_,args):
                        act=args[0][:,-1,9998]
                        if arm.startswith('HZ'):act.copy_(products[0])
                        products.append(act.clone())
                        return args
                    mod=layer.self_attn.o_proj if tag in 'AB' else layer.mlp.down_proj
                    hook=mod.register_forward_hook(modify)
                    if tag=='Z':reset=mod.register_forward_pre_hook(capture)
                for j,(mask,rot) in enumerate(meta):
                    products=[];track=[];cut=slice(8*j,8*j+8)
                    for i,arm in enumerate(ARMS):X[j][i]=old.apply(layer,X[j][i],mask,rot)
                    if track:doses.append(t.stack(track,1))
                    if products:units.append(t.stack(products,1))
                    if l in (28,30,33,34,39):hs.append(t.stack([x[:,-1] for x in X[j]],1))
                if tag:
                    hook.remove()
                    if tag=='Z':reset.remove()
                    np.save(D/f'dose{tag}.npy',t.cat(doses)[:L].cpu().numpy())
            if hs:np.save(D/f'last{l+1}.npy',old.bits(t.cat(hs)[:L]))
            if units:np.save(D/'units.npy',old.bits(t.cat(units)[:L]))
            log('B'+str(l),l-27,13)
        del X
        np.save(D/'scores.npy',util.logits(t,net,t.cat(hs)[:L]));log('done',13,13)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];raw=np.load(D/'scores.npy');pairs=read(D/'matched.json')
    need(match(rows)==pairs and np.array_equal(raw[:,0,:15],np.load(c.D/'scores.npy')[:,0,:15]),'reference')
    for l in [29,31,34,35,40]:
        need(np.array_equal(np.load(D/f'last{l}.npy')[:,0],np.load(c.D/f'last{l}.npy',mmap_mode='r')[:,0]),'state')
    units=floats(np.load(D/'units.npy'))
    for j in [-1,-2]:need(np.array_equal(units[:,j],units[:,0]),'reset')
    g=np.array([v['genus'] for v in rows]);y=np.array([v['gold'] for v in rows]);i=np.arange(len(y))
    pred=b.color(raw.reshape(-1,16),q).reshape(len(y),-1);x=raw[:,:,:11].astype(float)
    gap=x[i,:,y[i^1]]-x[i,:,y];change=gap-gap[:,0:1]
    eff={a:.5*(change[:,ARMS.index(a+'+')]-change[:,ARMS.index(a+'-')]) for a in ('A','B','H','Z','HZ','HR','ZR')}
    amp={t:np.load(D/f'dose{t}.npy') for t in 'ABZ'}
    valid=np.logical_and.reduce([v.max(1)>0 for v in amp.values()])
    rep={'matched':len(pairs),'zeros':int(sum(~valid))}
    tab=[];stats=[]
    for group,mask in c.groups(rows).items():
        use=valid&mask
        if not use.any():continue
        sub=rep[group]=dict(n=int(use.sum()),ok=True)
        for t,expected in zip('ABZ',[3,4,5]):
            doses=np.sqrt((amp[t][use].astype(float)**2).mean(0))
            keep=doses[doses>0]
            sub[t+'RMS']=[float(keep.min()),float(keep.max())]
            if np.max(abs(keep/expected-1))>.05:sub['ok']=False
        for key,z in dict(**eff,Hnet=eff['H']-eff['HR'],Znet=eff['Z']-eff['ZR'],reset=eff['H']-eff['HZ']).items():
            sub[key]=ci(z[use],g[use])
            stats.append(dict(group=group,tag=key,n=sub['n'],mean=sub[key][0],low=sub[key][1],high=sub[key][2]))
        sub['loss']={a:int(sum(pred[use,j]!=y[use])) for j,a in enumerate(ARMS)}
    good=np.array([[a,t] for a,t in pairs if valid[[a,a+1,t,t+1]].all()],dtype=int).reshape(-1,2)
    rep['usable']=len(good)
    if len(good):
        for key in ['H','Z']:
            z=eff[key]-eff[key+'R'];d=.5*(z[good]+z[good+1])
            rep[key+'matched']=ci(d[:,0]-d[:,1],np.arange(len(good)))
        v=rep['Hmatched']
        rep['passed']=bool(len(good)>=12 and v[0]>=.10 and v[1]>0 and rep['new']['ok'] and rep['fruit']['ok'])
    for j,r0 in enumerate(rows):
        tab.append(dict(case_id=r0['case_id'],name=r0['noun'],group=r0['group'],order=r0['order'],valid=bool(valid[j]),
            first=pred[j].tolist(),change=change[j].tolist(),**{t:float(v[j]) for t,v in eff.items()}))
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,2)
