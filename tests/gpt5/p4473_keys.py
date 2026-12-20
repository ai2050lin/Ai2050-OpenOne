"""Select model-native column addresses from one plant name. Freeze masks and risk before any ablation."""
from p4473_material import (p,BASE,n,nat,need,read,src,file_sha,digest,execute,make,validate_plan,c,r,
    HUES,LS,DIM,np,check_write,save,e,json,b,parent,HERE,bf,floats,threadpool_limits,lines)
import p4473_material as m
ROOT=BASE/'keys';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='f60a7aafda6a1d00175e368c85fabc1b20d085235433078385551a5d5ea21a96'
RULE=('P4473 only strict natural prompts. Early native support for primary one-prompt selector S64. '
 'Fix the three layers from P4472; exact saved hs05/06/10/12 at noun end, part end and query end, old products '
 'where available. Capture full early units at name, part and query plus squared activation per column over '
 'visible sequence. No target, other question, answer scores or alias as input to selection. Per-layer '
 'peak absolute down-column length A, peak centered length D, S=D divided by training column RMS length '
 'with floor median added in quadrature. Center and RMS estimated on 17 old Nfit dyads only. Top 64 primary, '
 'also 512 as sensitivity, sort stable. Compare with fixed N, random and P. Inspect overlap across order, alias '
 'and matched same-color partner. For S64 alias support require >=20 clean taxa in held families, average '
 'same-alias overlap advantage over its matched other >=.02 of budget with dyad lower bound above zero. '
 'Forecast wrong-mask anchor damage by sqrt(sum |z*w|^2 selected all positions)/(1+base gap). Compare against '
 'gap alone, strength, simple shared token fraction and address overlap on same top quarter of 202 held. '
 'Need >=10 losses and +.10 recall vs gap and lexical. Same frozen exposures for follow-up. 1800s GPU 11GiB, '
 'RAM9GiB disk 5GiB. No causal claim. No weight edit.')
def data():return read(m.D/'material.json')
def design():
    q=data();s=dict(panel=REF,seed=4440,selectors=['A','D','S'],k=[64,512],risk='S64')
    return make(__file__,'keys','P4473 单题神经元名单与未改动同色邻居的风险预报',
       '仅凭一个物名的原始响应可提取跨别名单元。','复用 P4472 的训练科，冻结名单与风险，再做全位置干预。',RULE,q,s,
       ['p4473_material.py'],True,list(range(13)),'Real role-token and last z, squared activations over prompt, original endpoint parity.')
def prior():
    need(file_sha(m.D/'index.json')==REF,'panel')
    b.prior(m)
    for mod in [r,n]:
        need(read(n.BASE/'verification.json')['stages'][mod.ROOT.name]['index']==file_sha(mod.D/'index.json')
             and src.inventory(mod.D)==read(mod.D/'index.json')['files'],'source')
def natural(rows,l=0):
    file='main_base.npz' if not l else f'main_hs{l:02d}.npy'
    data=[]
    for d,sha in zip(p.PARENTS,p.HASH):
        need(file_sha(d/'index.json')==sha and read(d/'index.json')['files'][file]==file_sha(d/file),'reference')
        data.append(np.load(d/file,mmap_mode='r') if l else np.load(d/file)['scores'])
    return np.stack([data[x['origin']][x['index']] for x in rows])
def regions(rows):
    a=np.zeros((len(rows),64),np.int8)
    for i,x in enumerate(rows):
        L=len(x['ids']);a[i,-L:]=1
        for j,k in enumerate(['N','P'],2):a[i,np.array(x['spans'][k])-L]=j
        a[i,-1]=4
    return a
def identities(rows):
    anchor=np.flatnonzero([x['role']=='anchor' for x in rows])
    owner=anchor[[x['refid'] for x in rows]];peer=anchor[[x['other'] for x in rows]]
    need(np.array_equal(owner[anchor],anchor) and np.array_equal(peer[anchor],anchor[np.arange(len(anchor))^1]),'owner')
    return anchor,owner,peer
def previous(rows,zone):
    old=n.data()['cases'];token,slot,_,_,_=n.layout(old)
    grid={(old[i]['text'],int(s)):k for k,(i,s) in enumerate(zip(token,slot))}
    lookup=np.array([grid.get((rows[i]['text'],int(s)),-1) for i,s in zip(*np.where(zone>=2))])
    return lookup
def run(q,s):
    t,old,log=n.runner(D,1800,11)
    orig=q['cases'];size=len(orig);rows=orig+orig[:(-size)%8]
    a=regions(rows);region=t.from_numpy(a).cuda()
    np.save(D/'region.npy',a[:size])
    pos=t.tensor([[v-len(x['ids']) for v in x['pos']] for x in rows],device='cuda')
    idx=t.arange(8,device='cuda')[:,None]
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        fields=[x[0] for x in xs];meta=[x[1:3] for x in xs];del xs
        for l in range(12):
            hs=[];zs=[];energy=[]
            with net.block(l) as layer:
                def units(_,args):
                    u=args[0];zs.append(u[mask>=2].clone())
                    energy.append(((u.float()**2)*(mask>0).unsqueeze(-1)).sum(1))
                if l in LS:
                    check_write(D,2**30)
                    hook=layer.mlp.down_proj.register_forward_pre_hook(units)
                for j,(attention,rot) in enumerate(meta):
                    cut=slice(8*j,8*j+8);mask=region[cut]
                    fields[j]=old.apply(layer,fields[j],attention,rot)
                    hs.append(fields[j][idx,pos[cut]])
                if l in LS:
                    hook.remove()
                    ln=layer.mlp.down_proj.weight.float().norm(dim=0).cpu().numpy()
                    need(np.array_equal(ln,np.load(n.D/f'{l}_col.npy')),'weights')
                    nb=int((a[:size]>=2).sum())
                    np.save(D/f'{l}_z.npy',old.bits(t.cat(zs)[:nb]))
                    np.save(D/f'{l}_energy.npy',t.cat(energy)[:size].cpu().numpy())
            h=old.bits(t.cat(hs)[:size])
            need(np.array_equal(h,natural(orig,l+1)),'old endpoints '+str(l+1))
            log('B'+str(l),l+1,14)
        del net,fields
    with threadpool_limits(limits=3):build(orig,a[:size])
    log('selection',13,14)
    save(D/'forecasts.json',risk(orig));log('freeze',14,14)
def calibration(l):
    rows=n.data()['cases']
    train=r.groups(dict(cases=rows),read(r.D/'selection.json'))['Nfit']
    need(len(set(x['pair'] for i,x in enumerate(rows) if train[i]))==17,'dev')
    ti=n.layout(rows)[0];z=floats(bf(n.D,f'{l}_z')[train[ti]]).astype(float)
    w=np.load(n.D/f'{l}_col.npy').astype(float)
    mu=z.mean(0);sd=z.std(0)*w;scale=np.hypot(sd,np.median(sd))
    need(scale.min()>0,'scale')
    return mu,scale,w
def build(rows,a):
    lookup=previous(rows,a)
    ti,slot=np.where(a>=2);noun=a[ti,slot]==2
    cuts=np.r_[0,np.cumsum(np.bincount(ti[noun]))[:-1]]
    counts={}
    for l in LS:
        z=bf(D,f'{l}_z')
        have=lookup>=0
        need(np.array_equal(z[have],bf(n.D,f'{l}_z')[lookup[have]]),'old units')
        counts[str(l)]=int(have.sum())
        mu,sc,w=calibration(l)
        np.savez(D/f'cal{l}.npz',mu=mu,scale=sc,w=w)
        keys={k:[] for k in ['A','D','S']}
        for j in range(0,len(rows),48):
            start=cuts[j];end=cuts[j+48] if j+48<len(cuts) else int(noun.sum())
            zz=floats(z[np.flatnonzero(noun)[start:end]]).astype(float)
            T=cuts[j:j+48]-start
            absolute=np.maximum.reduceat(np.abs(zz),T,axis=0)*w
            centered=np.maximum.reduceat(np.abs(zz-mu),T,axis=0)*w
            for k,x in [('A',absolute),('D',centered),('S',centered/sc)]:
                keys[k].append(np.argsort(-x,axis=1,kind='stable')[:,:512].astype(np.int32))
        np.savez(D/f'keys{l}.npz',**{k:np.concatenate(v) for k,v in keys.items()})
    save(D/'replay.json',counts)
def overlap(a,b):
    return np.array([len(set(x).intersection(y))/len(x) for x,y in zip(a,b,strict=True)])
def risk(rows):
    base=natural(rows);gap=base[:,13]-base[:,14]
    anchor,own,other=identities(rows)
    a=anchor[[rows[i]['subset']!='fitFamily' for i in anchor]]
    power=np.zeros(len(rows));ov=np.zeros(len(rows))
    for l in LS:
        w=np.load(n.D/f'{l}_col.npy').astype(float)
        energy=np.load(D/f'{l}_energy.npy',mmap_mode='r')
        ix=np.load(D/f'keys{l}.npz')['S'][:,:64]
        take=ix[other]
        power+=np.sum(np.take_along_axis(energy,take,1)*w[take]**2,1)
        ov+=overlap(ix,take)/len(LS)
    def lex(i):
        v=p.toks(rows[i]);u=p.toks(rows[other[i]])
        return len(v&u)/len(v|u)
    predicted=dict(combined=np.sqrt(power)/(1+gap),gap=1/(1+gap),energy=np.sqrt(power),overlap=ov,
                   lexical=np.array([lex(i) for i in range(len(rows))]))
    return dict(eligible=a.tolist(),budget=len(a)//4,
       predictions={k:dict(values=v.tolist(),top=a[np.argsort(-v[a],kind='stable')[:len(a)//4]].tolist()) for k,v in predicted.items()})
def interval(vals,groups):
    x=np.asarray(vals,dtype=float);keys,ix=np.unique(groups,return_inverse=True)
    if x.size==0:return [None]*3
    A=np.zeros((len(keys),2))
    np.add.at(A,ix,np.column_stack([x,np.ones(len(x))]))
    sims=np.random.default_rng(4473).multinomial(len(keys),np.full(len(keys),1/len(keys)),4000)@A
    return [float(x.mean()),*np.quantile(sims[:,0]/sims[:,1],[.025,.975]).tolist()]
def groups(rows):
    def attr(k):return np.array([v[k] for v in rows])
    out={};held=attr('subset')!='fitFamily'
    for role in ['anchor','order','alias','frame','fruit','fruitseed']:
        out[role]=held&(attr('role')==role)
    out['clean']=out['alias']&(attr('shared')==0)
    for cohort in ['other','seen72','fitFamily']:
        for role in ('anchor','order','alias'):
            out[cohort+'_'+role]=(attr('subset')==cohort)&(attr('role')==role)
    return out
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];anchor,own,peer=identities(rows)
    need(np.array_equal(regions(rows),np.load(D/'region.npy')),'regions')
    need(read(D/'forecasts.json')==risk(rows),'risk')
    grp=groups(rows);duo=np.array([x['duo'] for x in rows])
    stats=[];tab=[];report={'parity':read(D/'replay.json')}
    for l in LS:
        data=np.load(D/f'keys{l}.npz')
        for name in ['A','D','S']:
            ix=data[name][:,:64]
            me=overlap(ix,ix[own]);them=overlap(ix,ix[peer])
            for i,x in enumerate(rows):
                tab.append(dict(case_id=x['case_id'],layer=l,selector=name,self_fraction=me[i],neighbor_fraction=them[i]))
            for g,mask in grp.items():
                if not mask.any():continue
                stats.append(dict(layer=l,selector=name,group=g,n=int(mask.sum()),self_fraction=float(me[mask].mean()),
                             neighbor_fraction=float(them[mask].mean()),gain=float((me-them)[mask].mean())))
    for name in ['A','D','S']:
        allrows=[x for x in tab if x['selector']==name]
        delta=np.array([x['self_fraction']-x['neighbor_fraction'] for x in allrows]).reshape(3,-1).mean(0)
        report[name]={g:interval(delta[v],duo[v]) for g,v in grp.items()}
    y=report['S']['clean'];report['passed']=bool(grp['clean'].sum()>=20 and y[0]>=.02 and y[1]>0)
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,5)
