"""P4472 original-model single/sets, gate/up, selective restoration and pre-outcome guard forecasts."""
from contextlib import ExitStack
import p4472_rank as r
from p4472_rank import (n,LS,np,BASE,read,save,need,file_sha,b,e,h,ps,layout,bf,floats,threadpool_limits,src,
                         execute,check_write,json,parent,digest,validate_plan,make)
ROOT=BASE/'causal';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='8d712357766444eb5bd67ec828e098a56002fd91ca621805ce3d4d0f323c8e4c'
ARMS=['base','all','gate','up','N64','P64','N512','P512','R512','V64','V512','C64','C512','reset','rotate','B5U3274']
RULE=('After P4472 rank. Same 730 directions, frozen name list N from 17 known common pairs, part list P from '
 '14 other family-split organ subjects, R random, V per-token |dz|*column norm, C per-token signed W inner '
 'product oracle. Replace z at role in each of B5/9/11 by native donor at frozen indices. All unselected entries '
 'computed on current state. Compare whole three blocks, only all gate, only all up, B5 U3274 alone. Restore '
 'B34 final U9998 product after V512 and compare moving V512 delta by one circular coordinate relative to '
 'own evolving z (not norm matched on later paths). Natural 15 decision scores, endpoints and products must '
 'match; full donor products must reproduce whole donor writes. Same first-token scoring as P4471. '
 'Projection denominator natural-pair, plus direct projection onto 3-block full. Need >=20 pairs and all beta '
 '>=.10 both orders on new, V512 direct recovery >=.50, margins higher than N512, R512, rotate by >=.05 on '
 'natural scale and 95% lower>0 per order, else fail. Report Ptest separately if <20 pairs. B5U3274 strong '
 'only if >=.10 natural and paired lower >0 in both orders of Ptest. Compare V512 with and without U9998. '
 'Forecast V512 damage of 394 same directions before run using sum of squared individual changed write norms '
 'on selected columns, sqrt divided by (1+natural top two gap). Compare norm and inverse gap and previous B5 '
 'full single-layer drift in top100 recall. Need >=10 damage and beat inverse gap and prior drift by >=.10, '
 'strict ties by row. No claim of specificity, persistence or unseen template. 4000 paired bootstrap, seed 4472. '
 'One Qwen3-14B CUDA BF16, GPU14GiB RAM9GiB disk5GiB 3600s.')
def design():
    q=n.data();s=dict(arms=ARMS,seed=4440,rank=REF,**r.subsets(q['cases']))
    return make(__file__,'causal','P4472 固定和逐词元神经元的三层原位干预与 9998 复原、同色预测',
        '少量按输入选择的神经元比固定名单更能定向改变颜色答案。',
        '真实模型替换中间乘积，保留其他单元和后续路径并做同色损伤预报。',RULE,q,s,
        ['p4472_rank.py'],layers=list(range(41)),boundary='Live B5/9/11 intermediate role tokens. B28/H6, final U9998, native scores.')
def prior():
    need(file_sha(r.D/'index.json')==REF,'rank source')
    b.prior(r);r.prior();n.prior()
    need(read(r.D/'top.json')['5']['P'][0]==3274,'candidate')
def masks(l,mate):
    order=np.load(r.D/f'rank{l}.npz')
    out={}
    for k in ARMS[4:13]:
        j=int(k[1:]);v=order[k[0]]
        if v.ndim==1:v=np.broadcast_to(v[:j],(len(mate),j))
        v=v[:,:j]
        need(np.array_equal(v,v[mate]),'token ids')
        out[k]=v
    return out
def forecasts(q):
    rows=q['cases']
    token,slot,mate,start,counts=layout(rows)
    total=np.zeros(len(token))
    for l in LS:
        order=np.load(r.D/f'rank{l}.npz')['V']
        w=np.load(n.D/f'{l}_col.npy')
        z=bf(n.D,f'{l}_z');idx=np.arange(len(token))[:,None]
        delta=floats(z[mate[:,None],order])-floats(z[idx,order])
        total+=((delta.astype(float)*w[order])**2).sum(1)
    amount=np.sqrt(np.add.reduceat(total,start))
    y=np.load(ps.D/'scores.npy')[:,0];gap=y[:,13]-y[:,14]
    ref=np.load(n.mt.D/'scores.npy')
    need(read(n.mt.D/'selection.json')['arms'][3]=='B5','old arm')
    d=ref[:,3,:11].astype(float)-ref[:,0,:11]
    drift=np.linalg.norm(d-d.mean(1,keepdims=True),axis=1)
    use=np.array([r['panel']=='same' for r in rows]);result={}
    for k,scores in [('combined',amount/(1+gap)),('strength',amount),('weak',1/(1+gap)),('B5',drift)]:
        order=np.argsort(-np.where(use,scores,-np.inf),kind='stable')[:100]
        result[k]=dict(high=order.tolist(),scores=scores.tolist())
    return result
def run(q,s):
    save(D/'predictions.json',forecasts(q))
    save(D/'start.json',dict(before=parent.now(),predictions=file_sha(D/'predictions.json')))
    t,old,log=n.runner(D,3600,14)
    orig=q['cases'];size=len(orig);rows=orig+orig[:(-size)%8]
    zone=t.from_numpy(e.spanmap(rows)).cuda()
    token,slot,mate,starts,counts=layout(orig)
    pad=int(zone[len(orig):].sum())
    padded=np.r_[np.arange(len(token)),np.arange(pad)]
    def write(k,v):np.save(D/(k+'.npy'),old.bits(t.cat(v)[:size]))
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        xs=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        fields=[[x[0]] for x in xs];meta=[x[1:3] for x in xs];del xs
        for l in range(40):
            gather={};tests=[]
            if l%4==0:check_write(D,2**30)
            early=l in LS
            if early:
                mat={k:t.from_numpy(np.asarray(v[padded],dtype=np.int64)).cuda() for k,v in masks(l,mate).items()}
                mat['reset']=mat['rotate']=mat['V512']
                def get(k):return t.from_numpy(np.array(bf(n.D,f'{l}_'+k)[mate[padded]])).view(t.bfloat16).cuda()
                donor={key:get(key) for key in ['z','g','u']}
                base=t.from_numpy(np.array(bf(n.D,f'{l}_z')[padded])).view(t.bfloat16).cuda()
                gold=t.from_numpy(np.array(bf(ps.D,str(l)+'M')[mate[padded]])).view(t.bfloat16).cuda()
                start=0
            with net.block(l) as layer:
                for j,(mask,rot) in enumerate(meta):
                    X=fields[j];zone0=zone[8*j:8*j+8]
                    if l==5:X=[X[0]]*len(ARMS)
                    if early:
                        stop=start+int(zone0.sum());loc=slice(start,stop)
                    def branch(key):
                        def patch(_,args,y):
                            if key==ARMS[k]:
                                y[zone0]=donor[key[0]][loc]
                        return patch
                    def zpatch(_,args):
                        v=args[0];arm=ARMS[k]
                        if k==0:tests.append((v[zone0]==base[loc]).all())
                        elif k==1:v[zone0]=donor['z'][loc]
                        elif k==15:
                            if l==5:
                                vals=v[zone0];vals[:,3274]=donor['z'][loc,3274];v[zone0]=vals
                        elif arm in mat:
                            vals=v[zone0];ix=mat[arm][loc]
                            alt=donor['z'][loc].gather(1,ix)
                            if k==14:
                                diff=alt.float()-vals.gather(1,ix).float()
                                ix=(ix+1)%n.DIM
                                alt=(vals.gather(1,ix).float()+diff).to(v.dtype)
                            vals.scatter_(1,ix,alt);v[zone0]=vals
                        return (v,)
                    def check(_,args,y):
                        if k==1:tests.append((y[zone0]==gold[loc]).all())
                    def head(_,args):heads.append(args[0][:,-1,768:896].clone())
                    def unit(_,args):
                        x=args[0]
                        if k==13:x[:,-1,9998]=units[0]
                        units.append(x[:,-1,9998].clone())
                        return (x,)
                    heads=[];units=[]
                    with ExitStack() as hooks:
                        if early:
                            hooks.enter_context(layer.mlp.gate_proj.register_forward_hook(branch('gate')))
                            hooks.enter_context(layer.mlp.up_proj.register_forward_hook(branch('up')))
                            hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(zpatch))
                            hooks.enter_context(layer.mlp.down_proj.register_forward_hook(check))
                        if l==28:hooks.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(head))
                        if l==34:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(unit))
                        for k,x in enumerate(X):X[k]=old.apply(layer,x,mask,rot)
                    fields[j]=X
                    if early:start=stop
                    if l==28:gather.setdefault('heads',[]).append(t.stack(heads,1))
                    if l==34:gather.setdefault('units',[]).append(t.stack(units,1))
                    if l in (5,9,11,27,33,39):
                        gather.setdefault('last'+str(l+1),[]).append(t.stack([x[:,-1] for x in X],1))
            if early:
                need(start==len(padded) and len(tests)==len(rows)//4 and t.stack(tests).all().item(),'donor/own parity')
                del mat,donor,base,gold
            for name,parts in gather.items():write(name,parts)
            log('B'+str(l),l+1,41)
        end=t.cat([t.stack([x[:,-1] for x in v],1) for v in fields])[:size]
        del fields
        scores=[]
        for x in end.transpose(0,1):
            out=[]
            for w in x.split(64):
                y=net.logits(t.nn.functional.pad(w,(0,0,0,64-len(w))))[:len(w)].float()
                vals,ix=y.topk(2,1)
                groups=t.stack([t.logsumexp(y[:,c],1) for c in q['design']['choices']],1)
                out.append(t.cat([groups,ix,vals,t.logsumexp(y,1,keepdim=True)],1))
            scores.append(t.cat(out).cpu().numpy())
        np.save(D/'scores.npy',np.stack(scores,1));log('done',41,41)

def projections(X,ref,pairs):
    keys,ix=np.unique(pairs,return_inverse=True)
    A=np.zeros((len(keys),X.shape[1]+1))
    np.add.at(A,ix,np.column_stack([X,ref])*ref[:,None])
    draws=np.random.default_rng(4472).multinomial(len(keys),np.full(len(keys),1/len(keys)),4000)@A
    need((draws[:,-1]>0).all(),'reference')
    lo,hi=np.quantile(draws[:,:-1]/draws[:,-1:],[.025,.975],axis=0)
    return h.project(X,ref),lo,hi

@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    rows=q['cases'];L=len(rows)
    raw=np.load(D/'scores.npy')
    old=np.load(ps.D/'scores.npy')
    need(np.isfinite(raw).all() and np.array_equal(raw[:,0,:15],old[:,0,:15]),'decisions')
    for l in [28,34,40]:
        last=np.load(D/f'last{l}.npy',mmap_mode='r')
        need(np.array_equal(last[:,0],np.load(n.mt.D/f'last{l}.npy',mmap_mode='r')[:,0]),'endpoint')
        if l<=34:need(np.array_equal(last[:,10],last[:,13]),'pre-reset')
    units=n.f64(np.load(D/'units.npy'))
    need(np.array_equal(units[:,0],units[:,13]),'reset')
    Y=np.array([x['gold'] for x in rows]);mate=np.arange(L)^1;T=Y[mate]
    pred=b.color(raw.reshape(-1,16),q).reshape(L,-1)
    need(np.array_equal(pred[:,0],Y),'baseline')
    d=h.margin(raw,Y,T)
    ref=h.margin(np.stack([raw[:,0],raw[mate,0]],1),Y,T)[:,1]
    uz=units-units[:,:1];zr=units[mate,0]-units[:,0]
    masks=r.groups(q,s);ids=np.array([x['pair'] for x in rows])
    X=np.column_stack([d,d[:,10]-d[:,6],d[:,10]-d[:,8],d[:,10]-d[:,14],
                       d[:,10]-d[:,13],d[:,1]-d[:,2]-d[:,3],d[:,10]-d[:,7]])
    labels=ARMS+['V-N','V-R','V-rotate','V-reset','all-gate-up','V-P']
    hit=pred==T[:,None];damage=pred!=Y[:,None]
    stats=[];tab=[];rep={}
    for name,mask in masks.items():
        need(np.array_equal(mask,masks[name][mate]),'pairing')
        g=rep[name]=dict(n=int(mask.sum()),pairs=int(len(np.unique(ids[mask]))))
        if name!='guard':
            beta,lo,hi=projections(X[mask],ref[mask],ids[mask])
            rel=h.project(X[mask],d[mask,1])
            unit=h.project(uz[mask],zr[mask])
        for j,k in enumerate(ARMS if name=='guard' else labels):
            v=dict(group=name,arm=k,n=g['n'],pairs=g['pairs'],hit=None,both=None,damage=None,
                   beta=None,lo=None,hi=None,rel=None,unit=None)
            if name!='guard':
                v.update(beta=float(beta[j]),lo=float(lo[j]),hi=float(hi[j]),rel=float(rel[j]))
                if j<len(ARMS):
                    v.update(hit=int(hit[mask,j].sum()),both=int((hit[mask,j]&hit[mate[mask],j]).sum()//2),
                             unit=float(unit[j]))
            if j<len(ARMS):v['damage']=int(damage[mask,j].sum())
            stats.append(v);g[k]=v
    rep['pass_V512']=rep['new']['pairs']>=20 and all(g['all']['beta']>=.10 and g['V512']['rel']>=.50
        and all(g[k]['beta']>=.05 and g[k]['lo']>0 for k in ['V-N','V-R','V-rotate'])
        for g in [rep['newNP'],rep['newPN']])
    rep['strong_B5U3274']=all(g['B5U3274']['beta']>=.1 and g['B5U3274']['lo']>0
        for g in [rep['PtestNP'],rep['PtestPN']])
    forecasts0=read(D/'predictions.json')
    need(forecasts0==forecasts(q) and file_sha(D/'predictions.json')==read(D/'start.json')['predictions'],'forecast')
    damage0=damage[:,10]&masks['guard']
    total=int(damage0.sum());captured={k:int(damage0[v['high']].sum()) for k,v in forecasts0.items()}
    rep['risk']=dict(total=total,captured=captured,passed=total>=10 and
                  10*(captured['combined']-max(captured['weak'],captured['B5']))>=total)
    for i,row in enumerate(rows):
        tab.append(dict(case_id=row['case_id'],panel=row['panel'],name=row['name'],pair=row['pair'],
          order=row['order'],own=int(Y[i]),other=int(T[i]),first=pred[i].tolist(),
          natural=float(ref[i]),margin=d[i].tolist(),z=units[i].tolist()))
    return rep,tab,stats

if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,5)
