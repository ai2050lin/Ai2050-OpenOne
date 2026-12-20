"""Natural token-level gated MLP signals before part cue, to two fixed V projections."""
from p4490_base import *
import p4490_alias as alias
from contextlib import ExitStack
ROOT=BASE/'units';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='8eb06f0b70da208bf926d20892ab9e1adf8f874ac124ab7b10eead2cb633513e'
LS=[*range(5,13),*range(20,28)]
K=16
METHODS=['shared','energy','random']
def prior():prior90();checkmod(alias,PAR)
def design():
    return plan90(__file__,'units','原生门控乘积如何形成跨名可辨的物名内容',
       '同属个体差在开发学名与俗名间同向、且实际连到两处 V 的原生单元，能更稳定地定位同一物种。',
       '固定两个八块区间，在物名各词片取真实门控与上投影。全维均值核和原生乘积的直接 V 贡献分开记账。只按开发属名单选单元。',
       'New natural operands missing in P4489 and P4473 (different cards). No extra species. Reuse frozen '
       'P4489 positions, receive RMS and V. Each unit maps via Wv gamma Wdown[:,j]. Per head mean '
       'over name positions of product times inverse receiving RMS. Rank sum of dev paired taxon-common '
       'contrast products weighted by squared projected length. 16/block vs energy (mean squared contrast), '
       'random. Retain native BF16 selected products, top g and u, all scores, full mean activation Gram '
       'by eight-block window (normalized on dev per block). Require natural full window projection '
       'relative error <.05 to P4489 increments, stated rounding limits. Primary 256 selected unit '
       'individual score kernel concatenates normalized contributions (RMS factors times projection norm) '
       'for both heads and all blocks. Both frames within-genus >=.75 gain >=.10 lower>0 vs energy random '
       'raw V and spelling, reciprocal >=.50. Functional gate LOFO V color effect R>.10 both single and '
       'interaction gain>=.05 lower>0 vs zero energy random. Other comparisons descriptive incl full '
       'activation vs input. 4000 family samples seed4475. CUDA 2700s, 72 MiB, no editing.',
       dict(parent=PAR,blocks=LS,methods=METHODS,k=K),['p4490_alias.py'],True)
def selectors(l,score0):
    return np.stack([*[np.argsort(-v,kind='stable')[:K] for v in score0],
                 np.random.default_rng(4490+l).permutation(score0.shape[1])[:K]])
def weights90(l):
    z=np.load(span.D/f'b{l}.npz')
    return f64(z['V'])*f64(z['gamma'])[None],z['norm'].astype(float)
def windows(l):return 5 if l<13 else 20
@threadpool_limits.wrap(limits=3)
def run(q,s):
    (keep,ix,si,pos),names=contract(q)
    t,old,log=runner(D)
    rows=q['cases'];reg=paths.role(rows)
    sel=np.where((reg==2)&(np.arange(TOTAL)[:,None]%8<4))
    need(np.array_equal(keep[si],sel[0]) and np.array_equal(sel[1],np.load(span.D/'slots.npz')['physical']),'index')
    p=np.zeros((868,len(si)),np.float32)
    p[si,np.arange(len(si))]=1/np.bincount(si)[si]
    save(D/'source.json',dict(grid=digest(q),span=rank.PAR))
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        states=[];meta=[];slices=[]
        for j in range(0,TOTAL,8):
            x,mask,rot,_=old.inputs(net,rows[j:j+8]);states.append(x);meta.append((mask,rot))
            use=(sel[0]>=j)&(sel[0]<j+8)
            slices.append((t.tensor(sel[0][use]-j,device='cuda'),t.tensor(sel[1][use],device='cuda')))
        T=t.tensor(p,device='cuda')
        w={h0:tuple(t.tensor(v,device='cuda',dtype=t.float32) for v in weights90(h0)) for h0 in HEAD}
        sums={};grams={}
        for l in range(28):
            disk(D)
            with net.block(l) as layer:
                ml=layer.mlp;v0={k:[] for k in ['x','g','u','z']}
                def hook(k):
                    def grab(_,args,out):
                        a0,c0=slices[len(v0[k])]
                        v0[k].append((args[0] if k in ['x','z'] else out)[a0,c0].contiguous())
                    return grab
                with ExitStack() as stack:
                    if l in LS:
                        for k,mod in [('x',ml.gate_proj),('g',ml.gate_proj),('u',ml.up_proj),('z',ml.down_proj)]:
                            stack.enter_context(mod.register_forward_hook(hook(k)))
                    for j,(mask,rot) in enumerate(meta):
                        states[j]=old.apply(layer,states[j],mask,rot)
                if l in LS:
                    group=windows(l)
                    data={k:t.cat(v,0) for k,v in v0.items()};v0.clear()
                    need(t.equal(ml.act_fn(data['g'])*data['u'],data['z']),'product')
                    def add(kernel,x):
                        m=T@x.float()
                        a=t.nn.functional.normalize(m-m[:188].mean(0),dim=1)
                        key=kernel+str(group)
                        grams[key]=grams.get(key,0)+(a@a.T)/8
                    add('x',data['x']);add('gate',ml.act_fn(data['g']));add('up',data['u']);add('z',data['z'])
                    z=data['z'].float();maps=[];dev=[]
                    for h0 in HEAD:
                        b0,inv=w[h0]
                        A=ml.down_proj.weight.float().T@b0.T
                        maps.append(A)
                        val=(z@A)*inv
                        label=(group,h0)
                        sums[label]=sums.get(label,0)+val
                        dev.append((T[:188]@(z*inv)).reshape(47,2,2,-1))
                    delta=t.stack([v[:,0]-v[:,1] for v in dev]).float()
                    power=t.stack(maps).square().sum(-1)
                    shared=(((delta[:,:,0]*delta[:,:,1]).sum(1))*power).sum(0)
                    energetic=(delta.square().sum((1,2))*.5*power).sum(0)
                    scores=t.stack([shared,energetic]).cpu().numpy()
                    need(np.isfinite(scores).all() and np.max(scores[0]-scores[1])<1e-4,'score')
                    ids=selectors(l,scores);take=t.tensor(ids.ravel(),device='cuda')
                    np.savez(D/f'b{l}.npz',ids=ids,scores=scores,
                       links=t.stack(maps)[:,take].cpu().numpy(),z=old.bits(data['z'][:,take]),
                       g=old.bits(data['g'][:,take[:K]]),u=old.bits(data['u'][:,take[:K]]))
                    del data,z,maps,dev
            if l%3==0 or l in LS:log('B'+str(l),l+1,29)
        errors={}
        for key,m in sums.items():
            band,h0=key
            ref=np.load(span.D/f'b{h0}.npz')['pieces'][4 if band==5 else 8]
            e0=span.err(m.cpu().numpy().astype(float),ref.astype(float))
            need(e0<.05,'full V projection')
            errors[f'{band}_{h0}']=e0
        save(D/'projection.json',errors)
        np.savez(D/'kernels.npz',**{k:x.cpu().numpy() for k,x in grams.items()})
        log('done',29,29)
def locked(q):
    (keep,ix,si,pos),names=contract(q)
    n=np.bincount(si)
    inv=[weights90(l)[1] for l in HEAD]
    table=[];v={k:[] for k in METHODS}
    for l in LS:
        a=np.load(D/f'b{l}.npz')
        need(np.array_equal(a['ids'],selectors(l,a['scores'])),'rank')
        z=f64(a['z'])
        Ls=a['links'].astype(float)
        for i,key in enumerate(METHODS):
            sec=slice(K*i,K*(i+1))
            for w,link in zip(inv,Ls):
                sm=np.zeros((868,K));np.add.at(sm,si,z[:,sec]*w)
                v[key].append(sm/n[:,None]*np.linalg.norm(link[sec],axis=1))
            for j,u in enumerate(a['ids'][i]):
                table.append(dict(block=l,unit=int(u),selection=key,rank=j+1,shared=float(a['scores'][0,u]),
                     energy=float(a['scores'][1,u]),b28=float(np.linalg.norm(Ls[0,K*i+j])),
                     b30=float(np.linalg.norm(Ls[1,K*i+j]))))
    return {k:alias.unit_kernel(np.concatenate(a,1)) for k,a in v.items()},table
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *args:None
    log('lock',0,5)
    data,table=locked(q)
    with np.load(D/'kernels.npz') as m:
        for k,v in m.items():
            need(np.isfinite(v).all() and np.max(abs(v.diagonal()-1))<.001,'gram')
            data[k]=v.astype(float)
    for k in ['z','x','gate','up']:data[k]=(data[k+'5']+data[k+'20'])/2
    log('predict',1,5)
    f=fam(q);X=center(np.load(effect.D/'scores.npy'));y=X[:,0]-X[:,2]
    yy=alias.as_rows(y)
    preds={k:alias.as_cases(alias.lofo(K0,f,yy)) for k,K0 in data.items()}
    stock=np.load(alias.D/'scores.npz')
    log('score',2,5)
    report={};summary=[];arr=dict(pred=np.stack(list(preds.values())),methods=np.array(list(preds)))
    for i,frame in enumerate(FRAMES):
        sl=paired_rows(i);ix=slice(i*HOLD,(i+1)*HOLD)
        c=report[frame]={}
        sim={k:v[sl,sl][::2,1::2] for k,v in data.items()}
        for k in ['V','spell']:sim[k]=stock[frame+'_'+k]
        scores={}
        for k,m in sim.items():
            tmp=np.zeros((340,340));tmp[::2,1::2]=m
            scores[k]=alias.score2(tmp)
            arr[frame+'_'+k]=m
        for k0 in data:
            z=scores[k0];v=preds[k0][ix]
            obj=stats(y[ix],v,y[ix]*0,f)
            entry=dict(correct=float(z['hit'].sum()),mutual=int(z['mutual'].sum()),pairs=int(z['pairwin'].sum()),
                      single=obj['record']['R'][0],double=obj['interaction']['R'][0])
            summary.append(dict(frame=frame,method=k0,**entry))
            c[k0]=dict(**entry,rate=ratio(z['hit'],np.ones(85),f),functional=obj)
        u=c['shared']
        u['gains']={k:ratio(scores['shared']['hit']-scores[k]['hit'],np.ones(85),f) for k in ['random','energy','V','spell']}
        u['located']=bool(u['mutual']>=85 and u['rate'][0]>=.75 and all(d[0]>=.10 and d[1]>0 for d in u['gains'].values()))
        u['control']={k:stats(y[ix],preds['shared'][ix],preds[k][ix],f) for k in ['energy','random']}
        u['function']=bool(all(x['passed'] for g in [u['functional'],*u['control'].values()] for x in g.values()))
        log(frame,3+i,5)
    if first:np.savez(D/'results.npz',**arr)
    with np.load(D/'results.npz') as a:need(all(np.array_equal(v,a[k]) for k,v in arr.items()),'readback')
    log('done',5,5)
    return report,table,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
