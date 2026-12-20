"""P4487 natural MLP inputs, prefix samples, locked dev-only candidate sets."""
from p4487_common import *
ROOT=BASE/'field';D=ROOT/'local';PF=ROOT/'preflight.json'
K=64; METHODS=['slope','active','product','random']
def design():
    return study(__file__,'field','物种和部位双差的局部乘积候选',
       '只用开发属的系数部位差乘物名主差，寻找可复用的乘积单元。',
       '复用旧题前缀，补齐末位置原生 MLP 输入，另测无色词提示的改写。按开发属固定每块四组各64个单元。',
       'New form pilot 64 first: top1 among 11 >=65% overall and >=55% per part/name then full, '
       'repeat this gate on each frame. Compare old NP scores exactly through top2 logits, '
       'B31/2063 and B34/9998 products. Rank by RMS of part main difference of dz/dg times '
       'species main dg plus analogous up term, times down column norm. Controls RMS(z), '
       'RMS interaction(z) weighted by same norm, random seed 4487+block. No test ranks. '
       'Diagnostic selection only. Halt on mismatch. CUDA 2700s, 384MiB.',
       getgrid(),dict(K=K,blocks=BLOCKS,layers=BOUNDS,methods=METHODS),gpu=True)
def prior():parent_check()
def oldix():return pair.grid()[0,:DEV+HOLD]
def ranking(t,ml,G,U,Z,l):
    g,u,z=[v[:DEV].float().reshape(-1,2,2,2,v.shape[-1]) for v in [G,U,Z]]
    def part(y):return (y[:,0]-y[:,1]).mean(1)
    def species(y):return (y[:,:,0]-y[:,:,1]).mean(1)
    sig=g.sigmoid();a=u*sig*(1+g*(1-sig));bb=g*sig
    d=part(a)*species(g)+part(bb)*species(u)
    norm=ml.down_proj.weight.float().norm(dim=0)
    def rms(y):return y.flatten(0,-2).square().mean(0).sqrt()*norm
    scores=t.stack([rms(d),rms(z),rms((z[:,0,0]-z[:,0,1])-(z[:,1,0]-z[:,1,1])),norm]).cpu().numpy()
    order=np.array([np.argsort(-x,kind='stable')[:K] for x in scores[:3]]+
            [np.random.default_rng(4487+l).permutation(len(scores[0]))[:K]])
    return scores,order
def run(q,s):
    save(D/'questions.json',q)
    t,old,log=runner(D)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];ii=t.arange(8,device='cuda')
        for off,tag,rows in [(0,'pilot',q['cases'][TOTAL:]),(40,'main',both(q))]:
            groups=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
            for l in range(40):
                disk(D);store={}
                if off and l in BOUNDS:
                    v=t.cat([x[ii[:,None],pos[:,[0,2]]] for x,_,_,pos in groups[(DEV+HOLD)//8:]])
                    np.save(D/f'prefix{l}.npy',old.bits(v))
                def hook(k,pre=False):
                    def f(m,inp,out=None):
                        y=inp[0] if pre else out
                        store.setdefault(k,[]).append(y[:,-1].clone())
                    return f
                with net.block(l) as layer:
                    ml=layer.mlp
                    with ExitStack() as stack:
                        if off and l in BLOCKS:
                            stack.enter_context(ml.gate_proj.register_forward_pre_hook(hook('x',True)))
                            stack.enter_context(ml.gate_proj.register_forward_hook(hook('g')))
                            stack.enter_context(ml.up_proj.register_forward_hook(hook('u')))
                            stack.enter_context(ml.down_proj.register_forward_pre_hook(hook('z',True)))
                        for i,(x,mask,rot,pos) in enumerate(groups):
                            groups[i]=(old.apply(layer,x,mask,rot),mask,rot,pos)
                    if store:
                        np.save(D/f'x{l}.npy',old.bits(t.cat(store['x'])))
                        v=[t.cat(store[k]) for k in 'guz']
                        scores,ids=ranking(t,ml,*v,l)
                        ix=np.unique(np.r_[ids.ravel(),9998,2063])
                        sel=t.as_tensor(ix,device='cuda')
                        np.savez(D/f'unit{l}.npz',scores=scores,ids=ids,ix=ix,
                            **{k:old.bits(a[:,sel]) for k,a in zip('guz',v)})
                if l%4==3 or l==0:log(tag+str(l),off+l+1,81)
            raw=base.util.logits(t,net,t.cat([x[:,-1] for x,*_ in groups])[:,None,:])[:,0]
            np.save(D/(tag+'.npy'),raw);save(D/(tag+'.json'),gate(raw,q))
            need(gate(raw,q)['passed'],'format '+tag)
        log('done',81,81)
def score(q,s,first):
    need(q==read(D/'questions.json'),'questions')
    raw=np.load(D/'main.npy');tab=[];ov={}
    gates={k:gate(v,q) for k,v in [('pilot',np.load(D/'pilot.npy')),('card',raw[:DEV+HOLD]),('profile',raw[DEV+HOLD:])]}
    need(all(x['passed'] for x in gates.values()),'format')
    ix=oldix();need(np.array_equal(raw[:len(ix),:15],np.load(fresh.D/'main_base.npz')['scores'][ix,:15]),'logits')
    for l in BLOCKS:
        z=np.load(D/f'unit{l}.npz');ids=z['ids']
        need(np.isfinite(z['scores']).all() and np.load(D/f'x{l}.npy',mmap_mode='r').shape==(TOTAL,5120),'size')
        for i,k in enumerate(METHODS):
            for j,u in enumerate(ids[i]):
                tab.append(dict(block=l,method=k,rank=j+1,unit=int(u),slope=float(z['scores'][0,u]),
                      active=float(z['scores'][1,u]),product=float(z['scores'][2,u]),norm=float(z['scores'][3,u])))
        if l in (31,34):
            u=2063 if l==31 else 9998
            ref=np.load(fresh.D/('main_31.npz' if l==31 else 'main_address.npz'))
            for k,k0 in [('z','z'),('g','gate'),('u','up')]:
                need(np.array_equal(z[k][:len(ix),np.searchsorted(z['ix'],u)],ref[k0][ix].reshape(-1)),'unit')
        ov[str(l)]=dict(top=int(ids[0,0]),overlap=[len(set(ids[0])&set(j)) for j in ids])
    return dict(gates=gates,old=len(ix),groups=ov,scope='discovery only'),tab,[]
if __name__=='__main__':launch(ROOT,design,run,score,prior,True)
