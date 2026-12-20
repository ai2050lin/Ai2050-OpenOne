"""Observe module boundaries missing in P4516. Replay each old endpoint exactly. No replacement."""
from p4517_base import *
def config17(q,m,rows):
    spec=dict(question='Can a precise residual accounting isolate the role of B34/9998 in correcting a stable genus bias? P4509 used selected ten non-white colors and interventions. Here use every native column, the original 11 groups including white, and no perturbations. No existing field contains these native products on P4516 aliases and genera.',
      selection='All two shared layouts NP1 PN4 from layout16, not selected for hits. Existing full-vocab pilot already passed on identical inputs P4515 and P4516. Reuse all four original states for verification. Hook only the final position for previously missing signals. No duplicate full hidden arrays. Pre-exposed 616 species, 109 genera. No dose sweep, patch, parameter write or inference of necessity.',
      record='Every block native head concatenation, post attention residual, SwiGLU products, 48 real vocabulary-row projections through output columns and gamma. Gate and up on B34. Keep BF16 states, FP32 weight projections without TF32. Record RMS and true vocabulary rows on final boundary. Check all 41 saved boundaries exact for four positions, top-two ids and 11 logsumexp groups exactly. Only non-leading padded 64 with causal mask.',
      analysis='Symmetric change in final inverse RMS times linear logit plus symmetric scale term and numerical remainder. Integrate color group softmax along the actual native logit segment. Compare full taxon vs genus, both layouts, aggregate all 616 and stable direct correctors separately. Exact ledger to 1e-4 with separately disclosed rounding term. Absolute group projection errors <.20 mean per output difference vector component before calling the nongate components interpretable. Separate final-score accounting from early lens, no causal reading. For all matched color changes test B34 9998 alone and prior B28/H6 B30/H5 and B34 1703 against rest, same-budget controls by down weight projection and a single training-selected native unit. Whole family left out. Need R>.10 in both forms, improve >.05 lower>0 vs controls for a predictive candidate. No claims when <20 matched independent genera and 10 families. Post hoc rankings only exploratory.',
      budget='9 GiB host, 12 GiB free GPU, disk <=14 GiB, serial Qwen3 BF16 streaming, no center. 2700s limit.')
    p=plan17(q,__file__,spec,extra=['p4508_local.py','p4440_order.py','p4474_rescue.py'])
    p.update(total=len(rows),inputs_digest=digest(rows),order=digest([list(k)for k in m['keys']]))
    return p
def reference17(m,ids,l):
    a=m['idx'][ids];out=np.empty((len(ids),4,5120),dtype=np.uint16)
    for k,d in enumerate([DG,OD,RD,D16]):
        loc=np.flatnonzero(a[:,0]==k)
        x=np.load(d/f'hs{l}.npy',mmap_mode='r')
        out[loc]=x[a[loc,1]]
    return out
def native17(q,m,rows):
    t,old,log=gpu_entry(D17)
    n=len(rows);n0=(-n)%8;ids=[v['j']for v in rows];batch=rows+rows[:n0]
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices'];vocab=sum(net.hues,[])
        weight=net.net.lm_head.weight[vocab].float()*net.net.model.norm.weight.float()
        need(len(vocab)==48 and weight.shape==(48,5120),'vocab')
        hs=[];pos=[];ii=t.arange(8,device='cuda')
        for j in range(0,len(batch),8):
            r=[dict(u,ids=u['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(u['ids'])))for u in batch[j:j+8]]
            x,mask,rot,k=old.inputs(net,r);hs.append(x);pos.append(k)
        need(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'mask')
        def bits17(x):return old.bits(x)
        save(D17/'header.json',dict(vocab=vocab,eps=net.cfg.rms_norm_eps,shapes=[net.H,net.cfg.intermediate_size,net.width]))
        np.save(D17/'readout.npy',weight.cpu().numpy())
        log('ready',1,43)
        for l in range(41):
            check_write(D17,round((40-l)*(n*56000+8*2**20)+1024*2**20))
            selected=t.cat([h[ii[:,None],p]for h,p in zip(hs,pos)])[:n]
            need(np.array_equal(bits17(selected),reference17(m,ids,l)),'reference '+str(l))
            if l==40:break
            with net.block(l) as layer:
                ml=layer.mlp;att=layer.self_attn;items=defaultdict(list)
                def pick(tag):
                    def hook(module,x):items[tag].append(x[0][ii,last].contiguous())
                    return hook
                hooks=[att.o_proj.register_forward_pre_hook(pick('head')),layer.post_attention_layernorm.register_forward_pre_hook(pick('mid')),ml.down_proj.register_forward_pre_hook(pick('z'))]
                if l==34:
                    def pickout(tag):
                        def hook(module,x,y):items[tag].append(y[ii,last].contiguous())
                        return hook
                    hooks.extend([ml.gate_proj.register_forward_hook(pickout('gate')),ml.up_proj.register_forward_hook(pickout('up'))])
                try:
                    for j,h in enumerate(hs):
                        last=pos[j][:,-1]
                        hs[j]=old.apply(layer,h,mask,rot)
                finally:
                    for hk in hooks:hk.remove()
                a={key:bits17(t.cat(vals)[:n]) for key,vals in items.items()}
                if l==34:
                    prod=ml.act_fn(t.cat(items['gate']))*t.cat(items['up'])
                    need(t.equal(prod,t.cat(items['z'])),'B34 product')
                    del prod
                a['o']=(weight@att.o_proj.weight.float()).cpu().numpy()
                a['down']=(weight@ml.down_proj.weight.float()).cpu().numpy()
                a['norm']=ml.down_proj.weight.float().norm(dim=0).cpu().numpy()
                a['hnorm']=att.o_proj.weight.float().reshape(5120,40,128).norm(dim=(0,2)).cpu().numpy()
                need(a['z'].shape==(n,net.cfg.intermediate_size) and a['head'].shape==a['mid'].shape==(n,5120),'shapes')
                np.savez(D17/f'b{l}.npz',**a)
                del items,a
            log('B'+str(l),l+2,43)
        raw=[];final=selected[:,3]
        for h in final.split(64):
            raw.append(net.logits(t.nn.functional.pad(h,(0,0,0,64-len(h))))[:len(h),vocab].float().cpu().numpy())
        scores=tr.live.base.util.logits(t,net,final[:,None])[:,0]
        need(np.array_equal(scores[:,:15],join16(m)[ids,:15]),'real logits vs prior')
        real=np.concatenate(raw)
        from scipy.special import logsumexp
        check=np.stack([logsumexp(real[:,[vocab.index(tid)for tid in choice]].astype(float),1)for choice in net.hues],1)
        need(np.max(abs(check-scores[:,:11]))<1.e-5,'group')
        np.save(D17/'token.npy',real)
        log('complete',43,43)
def main17():
    act=sys.argv[1];need(act in ['plan','local','verify'],'action');q=prior17();m=layout16()
    rows=prompts17(m);plan=config17(q,m,rows)
    print(parent.now(),len(rows),digest(plan),flush=True)
    check_write(G17,14*2**30)
    if act=='plan':return
    if act=='local':
        with GpuLease():
            d,ix=begin16(G17,plan,True)
            try:
                save(d/'questions.json',rows);os.environ.update(AI2050_TEST_WORK_DIR=str(D17))
                log=cpu_log(d)
                for j,h in enumerate([DG,OD,RD,D16]):
                    files15(h,[f'hs{l}.npy'for l in range(41)])
                    log('hash'+str(j),j+1,4)
                native17(q,m,rows);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G17/'offline_plan.json')==plan and read(D17/'questions.json')==rows,'plan')
    print(parent.now(),check17(G17))
if __name__=='__main__':main17()
