"""Actual in-memory input table rotations and after-B0 controls, with native precision invariants."""
from p4464_input import (np,D,PF,PLAN,ARMS,src,parent,save,need,file_sha,runtime_identity,check_write,
    rotations,r,source,state)
import time
def run(q,sel):
    import torch as t
    import psutil
    import p4440_order as old
    old.t=t
    t.manual_seed(4440)
    proc=psutil.Process()
    start=time.monotonic()
    def log(step,i,n):
        sec=time.monotonic()-start
        msg=(f'{parent.now()} {step} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()} peak_host_MiB={proc.memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (D/'output.log').open('a',encoding='utf8') as f:print(msg,file=f,flush=True)
        if sec>=2700:raise TimeoutError('budget')
        check_write(D,2*2**30)
        need(min(parent.ram())>=2*2**30 and t.cuda.mem_get_info()[0]>2*2**30,'guard')
    need(t.cuda.is_available() and t.cuda.is_bf16_supported() and min(parent.ram())>=9*2**30 and
         t.cuda.mem_get_info()[0]>=12*2**30,'initial resources')
    old.log=log
    log('start',0,1)
    save(D/'runtime.json',dict(machine=t.cuda.get_device_name(),runtime=runtime_identity(),plan=file_sha(PLAN),
         receipt=file_sha(PF),snapshot=q['snapshot'],seed=4440))
    choices=q['design']['choices']
    ids=sum(choices,[])
    rows=q['cases']
    n=len(rows)
    active=np.array(sel['active'])
    off=np.setdiff1d(np.arange(n),active)
    swap=np.array(sel['swaps'])
    x,vals=rotations(q,sel)
    def gpu(array):return t.from_numpy(array.astype(np.float32)).cuda().to(t.bfloat16)
    def same(y,v,why):need(np.array_equal(old.bits(y),v),why)
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        E=net.net.model.embed_tokens.weight
        U=net.net.lm_head.weight
        need(E.data_ptr()!=U.data_ptr() and not net.cfg.tie_word_embeddings,'untied')
        tokens=t.tensor(sel['tokens'],device='cuda')
        oldrows=E[tokens].clone()
        urows=U[tokens].clone()
        need(t.equal(oldrows,gpu(x)),'original')
        changed={k:gpu(val) for k,val in vals.items()}
        np.savez(D/'updates.npz',original=old.bits(oldrows),**{k:old.bits(v) for k,v in changed.items()})
        def inject(indices):
            xs=[];groups=[]
            for i in range(0,len(indices),8):
                v,m,rot,pos=old.inputs(net,[rows[j] for j in indices[i:i+8]])
                xs.append(v)
                groups.append((m,rot,pos))
            return xs,groups
        arms={}
        swap_input=swap[:,0].tolist()
        while len(swap_input)%8:swap_input.append(swap_input[0])
        xs,groups=inject(swap_input)
        for j,(a0,b0) in enumerate(swap):
            p=rows[a0]
            pos=[i+64-len(p['ids']) for i in p['spans']['N']]
            donor=rows[b0]
            xs[j//8][j%8,pos]=E[[donor['ids'][i] for i in donor['spans']['N']]]
        arms['substitute']=(xs,groups,len(swap))
        diff={}
        for code in ARMS:
            subset=np.arange(n) if code=='plus' else active
            try:
                if code in changed:E.index_copy_(0,tokens,changed[code])
                xs,groups=inject(subset)
                arms[code]=(xs,groups,len(subset))
            finally:
                E.index_copy_(0,tokens,oldrows)
            need(t.equal(E[tokens],oldrows) and t.equal(U[tokens],urows),'restore')
        target_pos=t.tensor([pos+64-len(rows[i]['ids']) for pos,i in zip(sel['indices'],active,strict=True)],device='cuda')
        batch=t.arange(8,device='cuda')
        def dump(l):
            natural=state(l)
            for key,(hs,meta,count) in arms.items():
                value=old.bits(t.cat([v[batch[:,None],p[:,[0,3]]] for v,(_,_,p) in zip(hs,meta,strict=True)]))[:count]
                if key=='substitute':need(np.array_equal(value,natural[swap[:,1]]),'substitute '+str(l))
                else:
                    if key=='plus':
                        need(np.array_equal(value[off],natural[off]),'nonuser '+str(l))
                        value=value[active]
                    if l==0 and key.startswith('early'):need(np.array_equal(value,natural[active]),'before B0')
                    if l in [0,1,4,20,27,33,34,35,36,37,38,39,40]:
                        np.save(D/f'{key}_hs{l:02d}.npy',value,allow_pickle=False)
        dump(0)
        for l in range(40):
            with net.block(l) as layer:
                for key,(hs,meta,count) in arms.items():
                    products=[]
                    def catch(_,args):products.append(args[0][:,-1,9998].clone())
                    handle=layer.mlp.down_proj.register_forward_pre_hook(catch) if l==34 else None
                    early=key.startswith('early') and l==0
                    if early:
                        add=(changed['plus' if key=='earlyPlus' else 'minus'].float()-oldrows.float()).repeat_interleave(8,dim=0)
                        steps=[]
                    for i,(mask,rot,_) in enumerate(meta):
                        y=old.apply(layer,hs[i],mask,rot)
                        if early:
                            s=slice(8*i,8*i+8)
                            before=y[batch,target_pos[s]].float()
                            y[batch,target_pos[s]]=(before+add[s]).to(t.bfloat16)
                            steps.append(y[batch,target_pos[s]].float()-before)
                        hs[i]=y
                    if early:diff[key]=t.linalg.vector_norm(t.cat(steps),dim=1).cpu().numpy()
                    if handle:
                        handle.remove()
                        z=old.bits(t.cat(products))[:count]
                        if key=='plus':z=z[active]
                        if key!='substitute':np.save(D/(key+'_z.npy'),z,allow_pickle=False)
            dump(l+1)
            if l%2==1:log('blocks',l+1,40)
        np.savez(D/'dose.npz',**diff)
        original=[np.load(r.D/(tag+'_logits.npy'),mmap_mode='r') for tag in ('pilot','main')]
        eq={}
        for code,(hs,meta,count) in arms.items():
            ends=t.cat([x[:,-1] for x in hs])[:count]
            raw=[];scores=[]
            match=0
            for b,block in enumerate(ends.split(64)):
                size=len(block)
                if size<64:block=t.cat((block,ends[:64-size]))
                z=net.logits(block)
                if code in ['plus','substitute']:
                    keep=np.arange(b*64,b*64+size)
                    if code=='plus':keep=keep[np.isin(keep,off)]
                    if len(keep):
                        src_ix=keep if code=='plus' else swap[keep,1]
                        expected=np.stack([original[0][j] if j<256 else original[1][j-256] for j in src_ix])
                        same(z[(keep-b*64).tolist()],expected,code+' full logits')
                        match+=len(keep)
                y=z.float()
                top,index=y.topk(2,1)
                cls=t.stack([t.logsumexp(y[:,v],1) for v in choices],1)
                scores.append(t.cat([cls,index,top,t.logsumexp(y,1,keepdim=True)],1)[:size].cpu().numpy())
                raw.append(y[:size,ids].cpu().numpy())
            if code in ['plus','substitute']:
                need(match==(len(off) if code=='plus' else len(swap)),'expected')
                eq[code]=match
            if code!='substitute':
                take=active if code=='plus' else slice(None)
                np.savez(D/(code+'.npz'),raw=np.concatenate(raw)[take],scores=np.concatenate(scores)[take])
        save(D/'identity.json',dict(non_users=eq['plus'],equal_names=eq['substitute'],restored=True,full_vocab=int(U.shape[0])))
        log('outputs',40,40)
