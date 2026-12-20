"""Qwen layer streaming with explicit natural stops. Never append a forced answer."""
from p4464_run import (D,PLAN,PF,need,read,save,file_sha,runtime_identity,check_write,np,parent,HUES,ok)
from tokenizers import Tokenizer
import time,re
def finish(tokens,tok):
    text=tok.decode(tokens,skip_special_tokens=False)
    return any(x in text for x in ['"', '\n', '\r','”']) or tokens[-1] in (151645,151643)

def run(q):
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
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    def forward(rows,tag,first):
        n=len(rows)
        pad=(-n)%64
        rows=rows+[rows[0]]*pad
        if first:rows=rows+rows[:64]
        inputs=[old.inputs(net,rows[i:i+8]) for i in range(0,len(rows),8)]
        groups=[v[1:] for v in inputs]
        hs=[v[0] for v in inputs]
        del inputs
        ar=t.arange(8,device='cuda')[:,None]
        def field(l):
            if first:
                v=old.bits(t.cat([x[ar,group[2]] for x,group in zip(hs,groups,strict=True)]))
                need(np.array_equal(v[:64],v[-64:]),'replay')
                np.save(D/f'{tag}_hs{l:02d}.npy',v[:n],allow_pickle=False)
        field(0)
        for l in range(40):
            with net.block(l) as layer:
                if first and l==34:
                    values={}
                    def hook(k):
                        def capture(_,args):values.setdefault(k,[]).append(args[0][:,-1].clone())
                        return capture
                    with layer.mlp.down_proj.register_forward_pre_hook(hook('product')),layer.post_attention_layernorm.register_forward_pre_hook(hook('post')):
                        hs=[old.apply(layer,x,m,rot) for x,(m,rot,_) in zip(hs,groups,strict=True)]
                    np.savez(D/(tag+'_B34.npz'),**{k:old.bits(t.cat(v)[:n]) for k,v in values.items()})
                else:
                    hs=[old.apply(layer,x,m,rot) for x,(m,rot,_) in zip(hs,groups,strict=True)]
            field(l+1)
            if l%5==4:log(tag+'_n'+str(n),l+1,40)
        scores=[];raw=[];all_logits=[]
        ends=t.cat([v[:,-1] for v in hs])
        del hs
        for x in ends.split(64):
            l=net.logits(x)
            if first:all_logits.append(old.bits(l))
            y=l.float()
            values,index=y.topk(2,1)
            cls=t.stack([t.logsumexp(y[:,z],1) for z in choices],1)
            scores.append(t.cat([cls,index,values,t.logsumexp(y,1,keepdim=True)],1).cpu().numpy())
            raw.append(y[:,ids].cpu().numpy())
        s=np.concatenate(scores)
        if first:
            need(np.array_equal(s[:64],s[-64:]),'scores replay')
            np.save(D/(tag+'_logits.npy'),np.concatenate(all_logits)[:n],allow_pickle=False)
            np.savez(D/(tag+'_base.npz'),raw=np.concatenate(raw)[:n],scores=s[:n])
        return s[:n]
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        need(not net.cfg.tie_word_embeddings and net.net.lm_head.weight.data_ptr()!=net.net.model.embed_tokens.weight.data_ptr(),'untied')
        vocab=sorted({i for r in q['cases'] for i in r['ids']}|set(ids))
        np.savez(D/'embeddings.npz',keys=np.array(vocab),vectors=old.bits(net.net.model.embed_tokens.weight[vocab]))
        for group in ['pilot','main']:
            rows=[x for x in q['cases'] if x['stage']==group]
            scores=forward(rows,group,True)
            gate=ok(scores,q)
            save(D/(group+'_gate.json'),gate)
            log(group+'_gate_'+str(gate['passed']),1,1)
            if group=='pilot':need(gate['passed'],'pilot gate')
            tokens=[[int(i)] for i in scores[:,11]]
            for j in range(1,5):
                pending=[i for i,x in enumerate(tokens) if not finish(x,tok)]
                if not pending:break
                active=[dict(rows[i],ids=rows[i]['ids']+tokens[i]) for i in pending]
                s=forward(active,group+'_generate'+str(j),False)
                np.savez(D/f'{group}_generation{j}.npz',indices=np.array(pending),scores=s)
                for i,y in zip(pending,s,strict=True):tokens[i].append(int(y[11]))
            save(D/(group+'_words.json'),dict(tokens=tokens))
            log(group+'_done',1,1)
