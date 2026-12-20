"""Independent replay at fixed prompt positions for greedy word completion of early-branch interventions."""
from contextlib import ExitStack
from tokenizers import Tokenizer
from p4464_score import word
from p4464_cuda import finish
import p4471_audit as a
from p4471_early import (np,BASE,need,read,save,file_sha,src,execute,b,h,g,parent,validate_plan,HUES,json,csv,check_write,make,spanmap,ARMS)
ROOT=BASE/'words';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='87fbfb043e4bf60bafbe765b419984f5df8a68ae3665cd4a08cea084fd2b6615'
NAMES=['base','A','M','AM','state5','roll','M_H','M_U']
RULE=('After first-token screen. All 730 eligibility-matched directions. Reuse actual first step and repeat interventions '
 'on fixed 64-wide recipient sequence with generated tokens in free left slots. Causal mask and logical RoPE as in '
 'P4469 fixed. Verify exact prompt-final states vs saved for every arm on every step. No changes on generated queries. '
 'Up to five greedy tokens; full success requires actual unique first color and closed exact same target. '
 'Report ties and invalid word separately. Check 730 original full words. Require M more successful than A on '
 'both orders and flower panels, no pure editing claim, report two-way counts and same color damage by direction. '
 'GPU 13GiB RAM 9GiB 3000s disk 3GiB.')
def design():
    q=read(a.RAW/'questions.json');s=dict(arms=NAMES,seed=4440,index=REF,raw=a.INDEX)
    p,_,_=make(__file__,'words','P4471 早层分支整段干预的完整生成与同色误伤复核',
        '早层效应能否形成完整颜色词。','两个物名面板两语序 M 的完整转向均多于 A。',
        '冻结原模型首步和逻辑位置，真实重算后续词元。',RULE,q,s,['p4471_paths.py','p4471_audit.py','p4464_cuda.py'])
    p['acquisition'].update(generation=dict(new_tokens=5,sampling=False,script_args=['--stop=quote,eos,newline']))
    p['acquisition']['capture']['boundary']='Real early role, final-only restoration at original prompt end, unedited new query.'
    validate_plan(p)
    return p,q,s
def prior():
    need(file_sha(a.D/'index.json')==REF and file_sha(a.RAW/'index.json')==a.INDEX,'source')
    b.prior(a)
    need(src.inventory(a.RAW)==read(a.RAW/'index.json')['files'],'raw')
def run(q,s):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    from p4469_cuda import memory
    old.shared=memory;log=loggers(D,3000);old.log=log;t.manual_seed(4440)
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=13*2**30,'quota')
    rt=read(D/'runtime.json');rt.update(seed=4440,shared='IDXGIAdapter3 non-local');save(D/'runtime.json',rt)
    rows=q['cases'];n=len(rows)
    orig=[ARMS.index(k) for k in NAMES]
    first=np.load(a.RAW/'scores.npy')[:,orig]
    before=np.load(a.RAW/'last40.npy',mmap_mode='r')[:n,orig]
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seq=[[[int(v)] for v in u] for u in first[:,:,11]]
    flip=t.arange(8,device='cuda')^1
    slots=t.arange(64,device='cuda')
    def forward(step,ids):
        size=len(ids);ids+=ids[:2]*(((-size)%8)//2)
        z=t.from_numpy(spanmap([rows[i] for i in ids])).cuda()
        batch=[];meta=[];check=[]
        for j in range(0,len(ids),8):
            ii=ids[j:j+8]
            H,mask,rot,_=old.inputs(net,[rows[i] for i in ii])
            length=t.tensor([len(rows[i]['ids']) for i in ii],device='cuda')
            visible=slots[None,:]>=(64-length)[:,None]
            pos=(visible.long().cumsum(1)-1).clamp(min=0)
            pos[:,:step]=length[:,None]+slots[:step]
            for r in range(step):mask[:,0,r]=visible|(slots[None,:]<=r)
            ang=net.rope(H,pos)
            check.append(~mask[:,0,step:,:step].any())
            for u,v in zip(rot,ang):check.append((u[:,step:]==v[:,step:]).all())
            X=[]
            for k in range(len(NAMES)):
                Y=H.clone()
                added=t.tensor([(seq[i][k]+[0]*step)[:step] for i in ii],device='cuda')
                Y[:,:step]=net.net.model.embed_tokens(added)
                X.append(Y)
            batch.append(X);meta.append((mask,ang))
        need(t.stack(check).all().item(),'causal mask')
        def make_patch(side):
            def patch(_,args,y):
                if k==0:nat[side]=y
                if (side=='A' and k in (1,3,5)) or (side=='M' and k in (2,3,5,6,7)):
                    base=nat[side];donor=base[flip]
                    if k==5:donor=(base.float()+(donor.float()-base.float()).roll(1,-1)).to(base.dtype)
                    return t.where(scope[:,:,None],donor,y)
            return patch
        def head(_,args):
            x=args[0]
            if k==0:nat['H']=x[:,-1,768:896].clone()
            if k==6:
                x=x.clone();x[:,-1,768:896]=nat['H'];return (x,)
        def unit(_,args):
            x=args[0]
            if k==0:nat['U']=x[:,-1,9998].clone()
            if k==7:
                x=x.clone();x[:,-1,9998]=nat['U'];return (x,)
        for l in range(40):
            if l%8==0:check_write(D,2**30)
            with net.block(l) as layer,ExitStack() as hooks:
                if 5<=l<=12:
                    hooks.enter_context(layer.self_attn.o_proj.register_forward_hook(make_patch('A')))
                    hooks.enter_context(layer.mlp.down_proj.register_forward_hook(make_patch('M')))
                if l==28:hooks.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(head))
                if l==34:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(unit))
                for j,(mask,rot) in enumerate(meta):
                    X=batch[j];nat={};scope=z[j*8:j*8+8]
                    if l==5:X[4]=t.where(scope[:,:,None],X[0][flip],X[4])
                    for k,x in enumerate(X):X[k]=old.apply(layer,x,mask,rot)
            if l%3==2 or l==39:log(f'word{step+1}_n{size}',l+1,40)
        prompt=t.cat([t.stack([v[:,-1] for v in xx],1) for xx in batch])
        need(np.array_equal(old.bits(prompt),before[ids]),'original hs40')
        end=t.cat([t.stack([v[:,step-1] for v in xx],1) for xx in batch])[:size].contiguous()
        del batch,prompt
        ans=[]
        for v in end.reshape(-1,5120).split(64):
            m,ix=net.logits(t.nn.functional.pad(v,(0,0,0,64-len(v))))[:len(v)].float().topk(2,1)
            ans.append(t.cat([ix,m],1))
        raw=t.cat(ans).cpu().numpy().reshape(size,len(NAMES),4)
        np.savez(D/f'step{step}.npz',indices=np.array(ids[:size]),scores=raw,hs=old.bits(end))
        for u,i in enumerate(ids[:size]):
            for k,x in enumerate(seq[i]):
                if not finish(x,tok):x.append(int(raw[u,k,0]))
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        for l in range(1,5):
            active=[i for i in range(0,n,2) if any(not finish(x,tok) for j in (i,i+1) for x in seq[j])]
            if not active:break
            forward(l,[j for i in active for j in [i,i+1]])
        save(D/'words.json',seq);log('done',n*len(NAMES),n*len(NAMES))
def score(q,s,first):
    rows=q['cases'];n=len(rows)
    seq=read(D/'words.json')
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    raw=np.load(a.RAW/'scores.npy')[:,[ARMS.index(k) for k in NAMES]]
    pred=b.color(raw.reshape(-1,16),q).reshape(n,-1)
    tied=raw[:,:,13]==raw[:,:,14]
    for l in range(1,5):
        if not (D/f'step{l}.npz').exists():break
        rec=np.load(D/f'step{l}.npz');ids=rec['indices'];vals=rec['scores']
        for i,r in zip(ids,vals,strict=True):
            for k in range(len(NAMES)):
                if len(seq[i][k])<=l:continue
                need(int(r[k,0])==seq[i][k][l],'next')
                tied[i,k]|=r[k,2]==r[k,3]
    tab=[]
    gold=np.array([v['gold'] for v in rows]);target=gold[np.arange(n)^1]
    for i,r in enumerate(rows):
        text=[];actual=[]
        for k,tokens in enumerate(seq[i]):
            need(tokens[0]==raw[i,k,11],'step1')
            out,closed,w=word(tokens,tok)
            actual.append(w if closed and w==pred[i,k] else -1)
            text.append(out)
        need(actual[0]==gold[i],'original word')
        tab.append(dict(case_id=r['case_id'],panel=r['panel'],order=r['order'],pair=r['pair'],original=r['gold'],target=int(target[i]),
            first=pred[i].tolist(),actual=actual,text=text,any_tie=tied[i].tolist()))
    x=np.array([v['actual'] for v in tab])
    stats=[];result=dict(n=n,base=n)
    for p in ['new','known','organ','same']:
        count=[]
        for order in ['all','NP','PN']:
            mask=np.array([r['panel']==p and order in (r['order'],'all') for r in rows])
            for k,label in enumerate(NAMES):
                yes=x[:,k]==target;f=pred[:,k]==target
                stats.append(dict(panel=p,group=order,arm=label,n=int(mask.sum()),first=int(f[mask].sum()),hit=int(yes[mask].sum()),
                  bilateral=int((mask[::2]&yes[::2]&yes[1::2]).sum()),wrong=int((x[mask,k]!=gold[mask]).sum()),
                  invalid=int((x[mask,k]<0).sum()),any_tie=int(tied[mask,k].sum()),no_tie_hit=int((yes&mask&~tied[:,k]).sum())))
            if order!='all':count.append(int((x[mask,2]==target[mask]).sum()-(x[mask,1]==target[mask]).sum()))
        result[p]=count
    result['M_more']=min(result['new']+result['known'])>0
    return result,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,3)
