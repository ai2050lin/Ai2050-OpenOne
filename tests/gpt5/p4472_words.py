"""P4472 replay only for generated continuations. Prompt unchanged including native unit interventions."""
from contextlib import ExitStack
from tokenizers import Tokenizer
from p4464_score import word
from p4464_cuda import finish
import p4472_causal as c
from p4472_causal import (np,BASE,need,read,save,file_sha,src,execute,b,parent,validate_plan,json,check_write,
    make,e,ARMS,LS,n as native,r,layout,bf)
ROOT=BASE/'words';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='49a13dc08d03cb1e58769deba363f82250ce5c003f39dfcf8312e152d604205e'
NAMES=['base','all','V512','reset','N512','P64','V64','B5U3274']
RULE=('After P4472 causal. Replay complete words, old 730 directions with all three blocks, V512, its U9998 reset, '
 'N512 and P64, V64, B5 U3274. Validate exact saved prompt-final states each time. Free left slots with '
 'RoPE at logical new positions, no intervention at generated slots, five greedy tokens max. Must win first '
 'and close as exact color. Ties separate. Report bilateral transfer, panel, order, alias, collateral. '
 'V512 functional if both new orders see >=.5 times all hits (all rate >=.20 both), larger than N512, '
 'and more than 5pp gain vs N512. U9998 supportive if both orders lose >=.05 absolute upon restoration. '
 'Check against full word same-color cost. No proof of generalization or factual edit. CUDA 13GiB RAM 9GiB '
 '3000s disk 3GiB.')
def design():
    q=native.data()
    s=dict(arms=NAMES,seed=4440,index=REF,**r.subsets(q['cases']))
    p,_,_=make(__file__,'words','P4472 三层单元干预后的完整颜色词及同色误伤',
        '恢复 B34 末位 9998 会使动态单元在两语序的完整转向减少。',
        '固定原始问题的干预，真实生成并核对每一步的原末位。',RULE,q,s,
        ['p4472_causal.py','p4472_rank.py','p4464_cuda.py','p4464_score.py'],layers=list(range(41)),
        boundary='Real B5/9/11 MLP role, original final query U9998 only. No edits to generated slots.')
    p['acquisition'].update(generation=dict(new_tokens=5,sampling=False,script_args=['--stop=quote,eos,newline']))
    validate_plan(p)
    return p,q,s
def prior():
    need(file_sha(c.D/'index.json')==REF,'source')
    b.prior(c);c.prior()
def run(q,s):
    t,old,log=native.runner(D,3000,13)
    rows=q['cases'];n=len(rows)
    token,slot,mate,start,counts=layout(rows)
    orig=[ARMS.index(k) for k in NAMES]
    first=np.load(c.D/'scores.npy')[:,orig]
    before=np.load(c.D/'last40.npy',mmap_mode='r')[:n,orig]
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seq=[[[int(v)] for v in u] for u in first[:,:,11]]
    slots=t.arange(64,device='cuda')
    def forward(step,ids):
        size=len(ids);ids+=ids[:2]*(((-size)%8)//2)
        z=t.from_numpy(e.spanmap([rows[i] for i in ids])).cuda()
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
        flat=np.concatenate([np.arange(start[i],start[i]+counts[i]) for i in ids])
        def products(_,args):
            key=NAMES[k];v=args[0]
            if key=='all':v[scope]=zdonor[cut]
            elif key=='B5U3274' and l==5:
                vals=v[scope];vals[:,3274]=zdonor[cut,3274];v[scope]=vals
            elif key in ids_select:
                vals=v[scope];index=ids_select[key][cut]
                vals.scatter_(1,index,zdonor[cut].gather(1,index));v[scope]=vals
            return (v,)
        def unit(_,args):
            x=args[0]
            if k==0:nat['U']=x[:,-1,9998].clone()
            if NAMES[k]=='reset':x[:,-1,9998]=nat['U']
            return (x,)
        for l in range(40):
            if l%8==0:check_write(D,2**30)
            with net.block(l) as layer,ExitStack() as hooks:
                if l in LS:
                    lookup=c.masks(l,mate)
                    ids_select={key:t.from_numpy(np.asarray(lookup[key][flat],dtype=np.int64)).cuda()
                                for key in NAMES if key in lookup}
                    ids_select['reset']=ids_select['V512']
                    def get(key):
                        return t.from_numpy(np.array(bf(native.D,f'{l}_'+key)[mate[flat]])).view(t.bfloat16).cuda()
                    zdonor=get('z')
                    hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(products))
                    offset=0
                if l==34:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(unit))
                for j,(mask,rot) in enumerate(meta):
                    X=batch[j];nat={};scope=z[j*8:j*8+8]
                    if l in LS:
                        stop=offset+int(scope.sum());cut=slice(offset,stop);offset=stop
                    for k,x in enumerate(X):X[k]=old.apply(layer,x,mask,rot)
                if l in LS:
                    need(offset==len(flat),'active tokens')
                    del zdonor,ids_select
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
    raw=np.load(c.D/'scores.npy')[:,[ARMS.index(k) for k in NAMES]]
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
    groups=c.r.groups(q,s)
    for name in ['known','organ','guard']:
        for order in ['NP','PN']:groups[name+order]=groups[name]&np.array([v['order']==order for v in rows])
    for name,mask in groups.items():
        result[name]={}
        for k,label in enumerate(NAMES):
            yes=x[:,k]==target;f=pred[:,k]==target
            a=dict(group=name,arm=label,n=int(mask.sum()),first=int(f[mask].sum()),hit=int(yes[mask].sum()),
              bilateral=int((mask[::2]&yes[::2]&yes[1::2]).sum()),wrong=int((x[mask,k]!=gold[mask]).sum()),
              invalid=int((x[mask,k]<0).sum()),any_tie=int(tied[mask,k].sum()),no_tie_hit=int((yes&mask&~tied[:,k]).sum()))
            stats.append(a);result[name][label]=a
        v=result[name]
        v['transfer_pass']=5*v['all']['hit']>=int(mask.sum()) and 2*v['V512']['hit']>=v['all']['hit'] and (
            20*(v['V512']['hit']-v['N512']['hit'])>int(mask.sum()))
        v['loss_pass']=20*(v['V512']['hit']-v['reset']['hit'])>=int(mask.sum())
    for k in ['transfer_pass','loss_pass']:result[k]=all(result['new'+o][k] for o in ['NP','PN'])
    return result,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,3)
