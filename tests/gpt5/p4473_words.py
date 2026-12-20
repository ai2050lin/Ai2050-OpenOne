"""Complete greedy words for the all-position column ablations, same mask at every generation step."""
from tokenizers import Tokenizer
from contextlib import ExitStack
from p4464_score import word
from p4464_cuda import finish
import p4473_knock as g
from p4473_knock import (ky,BASE,read,save,need,src,execute,make,validate_plan,b,parent,file_sha,LS,np,
      ARMS,n as native,check_write,groups,interval,lines,threadpool_limits)
ROOT=BASE/'words';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='a07b3c973c2f3bec4ae1689d818310e9f702dc349cdc648a7de2df358a21cce3'
NAMES=['S64','neighbor','A64','Apeer','S512','peer512','reset']
RULE=('After first-step screening. Fixed S64, A64 and S512 and their same-color matched peers plus S64 U9998 '
 'restoration on original final query. All 876 strict natural rows. Replay up to 5 greedy tokens, fixed '
 'positions of original transcript, causal mask and RoPE, mask selected down columns on generated positions '
 'as well. Require every original prompt hs40 exact on every step. Natural strict word from source; original '
 'word retained iff unique first color correct plus exact closed color. Ties after first distinguishable. '
 'Score pairwise excess loss in anchor and order, and separately alias without shared tokens, frame, fruit. '
 'Threshold 10 pp above same-color peer with lower>0 in each of anchor/order/clean alias; collateral '
 'at most 5% on anchor. Secondary no-tie and dyad screens, 4000 paired bootstrap. No new blind test. '
 'CUDA 13GiB RAM 9GiB disk 2GiB, 3000s.')
def design():
    q=ky.data();s=dict(arms=NAMES,source=REF,seed=4440)
    p,_,_=make(__file__,'words','P4473 固定单题列消融的完整词、改问法和同色干扰核验',
      '首选受损和同色保护的差异在生成完整词后仍可观察。','在全部词元相同位置屏蔽相同单元并严格闭合。',RULE,q,s,
      ['p4473_material.py','p4473_keys.py','p4473_knock.py','p4464_score.py','p4464_cuda.py'],True,list(range(41)),
      'All positions including generated. Reset only original prompt final B34 U9998.')
    p['acquisition'].update(generation=dict(new_tokens=5,sampling=False,script_args=['--stop=quote,eos,newline']))
    validate_plan(p)
    return p,q,s
def prior():
    need(file_sha(g.D/'index.json')==REF,'source')
    b.prior(g);g.prior()
def run(q,s):
    t,old,log=native.runner(D,3000,13)
    rows=q['cases'];n=len(rows)
    baseline=t.from_numpy(np.load(g.D/'units.npy')[:,0].copy()).view(t.bfloat16).cuda()
    orig=[ARMS.index(k) for k in NAMES]
    first=np.load(g.D/'scores.npy')[:,orig]
    before=np.load(g.D/'last40.npy',mmap_mode='r')[:n,orig]
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seq=[[[int(v)] for v in u] for u in first[:,:,11]]
    slots=t.arange(64,device='cuda')
    def forward(step,ids):
        size=len(ids);ids=ids+[ids[0]]*((-size)%8)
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
        def early(_,args):
            v=args[0]
            v.scatter_(2,sel[orig[k]][cut,None,:].expand(-1,v.shape[1],-1),0)
            return (v,)
        def restore(_,args):
            if NAMES[k]=='reset':
                x=args[0];x[:,-1,9998]=base[cut]
                return (x,)
        base=baseline[ids]
        for l in range(40):
            if l%6==0:check_write(D,2**29)
            with net.block(l) as layer,ExitStack() as hooks:
                if l in LS:
                    sel={ix:t.from_numpy(v[ids].astype(np.int64)).cuda() for ix,v in g.ids(rows,l).items() if ix in orig}
                    hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(early))
                if l==34:hooks.enter_context(layer.mlp.down_proj.register_forward_pre_hook(restore))
                for j,(mask,rot) in enumerate(meta):
                    X=batch[j];cut=slice(8*j,8*j+8)
                    for k,x in enumerate(X):X[k]=old.apply(layer,x,mask,rot)
                if l in LS:del sel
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
            active=[i for i in range(n) if any(not finish(x,tok) for x in seq[i])]
            if not active:break
            forward(l,active)
        save(D/'words.json',seq);log('done',n*len(NAMES),n*len(NAMES))
def score(q,s,first):
    rows=q['cases'];n=len(rows)
    seq=read(D/'words.json')
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    raw=np.load(g.D/'scores.npy')[:,[ARMS.index(k) for k in NAMES]]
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
    y=np.array([x['gold'] for x in rows])
    for i,x in enumerate(rows):
        text=[];actual=[]
        for k,tokens in enumerate(seq[i]):
            need(tokens[0]==raw[i,k,11],'step one')
            out,closed,w=word(tokens,tok)
            text.append(out)
            actual.append(w if closed and w==pred[i,k] else -1)
        tab.append(dict(case_id=x['case_id'],refid=x['refid'],duo=x['duo'],role=x['role'],subset=x['subset'],
            gold=x['gold'],first=pred[i].tolist(),actual=actual,text=text,tied=tied[i].tolist()))
    a=np.array([x['actual'] for x in tab])
    loss=a!=y[:,None]
    health=groups(rows);duo=np.array([x['duo'] for x in rows])
    stats=[];report={}
    comp={'S64':'neighbor','A64':'Apeer','S512':'peer512','reset':'S64'}
    for name,mask in health.items():
        g0=report[name]={}
        for i,arm in enumerate(NAMES):
            v=g0[arm]=dict(group=name,arm=arm,n=int(mask.sum()),dyads=len(set(duo[mask])),
                first_loss=int(sum(pred[mask,i]!=y[mask])),damage=int(loss[mask,i].sum()),
                invalid=int((a[mask,i]<0).sum()),ties=int(tied[mask,i].sum()),
                stable_no_tie=int(sum(~loss[mask,i]&~tied[mask,i])),
                excess=None,lo=None,hi=None,pass_loss=None)
            if arm in comp:
                j=NAMES.index(comp[arm])
                v['excess'],v['lo'],v['hi']=interval(loss[mask,i].astype(float)-loss[mask,j],duo[mask])
                v['pass_loss']=bool(v['dyads']>=20 and v['excess']>=.10 and v['lo']>0)
            stats.append(v)
    report['transfer']=all(report[name]['S64']['pass_loss'] for name in ['anchor','order','clean'])
    report['protect']=bool(report['anchor']['neighbor']['damage']<=.05*report['anchor']['neighbor']['n'])
    anchors=np.flatnonzero(health['anchor'])
    need(np.array_equal(duo[anchors][::2],duo[anchors][1::2]),'dyads')
    for label in ['S64','A64','S512']:
        i=NAMES.index(label);j=NAMES.index(comp[label])
        ok=loss[anchors,i]&~loss[ky.identities(rows)[2][anchors],j]
        report['both_'+label]=int(sum(ok[::2]&ok[1::2]))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,2)
