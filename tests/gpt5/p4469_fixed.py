"""P4469. Continue from saved counterfactual first steps. Only prompt-final edges were patched.
On each greedy step force the *saved residual of the prompt endpoint* at B26..39, so its K/V
carry the original intervention. The generated token accesses the recipient prefix normally.
"""
from collections import Counter
import p4469_path as g,p4469_audit as a
from p4469_path import BASE,NAMES,np,m,need,parent,Path,HERE,src,read,save,digest,file_sha,validate_plan,b,execute,f64,HUES
from p4464_cuda import finish
from p4464_score import word
from tokenizers import Tokenizer
ROOT=BASE/'fixed';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='6de66dd7018cf641de036e60b09f9b6542eab1289aceecad2aadf6adbe7ffdcf'
ARMS=['base','all','full_noun','full_other','full_k','full_v','early_kv','full_g1','clamp','inject']
RULE=('Post-first-token audit, not blind. All 842 directions both originally unique and closed correct in '
 'P4469 (all panels). For frozen ten arms keep actual greedy first token even on tie. Decode unforced '
 'in recipient context up to five tokens total, stop on existing quote/EOS/newline condition. Patch '
 'only prompt final position on original prediction as in path; reproduce its saved input for layers '
 '26-39, no changes to edges from generated positions. Full native prompt end base matches and unforced '
 'base prompt must be bit exact throughout. Prior shifted 64-slot replay failed hs26. Keep original '
 'prompt in same slots. Generated positions use unoccupied left slots, identical logical RoPE '
 'indices and explicit causal mask. Compare original vs fixed token sequences and words, report '
 'all discrepancies. Require same strict complete reference on every base case before scoring. Report first AND closed exact target '
 'word, bidirectional cells, same-color damage, adjacent-arm transitions. Multi-color, incomplete, '
 'tie and non-color count as failure. No new target selection. This is not permanent editing. '
 'CUDA BF16 native 8x64, logits 64. GPU>=12 GiB host>=9 GiB, disk 3 GiB 2400s.')
def design():
    _,q,_=g.design()
    old=q['cases'];ids=[i for i,z in enumerate(old) if z['strict'] and old[i^1]['strict']]
    need(len(ids)==842,'coverage')
    q['cases']=[old[i] for i in ids]
    s=dict(arms=ARMS,indices=ids,audit=REF,failed='e19d1ae9c139d8ae220d5802c5d3bdd3a2f327c2c11cd894840d70ae5ef70d65')
    plan=m.base_plan(__file__,[HERE/x for x in ['p4469_path.py','p4469_cuda.py','p4469_audit.py','p4464_cuda.py','p4464_score.py','p4466_run.py','p4466_address.py']],
        'P4469 固定提示位置复核生成与十种前文干预的完整花色词',
        '首词转向后能否在原问题前文下生成完整颜色。','物名全程读取在完整词上仍高于非物名区。',
        '冻结原首步及历史 KV，之后不修改新词元的注意力。','闭合失败、并列、历史选择与混合状态。',RULE,
        'p4469-fixed',len(ids),q,s,dict(layers=list(range(41)),readouts=['answer'],batch=8,pad=64,
        targets=['B34/U9998'],boundary='Recipient prefix plus stored intervention at original final token; normal greedy continuation'),s)
    plan['acquisition'].update(inputs_sha256=digest([v['ids'] for v in q['cases']]),precision='CUDA BF16 native SDPA',
        generation=dict(new_tokens=5,sampling=False,script_args=['--stop=quote,eos,newline']))
    plan['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(plan)
    return plan,q,s
def prior():
    b.prior(a);b.prior(g)
    need(file_sha(BASE/'continuation/local/index.json')=='e19d1ae9c139d8ae220d5802c5d3bdd3a2f327c2c11cd894840d70ae5ef70d65','earlier failure')
    need(file_sha(a.D/'index.json')==REF and read(a.D/'receipt.json')['source']==file_sha(g.D/'index.json'),'source')
def get(q,s):
    rows=q['cases']
    which=np.array(s['indices']);arms=np.array([NAMES.index(a) for a in ARMS])
    first=a.load('scores')[which[:,None],arms[None,:]]
    return rows,which,arms,first
def run(q,s):
    import torch as t
    import p4440_order as old
    from p4466_address import loggers
    from p4469_cuda import memory
    old.shared=memory;log=loggers(D,2400);old.log=log;t.manual_seed(4440)
    need(min(parent.ram())>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    rt=read(D/'runtime.json');rt.update(seed=4440,shared='IDXGIAdapter3 non-local');save(D/'runtime.json',rt)
    rows,which,arms,first=get(q,s)
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seq=[[int(x)] for x in first[:,:,11].ravel()]
    count=len(arms)
    def forward(j,pending):
        # Until B25 inclusive, histories with identical text give identical states.
        paths=[(i//count,i%count) for i in pending]
        need(len(paths)>0,'paths')
        pad=(-len(paths))%64
        paths+=paths[:1]*pad
        orig=np.array([which[i] for i,_ in paths])
        action=np.array([arms[k] for _,k in paths])
        lookup={};unique=[];back=[]
        for i,k in paths:
            ids=rows[i]['ids']+seq[i*count+k]
            need(len(ids)<=64,'length')
            key=tuple(ids)
            if key not in lookup:lookup[key]=len(unique);unique.append(dict(ids=rows[i]['ids'],pos=rows[i]['pos'],generated=seq[i*count+k]))
            back.append(lookup[key])
        unique+=unique[:1]*((-len(unique))%8)
        def fixed(batch):
            h,mask,rot,_=old.inputs(net,batch)
            length=t.tensor([len(z['ids']) for z in batch],device='cuda')
            added=t.tensor([z['generated'] for z in batch],device='cuda')
            slots=t.arange(64,device='cuda')
            visible=slots[None,:]>=(64-length)[:,None]
            pos=(visible.long().cumsum(1)-1).clamp(min=0)
            h[:,:j]=net.net.model.embed_tokens(added)
            pos[:,:j]=length[:,None]+slots[:j]
            for r in range(j):mask[:,0,r]=visible|(slots[None,:]<=r)
            need(not mask[:,0,j:,:j].any().item(),'no future leakage')
            rot_new=net.rope(h,pos)
            need(all(t.equal(u[:,j:],v[:,j:]) for u,v in zip(rot,rot_new)),'RoPE')
            return h,mask,rot_new,None
        x=[fixed(unique[i:i+8]) for i in range(0,len(unique),8)]
        H=[v[0] for v in x];meta=[v[1:] for v in x];del x
        name='step'+str(j)
        log(name+'_unique'+str(len(lookup)),0,40)
        good=[]
        for l in range(40):
            if l==26:
                indices=t.tensor(back,device='cuda')
                def expand(y):
                    temp=t.cat(y)
                    return [temp.index_select(0,s) for s in indices.split(8)]
                H=expand(H)
                masks=expand([v[0] for v in meta])
                co=expand([v[1][0] for v in meta]);si=expand([v[1][1] for v in meta])
                meta=[(a,(c,d),None) for a,c,d in zip(masks,co,si)]
                del masks,co,si
            if l>=26:
                src=a.load('last'+str(l))
                patch=t.from_numpy(src[orig,action]).view(t.bfloat16).cuda()
                base=t.tensor(action==0,device='cuda')
                # Never force the base arm. Verify the untouched endpoint against the original.
                before=t.cat([v[:,-1] for v in H])
                good.append((before[base]==patch[base]).all())
                patch[base]=before[base]
            with net.block(l) as layer:
                for i,(mask,rot,_) in enumerate(meta):
                    if l>=26:H[i][:,-1]=patch[i*8:i*8+8]
                    H[i]=old.apply(layer,H[i],mask,rot)
            if l%5==4 or l==25:log(name+'_n'+str(len(pending)),l+1,40)
        final=t.from_numpy(a.load('last40')[orig,0]).view(t.bfloat16).cuda()
        good.append((t.cat([v[:,-1] for v in H])[base]==final[base]).all())
        need(t.stack(good).all().item(),'fixed natural endpoints')
        X=t.cat([v[:,j-1] for v in H]);del H
        ids=[];values=[]
        for v in X.split(64):
            top,ind=net.logits(v).float().topk(2,1)
            ids.append(ind.cpu().numpy());values.append(top.cpu().numpy())
        np.savez(D/(name+'.npz'),pending=np.array(pending),ids=np.concatenate(ids)[:len(pending)],
                 scores=np.concatenate(values)[:len(pending)],end=old.bits(X[:len(pending)]))
        for i,y in zip(pending,np.concatenate(ids)[:,0]):seq[i].append(int(y))
    with t.inference_mode():
        net=old.Stream(q['snapshot'])
        for j in range(1,5):
            pending=[i for i,x in enumerate(seq) if not finish(x,tok)]
            if not pending:break
            forward(j,pending)
        save(D/'words.json',seq)
        log('done',len(seq),len(seq))
def score(q,s,fst):
    rows,which,arms,first=get(q,s)
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    seq=[[int(x)] for x in first[:,:,11].ravel()]
    n=len(rows);c=len(arms)
    tie=np.zeros((n*c,),bool)
    for j in range(1,5):
        pending=[i for i,x in enumerate(seq) if not finish(x,tok)]
        if not pending:break
        with np.load(D/f'step{j}.npz') as z:
            need(pending==z['pending'].tolist(),'pending')
            tie[pending]|=z['scores'][:,0]==z['scores'][:,1]
            for i,v in zip(pending,z['ids'][:,0]):seq[i].append(int(v))
    need(read(D/'words.json')==seq,'continuation check')
    orig={(i,tag):read(d/(tag+'_words.json'))['tokens'] for i,d in enumerate(g.INPUTS) for tag in ['main','pilot']}
    F=b.color(first.reshape(-1,16),q).reshape(n,c)
    discrepancies=[]
    items=[];words=np.zeros((n,c),int)
    for i,x in enumerate(rows):
        baseline=orig[x['srcid'],x['stage']][x['rawindex']]
        if seq[i*c]!=baseline:discrepancies.append(dict(case_id=x['case_id'],old=baseline,fixed=seq[i*c]))
        for j,name in enumerate(ARMS):
            out=seq[i*c+j]
            text,closed,y=word(out,tok);words[i,j]=y
            items.append(dict(case_id=x['case_id'],pair=x['pair'],panel=x['panel'],other=rows[i^1]['case_id'],
                arm=name,ids=out,generated=text,closed=closed,first=int(F[i,j]),word=y,late_tie=bool(tie[i*c+j]),
                own=x['gold'],target=rows[i^1]['gold']))
    goal=np.array([x['gold'] for x in rows])[np.arange(n)^1,None]
    panel=np.array([x['panel'] for x in rows])
    first_ok=F==goal
    both=first_ok&(words==goal)
    no_tie=both&~tie.reshape(n,c)
    stats=[]
    for name in ['different','same','genus']:
        mask=panel==name
        for j,arm in enumerate(ARMS):
            hit=both[:,j]
            base=1 if arm=='clamp' else 0
            stats.append(dict(panel=name,arm=arm,n=int(mask.sum()),first=int(first_ok[mask,j].sum()),
                joint=int(hit[mask].sum()),unique_all=int(no_tie[mask,j].sum()),
                bilateral=int((mask[::2]&hit[::2]&hit[1::2]).sum()),loss=int((mask&~hit&both[:,base]).sum()),
                gain=int((mask&hit&~both[:,base]).sum()),late_ties=int(tie.reshape(n,c)[mask,j].sum())))
    return dict(changed_tokens=discrepancies,source=file_sha(g.D/'index.json'),natural=bool(np.all(words[:,0]==[x['gold'] for x in rows])),
                arms=ARMS,n=n,word_ids=HUES,strict='unique first plus exact closed word, see unique_all for no ties at any step'),items,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,3)
