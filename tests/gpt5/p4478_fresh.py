"""P4478 new frame. Native CUDA captures with strict pilot and paired conditional controls."""
from contextlib import contextmanager,ExitStack
import p4478_lock as lock
from p4478_lock import (fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make,re)
ROOT=BASE/'fresh';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='128bd4cce273ca7ab801b3dfa82835a005f51d43bc351177add6cca1862b89a3'
RULE=('Freeze protocol before GPU. New English frame P4478 plus 40 earlier organ subjects in same new frame separately '
 'as controls (part classifier development, never new species). Pre-answer positions, all natural greedy max 5, '
 'closed single word and unique top exact. Pilot P4477 16 species first; format per organ and order >=.55, '
 'overall >=.65, no individual filtering. No truth on missing fruit. Main report split known vs unknown. '
 'For 340 dictionaries (all four old flower views), require minimum over 4 new flower views >=.50 and maximum '
 'over other 339 flower species <=.10. Add separately all fruit including self and 64 unseen both parts, then '
 '40 prior organ controls. Never use test label, position, index or answer in scoring direction. '
 'Primary supplied Minimax vs Matched same norm: >=.05 more species passing flower test with positive family '
 'bootstrap lower; report unrestricted Z too. Test auto scientific input with previously inferred common separately. '
 'External readouts L28,L30 exact same construction; combined L28*Z vs Z squared, L28 squared and mean; '
 'part control P=clip((hs28-fruitCentroid) dot w,0,1), calibrated on P4476 terminal old 38 organ pairs. '
 'Conditional primary P*L28*Z vs P*Z^2 and P*L28^2 >=.05 gain both lower>0, >=25% of same-color dyads jointly '
 'passing auto on all fresh controls. Also raw, and secondary subtract common pilot frame displacement (new minus '
 'old whole flower pilot means for each native branch, fixed identical correction for every query including fruit). '
 'Test prior named pressure forecast for supplied minimax, which of the 339 first crosses .10 in new frame; '
 'require >=20 events and hit rate >.10 above each prior (similarity, sibling, old order) with positive paired '
 'family lower. Same-reference subset separately. Family bootstrap 4000 seed4475 conditional on gallery. '
 'No model edits. CUDA BF16 12GiB free 9GiB host 9GiB disk 2700s.')
def data():
    q=read(lock.D/'questions.json')
    older=read(nat.D/'questions.json')['cases'];tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    names=[v for v in older if v['panel']=='organ' and v['name']=='taxon' and v['order']=='NP' and v['side']==0]
    for part in ['flower','fruit']:
        for j,x in enumerate(names):
            for u in [z for z in older if z['taxon']==x['taxon'] and z['field']==part]:
                s=lock.TEMPLATE+'\n';off={}
                for k in u['order']:
                    a,v=('Plant name',u['noun']) if k=='N' else ('Plant part',part)
                    s+=a+':\n';off[k]=(len(s),len(s)+len(v));s+=v+'\n'
                s+='The answer is "'
                en=tok.encode(s,add_special_tokens=False)
                sp={k:[i for i,(a,h) in enumerate(en.offsets) if a<y and h>z] for k,(z,y) in off.items()}
                pos=[sp['N'][-1],sp['P'][-1],max(sp['N']+sp['P'])+1,len(en.ids)-1]
                need(tok.decode(en.ids)==s and len(en.ids)<=59 and not set(re.findall('[a-z]+',s.lower()))&set(HUES),'text')
                q['cases'].append(dict(case_id='repeat.'+u['case_id'],stage='main',set='repeat',local=j,panel='organ',
                    novelfamily=False,ids=en.ids,text=s,spans=sp,pos=pos,
                    **{k:u[k] for k in ['genus','family','field','taxon','name','order','noun','sources','gold','code']}))
    need(len(q['cases'])==len({v['text'] for v in q['cases']})==3680,'size')
    return q
def design():
    return make(__file__,'fresh','P4478 预报冻结后新花果句与未入库物种原生采集',
       '缩短方向且限制最坏干扰可迁移到重写问题，并保留同物果题与额外物种。',
       '先过自然格式，再检验冻结的 340 方向及各对照。40 物种有双部位记录，另列。',RULE,
       data(),dict(ref=REF,seed=4440,words=5),['p4478_lock.py'],True,list(range(41)),
       'Native 4 readouts, all 41 states, B28/H6, B30/H5, B30/U5711 B31/U2063, B34 gate/up and products.',5)
def prior():
    need(file_sha(lock.D/'index.json')==REF,'prior')
    b.prior(lock);b.prior(fit);b.prior(nat)
    old={u['text'] for m in [n,nat] for u in read(m.D/'questions.json')['cases']}
    need(not old&{v['text'] for v in data()['cases']},'frame')
def gate(x,q):
    stage='pilot' if len(x)==128 else 'main'
    rows=[v for v in q['cases'] if v['stage']==stage]
    ok=b.color(x,q)>=0
    need(len(ok)==len(rows),'length')
    by={k+t:float(ok[[j for j,u in enumerate(rows) if u['field']==k and u['order']==t]].mean())
        for k in ['flower','fruit'] for t in ['NP','PN']}
    return dict(n=len(rows),valid=int(ok.sum()),rate=float(ok.mean()),by=by,passed=bool(min(by.values())>=.55 and ok.mean()>=.65))
def run(q,s):
    import p4440_order as old,p4464_cuda as base
    from p4469_cuda import memory
    prev=old.Stream;old.shared=memory
    save(D/'questions.json',q)
    class Capture(prev):
        @contextmanager
        def block(self,l):
            with super().block(l) as layer:
                tag='main' if (D/'main_hs00.npy').exists() else 'pilot'
                dest=D/(tag+('_address.npz' if l==34 else f'_{l}.npz'))
                if l not in (28,30,31,34) or dest.exists():
                    yield layer
                    return
                fields={};weights={};mlp=layer.mlp
                def capture(key,col,pre=False):
                    fields[key]=[]
                    def hook(_,args,out=None):
                        y=args[0] if pre else out
                        fields[key].append(old.bits(y[:,-1,col]))
                    return hook
                with ExitStack() as stack:
                    if l in [28,30]:
                        h={28:6,30:5}[l];sl=slice(128*h,128*(h+2));module=layer.self_attn.o_proj
                        weights['o']=old.bits(module.weight[:,sl])
                        stack.enter_context(module.register_forward_pre_hook(capture('head',sl,True)))
                    if l in [30,31,34]:
                        u={30:5711,31:2063,34:9998}[l]
                        for label,mod in [('gate',mlp.gate_proj),('up',mlp.up_proj)]:
                            stack.enter_context(mod.register_forward_hook(capture(label,u)))
                            weights[label+'_row']=old.bits(mod.weight[u])
                        stack.enter_context(mlp.down_proj.register_forward_pre_hook(capture('z',u,True)))
                        weights['down']=old.bits(mlp.down_proj.weight[:,u])
                        if l==34:stack.enter_context(mlp.gate_proj.register_forward_pre_hook(capture('x',slice(None),True)))
                    yield layer
                size=sum(v['stage']==tag for v in q['cases'])
                for k,v in fields.items():
                    y=np.concatenate(v);need(np.array_equal(y[:64],y[-64:]),'capture')
                    weights[k]=y[:size]
                np.savez(dest,**weights)
    base.ok=gate;base.D=D;base.PLAN=ROOT/'plan.json';base.PF=PF;old.Stream=Capture
    try:base.run(q)
    finally:old.Stream=prev
def score(q,s,first):
    need(q==read(D/'questions.json'),'questions')
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    tab=[];rep={};stats=[]
    for stage in ['pilot','main']:
        rows=[v for v in q['cases'] if v['stage']==stage];raw=np.load(D/f'{stage}_base.npz')['scores']
        pred=b.color(raw,q);rep[stage]=gate(raw,q)
        need(rep[stage]==read(D/f'{stage}_gate.json'),'format')
        seq=read(D/f'{stage}_words.json')['tokens']
        x=np.load(D/f'{stage}_address.npz')
        need(np.array_equal(x['z'],np.load(D/f'{stage}_B34.npz')['product'][:,9998]),'z')
        for k in ['gate_row','up_row','down']:
            need(np.array_equal(x[k],np.load(n.D/'main_address.npz')[k]),'weight')
        for i,(v,t,y) in enumerate(zip(rows,seq,pred,strict=True)):
            text,closed,w=nat.word(t,tok);need(t[0]==int(raw[i,11]),'first')
            tab.append(dict(id=v['case_id'],name=v['noun'],group=v['set'],field=v['field'],order=v['order'],stage=stage,
                taxon=v['taxon'],panel=v['panel'],gold=v['gold'],first=int(y),word=w,actual=text,
                strict=bool(closed and w==y==v['gold']) if v['gold'] is not None else None))
    for tag in ['pilot','main','guards','repeat']:
        subset=[v for v in tab if v['group']==tag]
        for field in ['flower','fruit']:
            selected=[v for v in subset if v['field']==field]
            known=[v for v in selected if v['strict'] is not None]
            stats.append(dict(group=tag,field=field,n=len(selected),unique=sum(v['first']>=0 for v in selected),
                known=len(known),correct=sum(v['strict'] for v in known),all4=sum(all(v['strict'] for v in known[i:i+4]) for i in range(0,len(known),4))))
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,9)
