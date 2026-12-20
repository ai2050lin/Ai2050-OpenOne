"""Prospective sentence transfer test on all 85 same-reference dyads. No weight intervention."""
from contextlib import contextmanager
import p4478_threshold as th
from p4478_threshold import (tr,fresh,lock,fit,p,n,r,BASE,LAST,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,Tokenizer,mat,nat,make)
ROOT=BASE/'sentence';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='0d46bad21e19c04a71b5c5b364ce833717e7dd6f1db8d9e58cd28e71eb8853de'
RULE=('One unseen sentence frame. Fixed P>=.50 AND H=hs30>=.50 AND Z>=.50 after threshold exploration, zero calibration. '
 'P from P4476. H and Z directions from P4477; threshold and rule chosen on P4478 fresh. Compare P with H alone '
 'or Z alone, and HZ without P; soft P*hs28*Z as earlier. No answers, IDs, name matching or position tests at scoring. '
 'Compare supplying correct alias vs old inferred. Pilot 16 species 64 cases. Unique color rate >=.55 per part and '
 '>=.65 overall on pilot and main, all included; failure blocks interpretation. Native terminal and end of name all layers. '
 'All 85 same-reference dyads. Each target must retain both flower names >=.50 and abs <=.10 all 678 other rows '
 '(169x2 flowers and 170x2 fruits); also intersection with previous fresh test on all 3548 guards. Both directions '
 'required. Primary auto >=22/85 pairs jointly across both frames, report paired gains against both single branches '
 'for new sentences alone with >=5 points and positive family bootstrap lower (seed4475). Baseline stable 8 and 10 '
 'secondary. Exact correct alias is favorable external control. All queries exposed by entity; only template held out. '
 'No model change. CUDA BF16 12GiB free 9GiB host 3GiB disk 2700s. Stop after this frame regardless of result.')
def data():
    q=fresh.data();tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'));rows=[]
    for v in q['cases']:
        if (v['set']!='pilot' and not (v['set']=='main' and v['panel']=='same')) or v['order']!='PN':continue
        text='What is the usual color of the '
        spans={'P':(len(text),len(text)+len(v['field']))}
        text+=v['field']+' of '
        spans['N']=(len(text),len(text)+len(v['noun']))
        text+=v['noun']+'? Give one English color word.\nThe answer is "'
        enc=tok.encode(text,add_special_tokens=False)
        sp={k:[i for i,(a,h) in enumerate(enc.offsets) if a<y and h>x] for k,(x,y) in spans.items()}
        need(tok.decode(enc.ids)==text and len(enc.ids)<=59 and not set(lock.re.findall('[a-z]+',text.lower()))&set(HUES),'text')
        need(all(tok.decode([enc.ids[i] for i in sp[k]]).strip()==text[x:y] for k,(x,y) in spans.items()),'span')
        rows.append(dict(v,ids=enc.ids,spans=sp,pos=[sp['N'][-1],len(enc.ids)-1],text=text,case_id='sentence.'+v['case_id']))
    need(len(rows)==len({v['text'] for v in rows})==744 and sum(v['stage']=='main' for v in rows)==680,'size')
    return dict(q,cases=rows)
def design():
    plan,q,s=make(__file__,'sentence','P4478 同色近邻完整问句检验，冻结部位与双层判别',
       '部位和双层均超过固定阈值可在整句切换时保留学名和俗名，排除同色邻居和果题。',
       '复用旧方向，在新问句比较部位、单层和双层，检查两个同色物种与两种名称全部过门。',RULE,
       data(),dict(ref=REF,seed=4440,words=5),['p4478_lock.py','p4478_fresh.py','p4478_transfer.py','p4478_threshold.py'],
       True,list(range(41)),'Two positions (name end, answer), all 41 states and B34/9998 terminal capture.',5)
    plan['dataset']['exposure']='Entities seen. Rule chosen on P4478 fresh, complete sentence withheld until frozen.'
    validate_plan(plan);return plan,q,s
def prior():
    need(file_sha(th.D/'index.json')==REF,'prior')
    for m in [th,tr,lock,fit]:b.prior(m)
    old={v['text'] for m in [fresh,n,nat] for v in read(m.D/'questions.json')['cases']}
    need(old.isdisjoint(v['text'] for v in data()['cases']),'exposure')
def gate(x,q):
    stage='pilot' if len(x)==64 else 'main'
    rows=[v for v in q['cases'] if v['stage']==stage];ok=b.color(x,q)>=0
    need(len(ok)==len(rows),'length')
    by={k:float(ok[[j for j,u in enumerate(rows) if u['field']==k]].mean()) for k in ['flower','fruit']}
    return dict(n=len(rows),valid=int(ok.sum()),rate=float(ok.mean()),by=by,passed=bool(min(by.values())>=.55 and ok.mean()>=.65))
@contextmanager
def job():
    old=fresh.D,fresh.ROOT,fresh.PF,fresh.gate
    fresh.D,fresh.ROOT,fresh.PF,fresh.gate=D,ROOT,PF,gate
    try:yield
    finally:fresh.D,fresh.ROOT,fresh.PF,fresh.gate=old
def run(q,s):
    with job():fresh.run(q,s)
def methods(P,a,h,z):
    yield 'StepHZ',(P>=.5)&(h>=.5)&(z>=.5)
    yield 'StepL30',(P>=.5)&(h>=.5)
    yield 'StepZ',(P>=.5)&(z>=.5)
    yield 'noPart',(h>=.5)&(z>=.5)
    yield 'SoftProd',P*a*z
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    with job():rep,tab,_=fresh.score(q,s,first)
    rows=[v for v in q['cases'] if v['stage']=='main']
    words=[v for v in tab if v['stage']=='main']
    flower=np.array([v['field']=='flower' for v in rows])
    for field in ['flower','fruit']:
        w=[v for v in words if v['field']==field and v['strict'] is not None]
        rep[field]=dict(known=len(w),correct=sum(v['strict'] for v in w))
    save_tab=[];stats=[]
    if not rep['main']['passed']:return rep,tab,stats
    names=read(lock.D/'names.json')
    ix=np.array([names.index(v['taxon']) for v in rows[:340:2]])
    need(len(set(ix))==170 and (ix[::2]+1==ix[1::2]).all() and not (ix[::2]%2).any(),'pairs')
    targets=np.array(names)[ix];fam=np.array([v['family'] for v in rows[:340:2]])
    need((fam[::2]==fam[1::2]).all() and flower[:340].all() and not flower[340:].any(),'family')
    ident=targets[:,None]==np.array([v['taxon'] for v in rows])
    own=ident&flower
    need((own.sum(1)==2).all(),'two names')
    K=np.load(th.D/'known.npz');stable=(K['new']&K['old'])[ix]
    ok=np.array([v['strict'] for v in words[:340]],dtype=bool).reshape(170,2).all(1)
    alias=np.array(read(fit.D/'anchors.json')['pick'])[ix]==ix
    masks=dict(all=alias|~alias,stable8=stable,stable10=stable&ok,matched=alias,wrong=~alias)
    earlier={(v['mode'],v['method'],v['taxon']):v['full'] for v in lines(th.D)}
    U=np.load(D/'main_address.npz');g=f64(U['gate'])
    X=f64(U['x'])*(g/(1+np.exp(-g)))[:,None]
    A,H=[f64(np.load(D/f'main_hs{l}.npy',mmap_mode='r')[:,-1]) for l in [28,30]]
    side=np.load(lock.D/'part.npz');P=np.clip(A@side['w']-side['offset'],0,1)
    rep['organ']=dict(false_flower=int(((P>=.5)&~flower).sum()),miss=int(((P<.5)&flower).sum()),
        min_flower=float(P[flower].min()),max_fruit=float(P[~flower].max()))
    if first:save(D/'natural.json',tab)
    need(read(D/'natural.json')==tab,'natural')
    for j,mode in enumerate(['supplied','auto']):
        pairs={}
        a,h,z=[tr.endpoint(k)[ix+340*j]@x.T for k,x in [('L28',A),('L30',H),('Z',X)]]
        for tag,y in methods(P,a,h,z):
            y=y.astype(float)
            low=y[own].reshape(170,2).min(1)
            spill=abs(y[flower[None,:]&~own]).reshape(170,338).max(1)
            fruit=abs(y[:,~flower]).max(1)
            hit=low>=.5;safe=hit&(spill<=.1);passed=safe&(fruit<=.1)
            before=np.array([earlier[mode,tag,t] for t in targets]) if tag!='noPart' else None
            pairs[tag]=passed.reshape(-1,2).all(1)
            for group,m in masks.items():
                allm=m.reshape(-1,2).all(1)
                stats.append(dict(mode=mode,method=tag,group=group,n=int(m.sum()),target=int(hit[m].sum()),flower=int(safe[m].sum()),
                    full=int(passed[m].sum()),pairs=int(allm.sum()),dyads=int(pairs[tag][allm].sum()),
                    both_frames=int((passed&before)[m].sum()) if before is not None else None,
                    joint=int((passed&before).reshape(-1,2).all(1)[allm].sum()) if before is not None else None))
            for i,t in enumerate(targets):
                save_tab.append(dict(mode=mode,method=tag,taxon=str(t),stable8=bool(stable[i]),stable10=bool(stable[i]&ok[i]),
                    alias_ok=bool(alias[i]),minH=float(h[i,own[i]].min()),minZ=float(z[i,own[i]].min()),
                    own=float(low[i]),others=float(spill[i]),fruit=float(fruit[i]),full=bool(passed[i]),
                    both_frames=bool(passed[i]&before[i]) if before is not None else None))
        rep[mode]={k:ci(pairs['StepHZ'].astype(float)-pairs[k],fam[::2]) for k in ['StepL30','StepZ']}
    combo=next(x['joint'] for x in stats if x['mode']=='auto' and x['method']=='StepHZ' and x['group']=='all')
    rep['passed']=bool(combo>=22 and all(v[0]>=.05 and v[1]>0 for v in rep['auto'].values()))
    return rep,save_tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,3)
