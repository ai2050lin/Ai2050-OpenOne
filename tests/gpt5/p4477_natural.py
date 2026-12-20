"""P4477. Frozen name readout on untouched question genera, plus native input to B34."""
from contextlib import contextmanager,ExitStack
import p4477_rank as r
from p4477_rank import (BASE,OLD,nat,mat,need,read,save,check_write,file_sha,digest,HUES,src,execute,logger,
    parent,Tokenizer,validate_plan,HERE,lines,b,np,threadpool_limits,floats,Counter,make,ci,re,ident)
ROOT=BASE/'natural';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='fcd9e7a475a8fe193a533c6bd64d57ba0cb7350ace90464f7a3c4c705d41a7de'
RULE=('Freeze hs32WD chosen only from P4476, paired with hs32, hs32W, hs32D, input, spell, noun, hs28. '
 'Strict opposite-name and opposite-order single query, 340 candidates incl sibling, ties fail. No answer or '
 'taxonomy for ranking; pool-specific unsupervised transforms. Family resampling seed4475 4000 samples. Claim '
 'increment at +.05 top1 vs hs32 lower>0 AND all8 positive lower; judge all, same, family absent P4476 with '
 '>=30 genera separately; require >=.50 top1 AND >=.25 all8 independently for addressing. Also clean, order, '
 'length match subgroups. Unseen means relative to P4476 questions; sources known, names may have been in pretraining. '
 'Labels for diagnosis only, no external confirmation. Pilot 8 genera then main; valid color first >=.65 and >=.55 '
 'each order. Save B34 native input gate up for separate response analysis. CUDA serial 2700s disk 7GiB RAM9 GiB '
 'GPU free 12 GiB. 41 endpoints 4 positions. No intervention.')
def build():
    chosen=read(r.D/'reserve.json');tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    rows=[];intro,nlab,plab=nat.p.oldn.g.r.TASKS[0]
    for pair in chosen:
        x,y=pair['plants']
        for name in ['taxon','common']:
            for order in ['NP','PN']:
                for j,v in enumerate([x,y]):
                    s=intro+'\n';off={}
                    for k in order:
                        label,value=(nlab,v[name]) if k=='N' else (plab,'flower')
                        s+=label+':\n';off[k]=(len(s),len(s)+len(value));s+=value+'\n'
                    s+='The answer is "'
                    e=tok.encode(s,add_special_tokens=False)
                    sp={k:[z for z,(lo,hi) in enumerate(e.offsets) if lo<c and hi>a] for k,(a,c) in off.items()}
                    need(tok.decode(e.ids)==s and len(e.ids)<=59 and not (set(re.findall('[a-z]+',s.lower()))&set(HUES)),'prompt')
                    need(all(tok.decode([e.ids[z] for z in sp[k]])==s[a:c] for k,(a,c) in off.items()),'noun')
                    pos=[sp['N'][-1],sp['P'][-1],max(sp['N']+sp['P'])+1,len(e.ids)-1]
                    idx=pair['pair']
                    rows.append(dict(case_id=f'T{idx}:{name}:{order}:{j}',pair=idx,side=j,panel=pair['panel'],stage=pair['stage'],
                        family=v['family'],newfamily=pair['newfamily'],genus=v['genus'],taxon=v['taxon'],noun=v[name],name=name,
                        order=order,code=v['code'],field='flower',sources=v['flower_sources'],gold=HUES.index(v['flower']),
                        multiple=min(x['support'],y['support'])>=2,matched=x['lengths']==y['lengths'],ids=e.ids,spans=sp,
                        pos=pos,text=s,form=0))
    need(len(rows)==len({v['text'] for v in rows})==1424,'size')
    return dict(**mat.ident(),cases=rows)
def design():
    return make(__file__,'natural','P4477 新属花色题单问双名检索与第 34 块上投影输入',
        '固定白化与局部密度校正改善新属异名定位。','两物两名称两语序，保持 340 候选，与未经校正的第 32 层比较。',RULE,
        build(),dict(seed=4440,ref=REF,method='hs32WD',roster=file_sha(r.D/'reserve.json')),[],True,list(range(41)),
        'Natural fields plus terminal A/B heads, B34 MLP input and gate/up U9998; no matched token interventions.',5)
def prior():
    need(file_sha(r.D/'index.json')==REF and read(r.D/'conclusion.json')['method']=='hs32WD','freeze')
    b.prior(r)
    q=build();prev=read(nat.D/'questions.json')['cases']
    for f in [lambda v:v['genus'],lambda v:v['taxon'].split()[1][:5],lambda v:v['noun'].lower()]:
        need(not {f(v) for v in q['cases']}&{f(v) for v in prev},'P4476 overlap')
def run(q,s):
    import p4440_order as old
    prev=old.Stream
    class Capture(prev):
        @contextmanager
        def block(self,l):
            with super().block(l) as layer:
                tag='main' if (D/'main_hs00.npy').exists() else 'pilot'
                dest=D/f'{tag}_address.npz'
                if l!=34 or dest.exists():
                    yield layer
                    return
                d={'x':[],'gate':[],'up':[]}
                def hook(k):
                    def cap(_,args,out):
                        if k=='gate':d['x'].append(old.bits(args[0][:,-1]))
                        d[k].append(old.bits(out[:,-1,9998]))
                    return cap
                mlp=layer.mlp
                with ExitStack() as stack:
                    for k in ('gate','up'):stack.enter_context(getattr(mlp,k+'_proj').register_forward_hook(hook(k)))
                    yield layer
                data={};n=sum(v['stage']==tag for v in q['cases'])
                for k,h in d.items():
                    y=np.concatenate(h);need(np.array_equal(y[:64],y[-64:]),'B34 repeat')
                    data[k]=y[:n]
                np.savez(dest,**data,gate_row=old.bits(mlp.gate_proj.weight[9998]),up_row=old.bits(mlp.up_proj.weight[9998]),
                    down=old.bits(mlp.down_proj.weight[:,9998]))
    old.Stream=Capture
    oldpath=(nat.D,nat.ROOT,nat.PF)
    nat.D,nat.ROOT,nat.PF=D,ROOT,PF
    try:nat.run(q,s)
    finally:
        nat.D,nat.ROOT,nat.PF=oldpath
        old.Stream=prev
    if read(D/'main_gate.json')['passed']:
        rows=[v for v in q['cases'] if v['stage']=='main']
        with threadpool_limits(limits=3):
            sims=r.generate(rows,D,np.arange(len(rows)),logger(D,900))
            np.savez(D/'retrieval.npz',**{k:sims[k] for k in ['hs32WD','hs32','hs32W','hs32D','input','spell','noun','hs28']})
def evaluate(rows,sims):
    _,_,clean=ident.info(dict(cases=rows))
    dy=rows[::8];fam=np.array([v['family'] for v in dy])
    flags=lambda k:np.array([v[k] for v in dy],bool)
    same=np.array([v['panel']=='same' for v in dy])
    ext=dict(newfamily=flags('newfamily'),matched=flags('matched'),unmatched=~flags('matched'),newclean=flags('newfamily')&clean)
    stats=r.measures(sims,rows,clean,ext)
    tab=r.details(rows,sims,'hs32WD');report=dict(groups=r.summarize(tab))
    a,b0=[ident.metrics(sims[k]) for k in ['hs32WD','hs32']]
    for k,m in dict(all=same|~same,same=same,diff=~same,clean=clean,**ext).items():
        if not m.any():continue
        v=report[k]=dict(n=int(m.sum()),families=len(set(fam[m])))
        for label in ['top1','top5','all8','sibling']:
            v[label]=ci(a[label][m],fam[m])
            v[label+'_gain']=ci((a[label]-b0[label])[m],fam[m])
        v['gain_pass']=bool(m.sum()>=30 and v['top1_gain'][0]>=.05 and min(v['top1_gain'][1],v['all8_gain'][1])>0)
        v['address']=bool(m.sum()>=30 and v['top1'][0]>=.5 and v['all8'][0]>=.25)
        v['route_counts']=(a['ranks'][m]==1).sum((0,2)).tolist()
    return report,tab,stats
def score(q,s,first):
    old=nat.D;nat.D=D
    try:res,tab,stats=nat.score(q,s,first)
    finally:nat.D=old
    if res['main']['passed']:
        rows=[v for v in q['cases'] if v['stage']=='main']
        more,rank,meas=evaluate(rows,dict(np.load(D/'retrieval.npz')))
        res['identity']=more
        src.write_csv(D/'ranks.csv',rank);src.write_csv(D/'ranking.csv',meas)
        by={v['case']:v for v in rank}
        for v in tab:v['lookup']=by.get(v['case_id'])
    return res,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,7)
