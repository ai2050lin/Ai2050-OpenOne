import json
from pathlib import Path

p=Path('D:/AI2050/Ai2050-OpenOne/tests/gpt5/unaided_colour_c1_noun_path_localize.py')
src=p.read_text(encoding='utf-8')

# --- 1. setup: extract make_spans ---
old_setup=src[src.index('def setup(model,rows):'):src.index('def full_block(model,layer,c,x,units=None):')]
new_setup='''def make_spans(rows,width=WIDTH):
    """Noun span (closed interval from the question file) plus two deterministic same-width random spans; seed decoupled from METHOD (R-MET-51)."""
    off=width-np.array([len(q['input_ids']) for q in rows])
    span=np.zeros((len(rows),width),dtype=bool);rnd=[np.zeros((len(rows),width),dtype=bool) for _ in range(2)]
    for i,q in enumerate(rows):
        s,e=q['span'];span[i,off[i]+s:off[i]+e+1]=True
        w=e-s+1;lo,hi=off[i]+2,off[i]+len(q['input_ids'])-3
        used={j for j in range(off[i]+s,off[i]+e+1)}
        for k,r in enumerate(rnd):
            placed=False
            for attempt in range(64):
                seed=int.from_bytes(hashlib.sha256(f'{MATERIAL_TAG}|{q["case_id"]}|rnd{k}|{attempt}'.encode()).digest()[:8],'little')
                start=int(np.random.default_rng(seed).integers(lo,hi-w+2))
                cand=set(range(start,start+w))
                taken=used|{j for rr in rnd[:k] for j in np.flatnonzero(rr[i])}
                if not (cand&taken):
                    r[i,list(cand)]=True;placed=True;break
            assert placed,f'no random span for {q["case_id"]} kind {k}'
    return dict(noun=span,rnd1=rnd[0],rnd2=rnd[1])


def setup(model,rows):
    t=model.t;ids=t.full((BATCH,WIDTH),model.tok.pad_token_id,dtype=t.long,device='cuda')
    valid=t.zeros_like(ids,dtype=t.bool)
    for i,q in enumerate(rows+[rows[-1]]*(BATCH-len(rows))):
        n=len(q['input_ids']);ids[i,-n:]=t.tensor(q['input_ids'],device='cuda');valid[i,-n:]=True
    return dict(ids=ids,valid=valid,position=(valid.cumsum(-1)-1).masked_fill(~valid,0),x=model.decoder.embed_tokens(ids).cpu(),
                mask=valid[:,None,None,:]&t.ones(WIDTH,WIDTH,dtype=t.bool,device='cuda').tril(),
                spans=make_spans(rows+[rows[-1]]*(BATCH-len(rows))))


'''
src=src.replace(old_setup,new_setup)

# --- 2. decide + analyse rewrite ---
i0=src.index('def decide(table,tech_ok,th):')
i1=src.index('def selftest():')
new_da='''def bootstat(X,draws):
    """Object-grouped bootstrap of the mean with a two-sided p (R-MET-50: p direction matches the criterion)."""
    m=X[draws].mean(1)
    sd=float(X.std(ddof=1)) if len(X)>1 else 0.
    degenerate=bool(sd==0.)
    if degenerate:
        return dict(mean=float(X.mean()),lo=float(X.mean()),hi=float(X.mean()),p=0. if X.mean()>0 else 1.,degenerate=True,d=None)
    d=float(X.mean()/sd)
    return dict(mean=float(X.mean()),lo=float(np.quantile(m,.025)),hi=float(np.quantile(m,.975)),
        p=float(min(1.,2*min((m<=0).mean(),(m>=0).mean()))),degenerate=False,d=d)


def decide(res,tech_ok,th):
    loc=res['loc']
    if not tech_ok:
        verdict='TECH-FAIL（技术门）'
    elif res['drop']['lo']<=0:
        verdict='NO-RETRIEVAL-SIGNAL'
    elif not res['spec']['pass']:
        verdict='NOT-NOUN-SPECIFIC + '+loc
    else:
        verdict='NOUN-SPECIFIC + '+loc
    nxt={'TECH-FAIL（技术门）':'修门后按真实状态重跑',
        'NO-RETRIEVAL-SIGNAL':'物名 span 注意力通路写入排除集；C 换靶（MLP 直通或前缀位置表示）',
        'NOT-NOUN-SPECIFIC':'一般内容贡献主导；定位读数降为线索，C 换靶',
        }.get(verdict.split(' + ')[0],'以 S* 层为靶做写入者分解（C2）')
    return dict(verdict=verdict,loc=loc,next_step=nxt)


def analyse(work,spec,qs,out=None):
    work=Path(work);out=work if out is None else Path(out)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json');th=spec['thresholds']
    assert names==arm_names(spec) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]
    S=raw['scores'].transpose(1,0,2);KL=raw['kl'].transpose(1,0).astype(np.float32);TOP=raw['top'].astype(np.int64).transpose(1,0)
    PROB=raw['prob'].transpose(1,0)
    C,A=KL.shape;ar=np.arange(C)
    base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1)
    Mb=base[ar,win]-base[ar,rival]
    Ma=np.take_along_axis(S,win[:,None,None].repeat(A,1),2)[:,:,0]-np.take_along_axis(S,rival[:,None,None].repeat(A,1),2)[:,:,0]
    DM=Ma-Mb[:,None];WC=S.argmax(-1)!=win[:,None]
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(MDL/'tokenizer.json'));cids=set(sum(spec['choices'],[]));kind={}
    for key in np.unique(TOP):
        if key in cids:
            kind[int(key)]=1;continue
        text=tok.decode([int(key)]).strip()
        kind[int(key)]=2 if text and all(unicodedata.category(ch)[0]=='P' for ch in text) else 3
    CAT=np.array([[0 if TOP[i,a]==TOP[i,0] else kind[int(TOP[i,a])] for a in range(A)] for i in range(C)],np.int8)
    fam=np.array([q['family_id'] for q in qs]);members=[np.flatnonzero(fam==f) for f in sorted(set(fam))]
    assert all(len(m)==2 for m in members),'each object must contribute exactly two frames'
    rng=np.random.default_rng(spec['seed']);pair=np.array(members);F=len(members)
    draws=pair[rng.integers(0,F,size=(spec['bootstrap'],F))].reshape(spec['bootstrap'],-1)
    idx=lambda nm:names.index(nm)
    a_cut=idx('cut@40')
    drop=Mb-Ma[:,a_cut]
    drop_b=bootstat(drop,draws)
    rnds=[bootstat(Mb-Ma[:,idx(f'rnd{r}@40')],draws) for r in (1,2)]
    dspec=drop-(Mb-Ma[:,idx('rnd1@40')]+Mb-Ma[:,idx('rnd2@40')])/2
    spec_b=bootstat(dspec,draws)
    spec_b['pass']=bool((not spec_b['degenerate'] and spec_b['d']>=th['spec_d'] and spec_b['lo']>0 and spec_b['p']<th['alpha'])
        or (spec_b['degenerate'] and spec_b['mean']>0))
    drop_mean=float(drop.mean())
    if drop_mean<=1e-9:
        r_l={l:None for l in range(LAYERS)};sstar=[];loc='NO-SIGNAL'
    else:
        r_l={l:(float(Ma[:,idx(f'res@{l}')].mean())-float(Ma[:,a_cut].mean()))/drop_mean for l in range(LAYERS)}
        order=sorted(range(LAYERS),key=lambda l:-r_l[l]);acc=0.;sstar=[]
        for l in order:
            sstar.append(l);acc+=r_l[l]
            if acc>=th['recall']:break
        loc='LOCALIZED' if len(sstar)<=5 else ('MULTI-REGION' if len(sstar)<=29 else 'DISTRIBUTED-REDUNDANT')
    tech_ok=(tech['archive_exact']==tech['archive_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    res=dict(drop=drop_b,rnd=rnds,spec=spec_b,recall={str(l):r_l[l] for l in range(LAYERS)},sstar=sstar,loc=loc,drop_mean=drop_mean)
    verdict=decide(res,tech_ok,th)
    # per-layer cut curve + restore recall (D25: print all layers)
    cut_curve=[]
    for l in range(1,LAYERS+1):
        a=idx(f'cut@{l}')
        cut_curve.append(dict(L=l,m_mean=float(Ma[:,a].mean()),m_lo=float(np.quantile(Ma[:,a],.25)),m_hi=float(np.quantile(Ma[:,a],.75)),
            wc=float(WC[:,a].mean()),cw=float((CAT[:,a]==1).mean()),kl_med=float(np.median(KL[:,a]))))
    rnd_curve=[]
    for r in (1,2):
        rnd_curve.append({f'{l}':dict(m_mean=float(Ma[:,idx(f'rnd{r}@{l}')].mean()),wc=float(WC[:,idx(f'rnd{r}@{l}')].mean())) for l in RND_POINTS})
    # mechanism profile (norm curves, descriptive only)
    mech={}
    mech_path=work/'mech-raw.npz'
    if mech_path.exists():
        with np.load(mech_path,allow_pickle=False) as z:
            U=len(spec['units']['gp'])+len(spec['units']['g5'])
            nb=np.linalg.norm(z['base'][:,:U].astype(np.float32),axis=1).mean() if 'base' in z.files else None
        for nm in names[1:]:
            if nm in mech:
                pass
        # norms per arm
        with np.load(mech_path,allow_pickle=False) as z:
            for nm in z.files:
                arr=z[nm].astype(np.float32)
                mech[nm]=dict(unit_norm=float(np.linalg.norm(arr[:,:U],axis=1).mean()),head_norm=float(np.linalg.norm(arr[:,U:],axis=1).mean()))
    base_info=dict(median_margin=float(np.median(Mb)),median_top_prob=float(np.median(PROB[:,0])),
        colour_rate=float((CAT[:,0]==1).mean()),winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])},
        cases=C,objects=F,baseline_floor_note='behavioural floor 0.3333 (three-way random)')
    frames=np.array([q['frame'] for q in qs]);splits=np.array([q['split'] for q in qs])
    sub=dict(by_frame={str(f):dict(mean=float(drop[frames==f].mean()),n=int((frames==f).sum())) for f in (0,1)},
        by_split={s:dict(mean=float(drop[splits==s].mean()),n=int((splits==s).sum())) for s in ('train','validation','test')},
        by_winner={c:dict(mean=float(drop[win==j].mean()),n=int((win==j).sum())) for j,c in enumerate(spec['colors'])})
    conclusion=dict(schema='unaided-colour-c1-noun-path.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        drop=J(drop_b),rnd_control=J(rnds),specificity=J(spec_b),recall=J(res['recall']),sstar=[int(l) for l in sstar],
        cut_curve=J(cut_curve),rnd_curve=J(rnd_curve),mech_norm=J(mech),subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-51 anchors only seed-invariants (random-span seed uses MATERIAL_TAG).')
    profile=['# C1 物名通路切断-恢复剖面（答前位置，OLD 390 题）','',
        '|L|cut M均值 [Q1,Q3]|cut 胜出色改变|cut 色词率|cut KL中位|','','|---|---|---|---|---|']
    for r in cut_curve:
        profile.append(f"|{r['L']}|{r['m_mean']:.3f} [{r['m_lo']:.3f}, {r['m_hi']:.3f}]|{r['wc']:.3f}|{r['cw']:.3f}|{r['kl_med']:.3f}|")
    profile+=['','恢复召回 r_l（(M(res@l)−M(cut@40))/D_M）：','']
    profile.append(' '.join(f'B{l}:{r_l[l]:.3f}' if r_l[l] is not None else f'B{l}:—' for l in range(LAYERS)))
    profile+=['','',f"S* = {sstar}（|S*|={len(sstar)} → {loc}）",'',f"D_M={drop_b['mean']:.3f} [{drop_b['lo']:.3f}, {drop_b['hi']:.3f}] p={drop_b['p'] if drop_b['p'] is not None else '—'}",
        f"Δ_spec d={spec_b['d'] if spec_b['d'] is not None else '—'} [{spec_b['lo']:.3f}, {spec_b['hi']:.3f}] p={spec_b['p']:.4f} degenerate={spec_b['degenerate']}",'']
    (out/'c1-profile.md').write_text('\\n'.join(profile)+'\\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(x),4) for x in S[i,0]],winner=spec['colors'][win[i]],rival=spec['colors'][rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(DM[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\\n')
    save(out/'conclusion.json',conclusion)
    return conclusion


'''
src=src[:i0]+new_da+src[i1:]
p.write_text(src,encoding='utf-8',newline='')
print('patch2 applied')
