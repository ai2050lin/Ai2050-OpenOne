def swap_test(ctx,mk):
    """Donor specificity of one target: D1=[rival donor -> rival colour]-[third donor -> rival colour]; mk(cond,fold) names the arm."""
    th=ctx['th'];riv=ctx['riv'];thi=ctx['thi'];pick=ctx['pick']
    rr,t_r,t_t,r_t,ok,Tr,Tt=d1_arrays(ctx,mk)
    run=lambda v,e=1.:ctx['eff'](np.where(ok,v*e,0.),ok)
    conds=[c for c in CONDS3 if mk(c,'0') in ctx['names']];den=max(int(ok.sum()),1);has=bool(ok.any())
    Mr=pick(ctx['DM'],lambda f:mk('rival',f));Mt=pick(ctx['DM'],lambda f:mk('third',f))
    return dict(n=int(ok.sum()),D1=run(rr-t_r),D2=run(t_t-r_t),margin=run(Mr-Mt,-1.),
        rate=dict(rr=round(float(((rr==1)&ok).sum()/den),4),tr=round(float(((t_r==1)&ok).sum()/den),4),tt=round(float(((t_t==1)&ok).sum()/den),4),rt=round(float(((r_t==1)&ok).sum()/den),4)),
        dm_med={c:round(float(np.median(np.abs(pick(ctx['DM'],lambda f,c=c:mk(c,f))[ok]))),3) if has else None for c in conds},
        colour_rate={c:round(float(pick(ctx['CW'],lambda f,c=c:mk(c,f))[ok].mean()),4) if has else None for c in conds},
        kl_med={c:round(float(np.median(pick(ctx['KL'],lambda f,c=c:mk(c,f))[ok])),3) if has else None for c in conds},
        _ok=ok,_rr=rr,_tr=t_r)


def head_test(ctx,setter,matched):
    """Set ablation minus the mean of the matched sets: margin change and colour-to-colour change."""
    pick=ctx['pick']
    G=pick(ctx['DM'],setter);Ms=np.mean([pick(ctx['DM'],m) for m in matched],0)
    cg=pick(ctx['CC'].astype(float),setter);cm=np.mean([pick(ctx['CC'].astype(float),m) for m in matched],0)
    kg=pick(ctx['KL'],setter);km=np.mean([pick(ctx['KL'],m) for m in matched],0)
    return dict(effect=ctx['eff'](G-Ms),colour=ctx['eff'](cg-cm),dm_med_g=round(float(np.median(G)),3),dm_med_m=round(float(np.median(Ms)),3),
        kl_med_g=round(float(np.median(kg)),4),kl_med_m=round(float(np.median(km)),4),_E=G-Ms)


def head_single(ctx,r):
    G=ctx['pick'](ctx['DM'],lambda f:f'head:s{r}:{f}')
    return dict(effect=ctx['eff'](G),dm_med=round(float(np.median(G)),3))


def group_test(ctx,prefix,x):
    """Donor specificity of a group-indexed target (residual or full-vector swap); each row uses the donor group it receives from."""
    th=ctx['th'];riv=ctx['riv'];thi=ctx['thi']
    Tr=ctx['pickg'](ctx['TC'],lambda g:f'{prefix}:rival:{x}:{g}');Tt=ctx['pickg'](ctx['TC'],lambda g:f'{prefix}:third:{x}:{g}')
    ok=(ctx['cnt'][riv,ctx['rg']]>=th['min_donor'])&(ctx['cnt'][thi,ctx['rg']]>=th['min_donor'])
    D1=np.where(ok,(Tr==riv).astype(float)-(Tt==riv).astype(float),0.)
    Mr=ctx['pickg'](ctx['DM'],lambda g:f'{prefix}:rival:{x}:{g}');Mo=ctx['pickg'](ctx['DM'],lambda g:f'{prefix}:own:{x}:{g}')
    den=max(int(ok.sum()),1)
    return dict(n=int(ok.sum()),D1=ctx['eff'](D1,ok),rr=round(float(((Tr==riv)&ok).sum()/den),4),tr=round(float(((Tt==riv)&ok).sum()/den),4),
        dm_med_rival=round(float(np.median(np.abs(Mr[ok]))),3) if ok.any() else None,dm_med_own=round(float(np.median(np.abs(Mo[ok]))),3) if ok.any() else None)


def decide(R,formal):
    if not formal:
        return dict(verdict='技术门未过（试跑）',next_step='修量具，不判',exclude_head_set=False,exclude_single_layer=False)
    if not R['tech_ok']:
        return dict(verdict='TECH-FAIL（技术门）',next_step='修量具，不判',exclude_head_set=False,exclude_single_layer=False)
    if not R['pc_e_ok']:
        return dict(verdict='TECH-FAIL（正对照·终点）',next_step='查终点编码与剂量规则',exclude_head_set=False,exclude_single_layer=False)
    if not R['valid']['old']:
        return dict(verdict='TECH-FAIL（正对照·供体）',next_step='类平均供体在 OLD 上不成立，换供体构造',exclude_head_set=False,exclude_single_layer=False)
    valid=[s for s in STRATA if R['valid'][s]]
    npass=int(sum(R['primary'][f'{s}:{g}']['pass'] for s in valid for g in GT))
    old_ok=all(R['primary'][f'old:{g}']['pass'] for g in GT)
    if npass==6 and len(valid)==3:
        v4='SINGLE-LAYER-CONFIRMED'
    elif old_ok:
        v4='SINGLE-LAYER-PARTIAL'
    else:
        v4='SINGLE-LAYER-NULL / '+('MULTI-LAYER-ONLY' if all(R['persistent'][f'old:{g}']['T-S'] for g in GT) else 'NOT-REPLICATED')
    hp=[s for s in STRATA if R['heads'][s]['T-H2']]
    if hp:
        v5='HEAD-WRITER';excl=False
    elif R['power_ok']:
        v5='NO-HEAD-WRITER';excl=True
    else:
        v5='POWER-INSUFFICIENT';excl=False
    nxt={'SINGLE-LAYER-CONFIRMED':'B34 单层系数携色成立（E2 复现级）；进入 C，以 B34 G+ 系数的写入者为靶',
         'SINGLE-LAYER-PARTIAL':'以 OLD 为准进入 C；查新层位的供体与泛化',
         'SINGLE-LAYER-NULL / MULTI-LAYER-ONLY':'B2 读数来自自起始层持续强制；改以多层联合系数为目标',
         'SINGLE-LAYER-NULL / NOT-REPLICATED':'单层单元系数交换子路线写入排除集'}[v4]
    nxt+='；头线：'+('以过门的头集合为 C 的入口' if hp else v5+('，对齐能量前 8 头集合置零写入排除集' if excl else ''))
    return dict(verdict=v4+' + '+v5,coefficient=v4,head=v5,passed_primary=npass,valid_strata=valid,head_writer_strata=hp,next_step=nxt,
        exclude_head_set=excl,exclude_single_layer=v4.endswith('NOT-REPLICATED'))


def slim(e):
    return {k:v for k,v in e.items() if k in ('n','objects','mean','d','lo','hi','p')}


def analyse(work,spec,qs):
    work=Path(work)
    with np.load(work/'scan-raw.npz',allow_pickle=False) as z:
        raw={k:z[k] for k in z.files}
    names=read(work/'arm-names.json');tech=read(work/'technical.json');heads=read(work/'head-nomination.json')
    th=spec['thresholds'];formal=len(qs)==1096
    with np.load(work/'donor-means.npz',allow_pickle=False) as z:
        counts=z['counts']
    assert names==arm_names(heads) and raw['case_ids'].tolist()==[q['case_id'] for q in qs]
    S=raw['scores'].transpose(1,0,2).astype(np.float32);KL=raw['kl'].transpose(1,0).astype(np.float32)
    TOP=raw['top'].astype(np.int64).transpose(1,0);PROB=raw['prob'].transpose(1,0).astype(np.float32)
    C,A=KL.shape;ar=np.arange(C);idx=lambda nm:names.index(nm)
    base=S[:,0];win=base.argmax(1);tmp=base.copy();tmp[ar,win]=-np.inf;rival=tmp.argmax(1);tmp[ar,rival]=-np.inf;third=tmp.argmax(1)
    Mb=base[ar,win]-base[ar,rival]
    Ma=np.take_along_axis(S,win[:,None,None].repeat(A,1),2)[:,:,0]-np.take_along_axis(S,rival[:,None,None].repeat(A,1),2)[:,:,0]
    DM=Ma-Mb[:,None]
    TC=colour_index(TOP,spec['choices']);CW=(TC>=0).astype(float);CC=((TC>=0)&(TC!=TC[:,[0]])).astype(float)
    mt=meta(spec,qs);nom=p2.nomination();rng=np.random.default_rng(spec['seed'])
    ctx={s:make_ctx(s,spec,mt,qs,nom,names,counts,rng,win,rival,third,TC,CW,CC,DM,KL) for s in STRATA}
    ctx['newobj_all']=make_ctx('newobj',spec,mt,qs,nom,names,counts,rng,win,rival,third,TC,CW,CC,DM,KL,False)
    mk_sw=lambda pre,c,x,tag,f,s:f'{pre}:{c}:{x}:{tag}:{f}:{s}'
    one=[x for x in tech['per_packet'] if x['stage']==1]
    closure=max(max(x['closure_gate'],x['closure_up']) for x in one)
    tech_ok=bool(tech['archive_exact']==tech['archive_total']==tech['old_rows'] and tech['swap_archive_exact']==tech['swap_archive_total']==tech['old_rows']
        and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'] and tech['self_units_equal'] and tech['self_full_equal'] and tech['pc_e_untouched_equal']
        and closure<=th['closure'] and (tech['donor_means_equal_archived'] or not formal))
    power_ok=bool(spec['power']['old']['ok'] and spec['power']['newphrase']['ok'])
    # --- positive controls ---
    pc_e={};valid={};res={};full={}
    for s in STRATA:
        c_=ctx[s];held=np.isin(c_['rg'],(0,2,4));te=TC[c_['rows'][held],idx('pc-e')]
        pc_e[s]=dict(n=int(held.sum()),rival_rate=round(float((te==c_['riv'][held]).mean()),4))
        res[s]={f'B{x}':group_test(c_,'res',x) for x in R_LAYERS}
        valid[s]=pass_d(res[s]['B39']['D1'],th,True)
        full[s]={f'B{x}':group_test(c_,'full',x) for x in U_LAYERS}
    pc_e_ok=bool(all(v['rival_rate']>=th['pc_e'] for v in pc_e.values()) and tech['pc_e_untouched_equal'])
    # --- primary: single-layer swap at B34 ---
    primary={};keys=[f'{s}:{g}' for s in STRATA for g in GT]
    for s in STRATA:
        for tag in GT:
            r=swap_test(ctx[s],lambda c,f,s=s,tag=tag:mk_sw('sw1',c,TARGET,tag,f,s));ok=r['_ok'];d1=r['_rr']-r['_tr']
            rm=[swap_test(ctx[s],lambda c,f,d=d,s=s,tag=tag:mk_sw('sw1',c,TARGET,f'{tag}{d}',f,s)) for d in range(DRAWS)]
            r['SM']=ctx[s]['eff'](np.where(ok,d1-np.mean([x['_rr']-x['_tr'] for x in rm],0),0.),ok)
            for junk in ('_ok','_rr','_tr'):
                r.pop(junk)
            primary[f'{s}:{tag}']=r
    r1=bh([pof(primary[k]['D1']['p']) for k in keys],th['alpha']);r2=bh([pof(primary[k]['SM']['p']) for k in keys],th['alpha'])
    for k,x1,x2 in zip(keys,r1,r2):
        primary[k]['T-S']=pass_d(primary[k]['D1'],th,x1);primary[k]['T-SM']=pass_d(primary[k]['SM'],th,x2)
        primary[k]['pass']=bool(primary[k]['T-S'] and primary[k]['T-SM'])
    # --- persistent replication of B2 ---
    persistent={}
    for s in STRATA:
        for tag in GT:
            r=swap_test(ctx[s],lambda c,f,s=s,tag=tag:mk_sw('swP',c,TARGET,tag,f,s))
            for junk in ('_ok','_rr','_tr'):
                r.pop(junk)
            persistent[f'{s}:{tag}']=r
    rp=bh([pof(persistent[k]['D1']['p']) for k in keys],th['alpha'])
    for k,x in zip(keys,rp):
        persistent[k]['T-S']=pass_d(persistent[k]['D1'],th,x)
    # --- single-layer profile B32-B37 ---
    layers={}
    lk=[f'{s}:B{x}:{g}' for s in STRATA for x in U_LAYERS if x!=TARGET for g in GT]
    for s in STRATA:
        for x in U_LAYERS:
            for g in GT:
                if x==TARGET:
                    continue
                r=swap_test(ctx[s],lambda c,f,s=s,x=x,g=g:mk_sw('sw1',c,x,g,f,s))
                for junk in ('_ok','_rr','_tr'):
                    r.pop(junk)
                layers[f'{s}:B{x}:{g}']=r
    rl=bh([pof(layers[k]['D1']['p']) for k in lk],th['alpha'])
    for k,x in zip(lk,rl):
        layers[k]['T-S']=pass_d(layers[k]['D1'],th,x)
    # --- wide targets: always set at B34, full vector B32-B37 ---
    wide={}
    for s in STRATA:
        r=swap_test(ctx[s],lambda c,f,s=s:mk_sw('sw1',c,TARGET,'al',f,s))
        for junk in ('_ok','_rr','_tr'):
            r.pop(junk)
        wide[f'{s}:al']=r
        for x in U_LAYERS:
            wide[f'{s}:full{x}']=full[s][f'B{x}']
    wk=list(wide);rw=bh([pof(wide[k]['D1']['p']) for k in wk],th['alpha'])
    for k,x in zip(wk,rw):
        wide[k]['pass']=pass_d(wide[k]['D1'],th,x)
    # --- heads ---
    hd={}
    for s in STRATA:
        r=head_test(ctx[s],lambda f:f'head:rem:{f}',[lambda f,d=d:f'head:remc{d}:{f}' for d in range(DRAWS)])
        r['singles']=[head_single(ctx[s],k) for k in range(SINGLE)]
        hd[s]=r
    rh=bh([pof(hd[s]['effect']['p']) for s in STRATA],th['alpha'])
    for s,x in zip(STRATA,rh):
        r=hd[s];c_=r['colour'];r.pop('_E')
        r['T-H2']=pass_d(r['effect'],th,x);r['T-H4']=bool(c_['mean'] is not None and c_['mean']>=th['pts'] and c_['lo'] is not None and c_['lo']>0)
    merged={f'B{x}':group_test(ctx['newobj_all'],'res',x) for x in R_LAYERS}['B39']
    R=dict(tech_ok=tech_ok,pc_e_ok=pc_e_ok,valid=valid,primary=primary,persistent=persistent,heads=hd,power_ok=power_ok)
    verdict=decide(R,formal)
    per_base={}
    for s in STRATA:
        c_=ctx[s];rows=c_['rows'];nn=c_['noun_new']
        per_base[s]=dict(cases=int(len(rows)),objects=int(c_['objects']),colour_rate=round(float(CW[rows,0].mean()),4),median_margin=round(float(np.median(Mb[rows])),4),
            winner_counts={col:int((win[rows]==j).sum()) for j,col in enumerate(COLORS)},new_noun_rows=int(nn.sum()))
    head_summary={f:dict(heads=[(h['layer'],h['head'],h['aligned'],h['share']) for h in heads[f]['heads']],energy=heads[f]['energy'],
        matched_layers=[[m['layer'] for m in ms] for ms in heads[f]['matched']]) for f in ('0','1')}
    conclusion=dict(schema='unaided-colour-coefficient-confirm.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in tech.items() if k!='per_packet'}|dict(closure_gate_max=closure,technical_passed=tech_ok),
        positive_control_endpoint=pc_e,positive_control_endpoint_passed=pc_e_ok,donor_validity=valid,residual_swap=res,
        primary={k:v|dict(D1=slim(v['D1']),D2=slim(v['D2']),margin=slim(v['margin']),SM=slim(v['SM'])) for k,v in J(primary).items()},
        persistent={k:v|dict(D1=slim(v['D1']),D2=slim(v['D2']),margin=slim(v['margin'])) for k,v in J(persistent).items()},
        single_layer_profile={k:v|dict(D1=slim(v['D1']),D2=slim(v['D2']),margin=slim(v['margin'])) for k,v in J(layers).items()},
        wide={k:v|dict(D1=slim(v['D1'])) for k,v in J(wide).items()},full_vector={s:{x:slim(v['D1']) for x,v in full[s].items()} for s in STRATA},
        heads={s:v|dict(effect=slim(v['effect']),colour=slim(v['colour']),singles=[dict(effect=slim(x['effect']),dm_med=x['dm_med']) for x in v['singles']]) for s,v in J(hd).items()},
        head_nomination=head_summary,newobj_merged_res39=slim(merged['D1']),base=per_base,power=spec['power'],power_ok=power_ok,verdict=verdict,
        gpu_seconds=tech['seconds'],synthetic=False)
    assert len(json.dumps(conclusion,ensure_ascii=False).encode('utf-8'))<60000,'conclusion must stay under the 64 KB archive limit'
    prof=['# 确认轮：单层系数交换、正对照、头置零（答前位置）','',
        '|层位|对象|rival 供体→rival 色|third 供体→rival 色|D1 均值 [95% 下界, 上界]|d|T-S|组−匹配 d [下界]|T-SM|','|---|---|---|---|---|---|---|---|---|']
    for s in STRATA:
        for tag in GT:
            r=primary[f'{s}:{tag}'];e=r['D1'];m=r['SM']
            prof.append(f"|{s}|B34 {tag}（单层）|{r['rate']['rr']:.3f}|{r['rate']['tr']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{'过' if r['T-S'] else '—'}|{m['d']} [{m['lo']}]|{'过' if r['T-SM'] else '—'}|")
        for tag in GT:
            r=persistent[f'{s}:{tag}'];e=r['D1']
            prof.append(f"|{s}|B34 {tag}（自 B34 持续）|{r['rate']['rr']:.3f}|{r['rate']['tr']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{'过' if r['T-S'] else '—'}|—|—|")
        for x in R_LAYERS:
            r=res[s][f'B{x}'];e=r['D1']
            prof.append(f"|{s}|残差交换 B{x} 输入|{r['rr']:.3f}|{r['tr']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{'过' if pass_d(e,th,True) else '—'}|—|{'可解释' if valid[s] else '不可解释'}|")
        h=hd[s];e=h['effect'];c_=h['colour']
        prof.append(f"|{s}|前 8 头置零 − 匹配|ΔM 均值 {e['mean']}|色到色差 {c_['mean']}|[{e['lo']}, {e['hi']}]|{e['d']}|{'过' if h['T-H2'] else '—'}|[{c_['lo']}, {c_['hi']}]|{'过' if h['T-H4'] else '—'}|")
    prof+=['','|层位|层|对象|rival→rival|third→rival|D1 均值 [下界, 上界]|d|T-S|','|---|---|---|---|---|---|---|---|']
    for x in U_LAYERS:
        for g in GT:
            for s in STRATA:
                r=layers.get(f'{s}:B{x}:{g}',primary.get(f'{s}:{g}'));e=r['D1']
                prof.append(f"|{s}|B{x}|{g}|{r['rate']['rr']:.3f}|{r['rate']['tr']:.3f}|{e['mean']} [{e['lo']}, {e['hi']}]|{e['d']}|{'过' if r.get('T-S') else '—'}|")
    (work/'confirm-profile.md').write_text(NL.join(prof)+NL,encoding='utf-8')
    with (work/'case_results.jsonl').open('w',encoding='utf-8',newline=NL) as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],stratum=q['stratum'],family_id=str(q['obj']),expected=q['expected'],noun_new=bool(q['noun_new']),
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(v),4) for v in S[i,0]],winner=COLORS[win[i]],rival=COLORS[rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(DM[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+NL)
    save(work/'conclusion.json',conclusion)
    return conclusion


