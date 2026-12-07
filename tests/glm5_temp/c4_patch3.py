# -*- coding: utf-8 -*-
# Patch 3: analyse criteria + decide + selftest replacement for C4.
p='tests/gpt5/unaided_colour_c4_donor_source.py'
s=open(p,encoding='utf-8').read()

# ---- decide() ----
i0=s.index('def decide(res,tech_ok,th):')
i1=s.index('def analyse(work,spec,qs,out=None):')
new_decide='''def decide(res,tech_ok,th):
    if not tech_ok:
        return dict(verdict='TECH-FAIL（技术门）',next_step='修门后按真实状态重跑')
    if not res['all']['none']['pass']:
        return dict(verdict='NO-LAYER0-ATT-SIGNAL',
            next_step=f'「层 0 注意力不承载物名位置写入（MDE d≈{res["mde_d"]}）」——C3 att-cut1@0 读法须修，att0 跌幅或属路径噪声')
    sp_=res['all']['self']['pass'];np_=res['all']['nonself']['pass']
    if sp_ and not np_:
        dw='SELF-WRITE';nxt='排除「层 0 颜色原料来自上下文汇聚」；写入端收口，转 C1/B28–B32 读取端精细分解或 E3 移植'
    elif np_ and not sp_:
        dw='CONTEXT-WRITE';nxt='上下文 token 嵌入供原料；下一步按掩码残差定位供体位置类型'
    elif sp_ and np_:
        dw='MIXED-DONOR';nxt='原料混合；用掩码可加性分解两条通路的份额'
    else:
        dw='DONOR-UNRESOLVED';nxt='两个掩码单独均不显著但 none 显著——交互完全主导；头级与掩码联合臂留待预注册'
    hw=res['heads_note']
    add=res['add']
    aw='MASK-SUB' if add['lo']>0 else ('MASK-SUPER' if add['hi']<0 else 'MASK-ADD')
    sw='COLOUR-SPECIFIC' if res['spec_any'] else 'NOT-COLOUR-SPECIFIC'
    if dw in ('SELF-WRITE',):
        pass
    return dict(verdict=f'{dw} {hw} {aw} {sw}',next_step=nxt)


'''
s=s[:i0]+new_decide+s[i1:]

# ---- analyse body ----
i0=s.index('    idx=lambda nm:names.index(nm)')
i1=s.index("    save(out/'conclusion.json',conclusion)")
new_body='''    idx=lambda nm:names.index(nm)
    # layer-0 donor decomposition
    def dd(nm):
        return Mb-Ma[:,idx(nm)]
    defs={}
    for k,nm in (('none','att0-none'),('self','att0-self'),('nonself','att0-nonself'),
                 ('self_r','att0-self-rnd1'),('nonself_r','att0-nonself-rnd1')):
        st=bootstat(dd(nm),draws)
        st['pass']=bool(dir_ok(st,th['drop_d']) and st['p']<th['alpha'])
        defs[k]=st
    add=bootstat(dd('att0-self')+dd('att0-nonself')-dd('att0-none'),draws)
    s1=bootstat(dd('att0-self')-dd('att0-self-rnd1'),draws)
    s2=bootstat(dd('att0-nonself')-dd('att0-nonself-rnd1'),draws)
    bhm=bh_pass({'self':s1,'nonself':s2},th['alpha'])
    for k,st in (('self',s1),('nonself',s2)):
        st['pass_bh']=bool(bhm.get(k,False) and dir_ok(st,th['spec_d']))
    spec_any=bool(s1['pass_bh'] or s2['pass_bh'])
    # head census (40 single-head cuts, BH over 40 + direction gate)
    sth={}
    for hh in range(NH):
        st=bootstat(dd(f'att0-h{hh}'),draws)
        st['pass_bh']=False
        sth[hh]=st
    bhh=bh_pass({f'h{hh}':sth[hh] for hh in range(NH)},th['alpha'])
    for hh in range(NH):
        sth[hh]['pass_bh']=bool(bhh.get(f'h{hh}',False) and dir_ok(sth[hh],th['drop_d']))
    sig_heads=[hh for hh in range(NH) if sth[hh]['pass_bh']]
    heads_note=f'HEADS:{{{",".join(map(str,sig_heads))}}}' if 0<len(sig_heads)<=8 else (f'HEADS-SPREAD(n={len(sig_heads)})' if len(sig_heads)>=10 else 'HEAD-UNRESOLVED')
    drift=bool(abs(float(defs['none']['mean'])-C3_ATT0)>0.5)
    import math
    mde_d=round((1.959964+0.841621)/math.sqrt(F),3)
    res=dict(all={k:J(v) for k,v in defs.items()},add=J(add),spec_mask=dict(self=J(s1),nonself=J(s2)),spec_any=spec_any,
        heads={str(hh):J(sth[hh]) for hh in range(NH)},sig_heads=sig_heads,heads_note=heads_note,
        cross_round_drift=drift,mde_d=mde_d,drop_mean_none=float(defs['none']['mean']))
    tech_ok=(tech['archive_exact']==tech['archive_total']==390 and tech['repeat_equal'] and tech['sham_max_kl']<=th['sham'])
    verdict=decide(res,tech_ok,th)
    # head table with descriptive layer-0 contribution norms
    hn=None
    if (work/'head0-raw.npz').exists():
        with np.load(work/'head0-raw.npz',allow_pickle=False) as z:
            hn=z['head0_noun'].astype(np.float32)
    matrix=[]
    for hh in range(NH):
        matrix.append(dict(head=hh,drop=float(sth[hh]['mean']),d=sth[hh]['d'],p=sth[hh]['p'],pass_bh=bool(sth[hh]['pass_bh']),
            contrib=float(hn[:,hh].mean()) if hn is not None else None))
    res=dict(all={k:J(v) for k,v in defs.items()},add=J(add),spec_mask=dict(self=J(s1),nonself=J(s2)),spec_any=spec_any,
        heads={str(hh):J(sth[hh]) for hh in range(NH)},sig_heads=sig_heads,heads_note=heads_note,
        cross_round_drift=drift,mde_d=mde_d,drop_mean_none=float(defs['none']['mean']),
        donor=dict(self=float(defs['self']['mean']),nonself=float(defs['nonself']['mean']),none=float(defs['none']['mean'])))
    # mechanism profile (norms, descriptive only)
    mech={}
    mech_path=work/'mech-raw.npz'
    if mech_path.exists():
        with np.load(mech_path,allow_pickle=False) as z:
            U=len(spec['units']['gp'])+len(spec['units']['g5'])
            for nm in z.files:
                arr=z[nm].astype(np.float32)
                mech[nm]=dict(unit_norm=float(np.linalg.norm(arr[:,:U],axis=1).mean()),head_norm=float(np.linalg.norm(arr[:,U:],axis=1).mean()))
    base_info=dict(median_margin=float(np.median(Mb)),median_top_prob=float(np.median(PROB[:,0])),
        colour_rate=float((CAT[:,0]==1).mean()),winner_counts={c:int((win==j).sum()) for j,c in enumerate(spec['colors'])},
        cases=C,objects=F,baseline_floor_note='behavioural floor 0.3333 (three-way random)')
    frames=np.array([q['frame'] for q in qs]);splits=np.array([q['split'] for q in qs])
    dnone=dd('att0-none')
    sub=dict(by_frame={str(f):dict(mean=float(dnone[frames==f].mean()) if (frames==f).any() else None,n=int((frames==f).sum())) for f in (0,1)},
        by_split={sp2:dict(mean=float(dnone[splits==sp2].mean()) if (splits==sp2).any() else None,n=int((splits==sp2).sum())) for sp2 in ('train','validation','test')},
        by_winner={c:dict(mean=float(dnone[win==j].mean()) if (win==j).any() else None,n=int((win==j).sum())) for j,c in enumerate(spec['colors'])})
    conclusion=dict(schema='unaided-colour-c4-donor.conclusion.v1',method=METHOD,rules=RULE,
        technical={k:v for k,v in J(tech).items() if k!='per_packet'},technical_passed=bool(tech_ok),base=base_info,verdict=J(verdict),
        donor=res['all'],additivity=J(add),spec_mask=J(res['spec_mask']),spec_any=spec_any,
        heads=J(res['heads']),sig_heads=sig_heads,heads_note=heads_note,cross_round_drift=drift,mde_d=mde_d,
        head_table=J(matrix),mech_norm=J(mech),subgroups=J(sub),
        power=spec.get('power'),gpu_seconds=tech['seconds'],synthetic=False,
        rules_note='R-MET-49 degenerate guard; R-MET-50 two-sided p with expected sign; R-MET-51 anchors only seed-invariants; R-MTH-29 random-object controls; C3 att-cut1@0 as cross-round anchor (report-level).')
    profile=['# C4 层 0 供体溯源剖面（源掩码 + 40 头单切，OLD 390 题）','',
        '|头|单头跌幅|d|p|BH|层0物名行贡献范数|','','|---|---|---|---|---|---|']
    for r in matrix:
        profile.append(f"|{r['head']}|{r['drop']:.3f}|{r['d']}|{r['p']:.4f}|{r['pass_bh']}|{r['contrib']}|")
    profile+=['','掩码与全局统计：','',
        f"D_none={defs['none']['mean']:.3f} [{defs['none']['lo']:.3f}, {defs['none']['hi']:.3f}] d={defs['none']['d']} p={defs['none']['p']:.4f} pass={defs['none']['pass']}（C3 锚 {C3_ATT0}，drift={drift}）",
        f"D_self={defs['self']['mean']:.3f} d={defs['self']['d']} pass={defs['self']['pass']}；D_nonself={defs['nonself']['mean']:.3f} d={defs['nonself']['d']} pass={defs['nonself']['pass']}",
        f"rnd 对照：self_r {defs['self_r']['mean']:.3f} / nonself_r {defs['nonself_r']['mean']:.3f}",
        f"Δspec self d={s1['d']} BH={s1['pass_bh']}；Δspec nonself d={s2['d']} BH={s2['pass_bh']}",
        f"A_mask={add['mean']:.3f} [{add['lo']:.3f}, {add['hi']:.3f}] p={add['p']:.4f}",
        f"显著头 {heads_note}；MDE d={mde_d}",'',f"判决：{verdict['verdict']}",'']
    (out/'c4-profile.md').write_text('\\n'.join(profile)+'\\n',encoding='utf-8')
    with (out/'case_results.jsonl').open('w',encoding='utf-8',newline='\\n') as stream:
        for i,q in enumerate(qs):
            row=dict(case_id=q['case_id'],noun=q['noun'],frame=q['frame'],split=q['split'],family_id=q['family_id'],expected=q['expected'],
                base=dict(top=int(TOP[i,0]),prob=round(float(PROB[i,0]),5),scores=[round(float(x),4) for x in S[i,0]],winner=spec['colors'][win[i]],rival=spec['colors'][rival[i]]),
                arms={nm:[round(float(KL[i,a]),4),round(float(Mb[i]-Ma[i,a]),3),int(TOP[i,a]),round(float(PROB[i,a]),5),int(S[i,a].argmax())] for a,nm in enumerate(names) if a})
            stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\\n')
'''
s=s[:i0]+new_body+s[i1:]

# ---- selftest ----
i0=s.index('def selftest():')
i1=s.index('def worker():')
new_self='''def selftest():
    spec=provisional_spec();names=arm_names(spec);A=len(names)
    assert A==47 and len(names)==len(set(names))
    specs={a['name']:a for a in arm_specs()}
    assert specs['att0-self']['mode']=='mask' and specs['att0-self']['kind']=='self' and specs['att0-self']['tgt']=='noun'
    assert specs['att0-nonself']['kind']=='nonself' and specs['att0-nonself']['tgt']=='noun'
    assert specs['att0-self-rnd1']['tgt']=='rnd1' and specs['att0-nonself-rnd1']['tgt']=='rnd1'
    assert specs['att0-none']['mode']=='cut' and specs['att0-none']['layers']==[0]
    for hh in range(NH):
        assert specs[f'att0-h{hh}']['mode']=='headcut' and specs[f'att0-h{hh}']['head']==hh
    assert specs['sham@0']['mode']=='none' and specs['base']['mode']=='none'
    u=spec['units'];assert len(u['gp'])==32 and len(u['g5'])==32 and len(u['fold0']['heads'])==8
    qs=lines(FIXED/'questions.jsonl')[:12]
    sp=make_spans(qs)
    for i,q in enumerate(qs):
        cols=[x for x in q['span']];w=len(cols)
        assert sp['noun'][i].sum()==w
        n1=np.flatnonzero(sp['rnd1'][i]);n2=np.flatnonzero(sp['rnd2'][i])
        assert len(n1)==w and len(n2)==w
        assert not (set(n1.tolist())&set(cols)) and not (set(n2.tolist())&set(cols)) and not set(n1.tolist())&set(n2.tolist())
    C=60
    syn=lines(FIXED/'questions.jsonl')[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        rngS=np.random.default_rng(7)
        def setdrop(nm,scale,noise=0.15):
            scores[names.index(nm),:,0]=10-scale*(1+noise*rngS.random(C))
        if scenario=='selfwrite':
            setdrop('att0-self',0.8,0.05);setdrop('att0-none',1.6,0.05)
            setdrop('att0-h3',1.2,0.05);setdrop('att0-h17',0.9,0.05)
        elif scenario=='contextwrite':
            setdrop('att0-nonself',1.5,0.05);setdrop('att0-none',1.6,0.05)
            setdrop('att0-h5',1.0,0.05)
        elif scenario=='spread':
            setdrop('att0-self',0.9,0.05);setdrop('att0-nonself',0.7,0.05);setdrop('att0-none',1.5,0.05)
            for hh in range(NH): setdrop(f'att0-h{hh}',0.15,0.05)
        elif scenario=='nosignal':
            pass
        else:
            a=names.index('att0-none');scores[a,:,0]=9.0
        tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        KL=np.zeros((A,C),np.float32)
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=np.zeros((A,C),np.int64),
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={x:build(x)['verdict']['verdict'] for x in ('selfwrite','contextwrite','spread','nosignal','degenerate')}
    assert got['selfwrite']=='SELF-WRITE HEADS:{3,17} MASK-SUPER COLOUR-SPECIFIC',got
    assert got['contextwrite'].startswith('CONTEXT-WRITE HEADS:{5} MASK-SUPER COLOUR-SPECIFIC'),got
    assert got['spread'].startswith('MIXED-DONOR HEADS-SPREAD(n=40) MASK-SUB COLOUR-SPECIFIC'),got
    assert got['nosignal']=='NO-LAYER0-ATT-SIGNAL',got
    c4=build('degenerate')
    assert c4['donor']['none']['degenerate'] and c4['donor']['none']['mean']==1.0 and c4['donor']['none']['pass'],c4['donor']['none']
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got),ensure_ascii=False),flush=True)
    return 0


'''
s=s[:i0]+new_self+s[i1:]

open(p,'w',encoding='utf-8').write(s)
print('PART3_OK',len(s))
