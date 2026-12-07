def rehearsal_rows():
    allp=packets(materials())
    return [q for s,ix in SMOKE.items() for p in [[x for x in allp if x['stratum']==s][i] for i in ix] for q in p['rows']]


def acquire(rehearsal=False):
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import progress
    if rehearsal:
        allp=packets(materials());packs=[]
        for s,ix in SMOKE.items():
            sel=[p for p in allp if p['stratum']==s]
            packs+=[sel[i] for i in ix]
        qs=[q for p in packs for q in p['rows']];dest=REH;dest.mkdir(parents=True,exist_ok=True);spec=provisional_spec(qs)
    else:
        qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=lines(qp);spec=read(qp.parent/'protocol.json')['analysis']['selection']
        assert spec['expected_cases']==len(qs) and all(len(q['input_ids'])<=WIDTH for q in qs)
        assert spec['halves_new']=={s:split_halves([q for q in qs if q['stratum']==s],f'{METHOD}|{s}') for s in ('newobj','newphrase')}
        packs=packets(qs);dest=Path(os.environ['AI2050_TEST_WORK_DIR'])
    nom=p2.nomination();choices=spec['choices'];archived={r['case_id']:r for r in lines(FIXED/'case_results.jsonl')}
    oldrows=int(sum(p['real'] for p in packs if p['stratum']=='old'))
    start=monotonic();info1=[];info2=[];classes=[]
    print(f'Loading BF16 engine; {len(packs)} packets; rehearsal={rehearsal}; {CAP}s budget',flush=True)
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(),t.no_grad():
        model=bounded_engine(Engine)()
        try:
            sums=np.zeros((len(U_LAYERS),12,6,NEURONS),np.float32);cnt=np.zeros((12,6),np.int64);rsums=np.zeros((len(R_LAYERS),12,6,D),np.float32)
            A=np.zeros((2,6,len(SETS),NSRC));E=np.zeros_like(A)
            for index,packet in enumerate(packs):
                out=record(model,packet,spec,choices,archived,index==len(packs)-1)
                info=out['info']|dict(stage=1,packet=index,stratum=packet['stratum'])
                info1.append(info);classes.append(out['classes']);sums+=out['sums'];cnt+=out['cnt'];rsums+=out['rsums'];A+=out['A'];E+=out['E']
                print(json.dumps(info,ensure_ascii=False),flush=True)
                progress('record',index+1,len(packs),start,model)
            M=np.zeros((len(U_LAYERS),12,6,NEURONS),np.float32);Rm=np.zeros((len(R_LAYERS),12,6,D),np.float32)
            for g in range(6):
                for c_ in range(11):
                    if cnt[c_,g]>0:
                        M[:,c_,g]=sums[:,c_,g]/cnt[c_,g];Rm[:,c_,g]=rsums[:,c_,g]/cnt[c_,g]
                M[:,11,g]=sums[:,:11,g].sum(1)/max(int(cnt[:,g].sum()),1);Rm[:,11,g]=rsums[:,:11,g].sum(1)/max(int(cnt[:,g].sum()),1)
            arch=archived_donors();li=[arch['layers'].index(x) for x in U_LAYERS]
            donor_equal=bool(np.array_equal(M[:,:,0:2],arch['means'][li][:,:,0:2]))
            heads=nominate_heads(A,E,spec,nom)
            print(json.dumps(dict(donor_means_equal_archived=donor_equal,heads={f:[(h['layer'],h['head'],h['aligned']) for h in heads[f]['heads']] for f in ('0','1')}),ensure_ascii=False),flush=True)
            np.savez_compressed(dest/'source-energy.npz',aligned=A,total=E,nsrc=NSRC,head0=HEAD0,sets=np.array([f'{f}:{g}' for f,g in SETS]))
            save(dest/'head-nomination.json',heads)
            np.savez_compressed(dest/'donor-means.npz',means=M,counts=cnt,residual=Rm,colors=np.array(COLORS),layers=np.array(U_LAYERS),residual_layers=np.array(R_LAYERS))
            np.savez_compressed(dest/'record-raw.npz',classes=np.concatenate(classes,0),counts=cnt,case_ids=np.array([q['case_id'] for q in qs]))
            coll={};names=None;done=0
            for index,packet in enumerate(packs):
                tick=monotonic();out=swap(model,packet,spec,choices,archived,nom,M,Rm,heads,classes[index],index==len(packs)-1)
                info=out['info']|dict(stage=2,packet=index,stratum=packet['stratum'],seconds=round(monotonic()-tick,2),
                    cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),ms_per_pass=round(1000*(monotonic()-tick)/max(1,out['info']['passes']),2))
                info2.append(info);print(json.dumps(info,ensure_ascii=False),flush=True)
                assert names is None or names==out['names']
                names=out['names'];done+=out['scores'].shape[1]
                for key in ('scores','top','prob','kl','dtop'):
                    coll.setdefault(key,[]).append(out[key])
                if not rehearsal:
                    np.savez(dest/'scan-partial.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs[:done]]))
                progress('swap',index+1,len(packs),start,model)
            np.savez_compressed(dest/'scan-raw.npz',**{k:np.concatenate(v,1) for k,v in coll.items()},case_ids=np.array([q['case_id'] for q in qs]))
            save(dest/'arm-names.json',names)
        finally:
            model.close()
    r1=[x for x in info1 if 'repeat_equal' in x];r2=[x for x in info2 if 'repeat_equal' in x]
    summary=dict(packets=len(packs),rows=len(qs),old_rows=oldrows,seconds=round(monotonic()-start,1),stage1_seconds=round(sum(x['seconds'] for x in info1),1),
        stage2_seconds=round(sum(x['seconds'] for x in info2),1),archive_exact=sum(x['archive_exact'] for x in info1),archive_total=sum(x['archive_total'] for x in info1),
        swap_archive_exact=sum(x['archive_exact'] for x in info2),swap_archive_total=sum(x['archive_total'] for x in info2),
        repeat_equal=bool(r1 and r2) and all(x['repeat_equal'] for x in r1+r2),repeat_max_abs=max([x['repeat_max_abs'] for x in r1+r2] or [0.]),
        sham_max_kl=max(x['sham_max_kl'] for x in info2),sham_max_abs_dtop=max(x['sham_max_abs_dtop'] for x in info2),
        self_units_equal=all(x['self_units_equal'] for x in info1),self_full_equal=all(x['self_full_equal'] for x in info1),self_max_abs=max(x['self_max_abs'] for x in info1),
        path_vs_base_max_abs=max(x['path_vs_base_max_abs'] for x in info1),closure_gate=max(x['closure_gate'] for x in info1),closure_up=max(x['closure_up'] for x in info1),
        closure_act=max(x['closure_act'] for x in info1),pc_e_untouched_equal=all(x['pc_e_untouched_equal'] for x in info2),pc_e_kappa_pos_min=min(x['pc_e_kappa_pos'] for x in info2),
        donor_means_equal_archived=donor_equal,cuda_max_gb=round(t.cuda.max_memory_allocated()/2**30,3),passes=sum(x['passes'] for x in info2),
        ms_per_pass=round(float(np.mean([x['ms_per_pass'] for x in info2])),2),arms=len(names)-1,per_packet=J(info1+info2))
    save(dest/'technical.json',summary)
    print(json.dumps({k:v for k,v in J(summary).items() if k!='per_packet'},ensure_ascii=False),flush=True)


def rehearsal():
    """Full record-and-swap path on six packets: donors, head nomination, every arm, analysis."""
    REH.mkdir(parents=True,exist_ok=True)
    for stale in ('conclusion.json','technical.json','confirm-profile.md','rehearsal.json'):
        if (REH/stale).exists():
            (REH/stale).rename(REH/f'stale-{monotonic_ns()}-{stale}')
    subprocess.run([sys.executable,'-B','-u','-X','utf8',str(SCRIPT),'acquire','--rehearsal'],timeout=CAP,check=True)
    qs=rehearsal_rows();conclusion=analyse(REH,provisional_spec(qs),qs);tec=conclusion['technical']
    basic=bool(tec['archive_exact']==tec['archive_total'] and tec['swap_archive_exact']==tec['swap_archive_total'] and tec['repeat_equal'] and tec['sham_max_kl']<=TH['sham']
        and tec['self_units_equal'] and tec['self_full_equal'] and tec['pc_e_untouched_equal'] and max(tec['closure_gate'],tec['closure_up'])<=TH['closure'])
    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json'))-1,cases=conclusion['technical']['rows'],basic_gates_passed=basic,
        pc_e=conclusion['positive_control_endpoint'],valid=conclusion['donor_validity'],verdict=conclusion['verdict']['verdict']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json'))-1,cases=conclusion['technical']['rows'],basic_gates_passed=basic,pc_e=conclusion['positive_control_endpoint'],
        valid=conclusion['donor_validity'],verdict=conclusion['verdict'],seconds=read(REH/'technical.json')['seconds']),ensure_ascii=False),flush=True)
    return 0


def selftest():
    import torch as t
    qs=materials();spec=provisional_spec(qs);heads=fake_heads();names=arm_names(heads);U=set(spec['U'])
    assert len(qs)==1096 and sum(q['stratum']=='old' for q in qs)==390 and sum(q['stratum']=='newobj' for q in qs)==356 and sum(q['stratum']=='newphrase' for q in qs)==350
    assert sum(q['stratum']=='newobj' and q['noun_new'] for q in qs)==262 and all(len(q['input_ids'])<=WIDTH for q in qs)
    packs=packets(qs);old=[q for q in qs if q['stratum']=='old']
    assert sum(p['real'] for p in packs)==1096 and [p['rows'] for p in packs if p['stratum']=='old']==[p['rows'] for p in b.prev.packets(old)]
    for s in ('newobj','newphrase'):
        h=spec['halves_new'][s];na=list(h.values()).count('A')
        assert abs(na-(len(h)-na))<=1 and len(h)==len({q['obj'] for q in qs if q['stratum']==s})
    for f in ('0','1'):
        for x in U_LAYERS:
            for k in ('groups','matched','always'):
                assert {u for s in spec['units'][f][str(x)][k].values() for u in s}<=U
    for f,g in SETS:
        Q=np.array(spec['basis'][g][f]['Q'])
        assert Q.shape[0]==32 and 1<=Q.shape[1]<=10 and np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-9) and len(spec['basis'][g][f]['units'])==32
    assert len(names)==len(set(names)) and len(names)==1+342+24+108+36+16+4+1
    for nm,st,k,par in arm_specs(heads):
        assert st in range(LAYERS) and (k!='units' or par['layer']==st)
    a=t.arange(10,dtype=t.float32).reshape(2,5);held=t.tensor([True,False])
    r=apply_rep(a,('units',t.tensor([1,3]),t.zeros(2,2),held))
    assert t.equal(r[1],a[1]) and r[0,1]==0 and a[0,1]!=0
    assert pof(None)==1. and pof(0.0)==0.0 and bh([0.0,0.9,0.9,0.9],.05)==[True,False,False,False] and d_power(.2,131)['power']<.8 and d_power(.2,175)['ok']
    ch=spec['choices'];ci=colour_index(np.array([[ch[9][0],7],[ch[4][-1],0]],dtype=np.int64),ch)
    assert ci[0,0]==9 and ci[1,0]==4 and ci[0,1]==-1
    # decision table
    def Rfix(p4,pc,validv,tech=True,pce=True,headw=(),power=True):
        prim={f'{s}:{g}':dict(pass_=f'{s}:{g}' in p4) for s in STRATA for g in GT}
        for k in prim:
            prim[k]['pass']=prim[k].pop('pass_')
        per={f'{s}:{g}':{'T-S':(f'old:{g}' in p4)} for s in STRATA for g in GT}
        return dict(tech_ok=tech,pc_e_ok=pce,valid=dict(old=validv[0],newobj=validv[1],newphrase=validv[2]),primary=prim,persistent=per,power_ok=power,
            heads={s:{'T-H2':s in headw} for s in STRATA})
    allk=[f'{s}:{g}' for s in STRATA for g in GT]
    d1=decide(Rfix(allk,0,(True,True,True),headw=('old',)),True);assert d1['verdict']=='SINGLE-LAYER-CONFIRMED + HEAD-WRITER' and d1['passed_primary']==6 and not d1['exclude_head_set']
    d2=decide(Rfix([k for k in allk if k.startswith('old')],0,(True,True,True)),True);assert d2['coefficient']=='SINGLE-LAYER-PARTIAL' and d2['head']=='NO-HEAD-WRITER' and d2['exclude_head_set']
    d3=decide(Rfix([k for k in allk if not k.startswith('old')],0,(True,True,True)),True);assert d3['coefficient']=='SINGLE-LAYER-NULL / NOT-REPLICATED' and d3['exclude_single_layer']
    r4=Rfix([],0,(True,True,True))
    for g in GT:
        r4['persistent'][f'old:{g}']['T-S']=True
    d4=decide(r4,0,(True,True,True));assert d4['coefficient']=='SINGLE-LAYER-NULL / MULTI-LAYER-ONLY'
    d5=decide(Rfix(allk,0,(True,False,True)),True);assert d5['coefficient']=='SINGLE-LAYER-PARTIAL' and d5['valid_strata']==['old','newphrase']
    d6=decide(Rfix(allk,0,(True,True,True),tech=False),True);assert d6['verdict'].startswith('TECH-FAIL（技术门）')
    d7=decide(Rfix(allk,0,(True,True,True),pce=False),True);assert d7['verdict']=='TECH-FAIL（正对照·终点）'
    d8=decide(Rfix(allk,0,(False,True,True)),True);assert d8['verdict']=='TECH-FAIL（正对照·供体）'
    d9=decide(Rfix([],0,(True,True,True),power=False),True);assert d9['head']=='POWER-INSUFFICIENT' and not d9['exclude_head_set']
    assert decide(Rfix(allk,0,(True,True,True)),False)['verdict'].startswith('技术门')
    # head nomination with a planted maximum (only frame-0 rows of the nomination half count)
    A=np.zeros((2,6,4,NSRC));E=np.zeros_like(A);E[0,:,0]=1.
    A[0,0,0,HEAD0+20*H+7]=5.;A[0,0,0,HEAD0+22*H+3]=2.;A[1,0,0,HEAD0+31*H+1]=9.
    nom=p2.nomination();hn=nominate_heads(A,E,spec,nom)
    assert [(h['layer'],h['head']) for h in hn['0']['heads'][:2]]==[(20,7),(22,3)] and hn['1']['heads'][0]['aligned']==0.
    assert all(len(m)==TOPH and len({(x['layer'],x['head']) for x in ms})==TOPH and not {(x['layer'],x['head']) for x in ms}&{(20,7),(22,3)} for ms in hn['0']['matched'])
    # planted single-layer effect on the new-object stratum, encoded with real colour token ids
    rng=np.random.default_rng(0);C=60;A_=len(names)
    qs2=[dict(case_id=f'c{i}',obj=f'o{str(i//2)}',stratum='newobj',noun_new=True,family_id=f'o{str(i//2)}',noun='x',frame=i%2,expected=COLORS[i%11]) for i in range(C)]
    TOP=rng.choice(np.array(sorted(set(sum(ch,[])))),size=(C,A_))
    for i in range(C):
        for a,nm in enumerate(names):
            TOP[i,a]=ch[int(fam[i][1:])%11][0]
    classes=np.stack([rng.permutation(11)[:3] for i in range(C)])
    for f in ('0','1'):
        TOP[:,names.index(f'sw1:rival:34:gp:{f}:newobj')]=np.array([ch[c[1]][0] for c in classes])
        TOP[:,names.index(f'sw1:third:34:gp:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
        TOP[:,names.index(f'sw1:rival:34:gp0:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
        TOP[:,names.index(f'sw1:third:34:gp0:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
        for d in (1,2):
            TOP[:,names.index(f'sw1:rival:34:gp{d}:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
            TOP[:,names.index(f'sw1:third:34:gp{d}:{f}:newobj')]=np.array([ch[c[2]][0] for c in classes])
    TC=colour_index(TOP,ch);CW=(TC>=0).astype(float);CC=((TC>=0)&(TC!=TC[:,[0]])).astype(float);DM=np.zeros((C,A_));KL=np.zeros((C,A_))
    for s in ('newobj','newphrase'):
        spec['halves_new'][s]={q['obj']:('A' if int(q['obj'][1:])%2 else 'B') for q in qs2}
    spec2=dict(spec,halves_old={q['obj']:'A' for q in qs2})
    mt=meta(spec2,qs2);assert (mt['stratum']==1).all() and (mt['old']==-1).all()
    counts=np.full((12,6),10)
    ctx=make_ctx('newobj',spec2,mt,qs2,nom,names,counts,rng,classes[:,0],classes[:,1],classes[:,2],TC,CW,CC,DM,KL)
    r=swap_test(ctx,lambda c,f:f'sw1:{c}:34:gp:{f}:newobj')
    assert r['n']==C and r['D1']['d'] is not None and r['D1']['d']>0.5 and r['D1']['lo']>0 and r['rate']['rr']==1. and r['rate']['tr']==0.
    p0=swap_test(ctx,lambda c,f:f'sw1:{c}:34:gp0:{f}:newobj')
    assert p0['D1']['d'] is not None and abs(p0['D1']['d'])<1e-9
    ok=r['_ok'];d1=r['_rr']-r['_tr']
    rm=[swap_test(ctx,lambda c,f,d=d:f'sw1:{c}:34:gp{d}:{f}:newobj') for d in range(DRAWS)]
    sm=ctx['eff'](np.where(ok,d1-np.mean([x['_rr']-x['_tr'] for x in rm],0),0.),ok)
    assert sm['d'] is not None and sm['d']>0.5 and pass_d(sm,TH,True) and not pass_d(p0['D1'],TH,True)
    # donor-group routing: rows in half B receive from group A donors of their own material
    assert ctx['dg'].min()>=2 and ctx['dg'].max()<=4 and ctx['rg'].min()>=2
    h=head_test(ctx,lambda f:f'head:rem:{f}',[lambda f,d=d:f'head:remc{d}:{f}' for d in range(DRAWS)])
    assert h['effect']['mean']==0. and h['dm_med_g']==0.
    g=group_test(ctx,'res',39);assert g['D1']['d'] is not None and abs(g['D1']['mean'])<1e-9 and g['n']==C
    print(json.dumps(dict(selftest='ok',arms=len(names),packets=len(packs),power=spec['power'],planted=r['D1'],sm=sm,basis={f+'_'+g:len(spec['basis'][g][f]['Q'][0]) for f,g in SETS}),ensure_ascii=False),flush=True)


def dependencies():
    names=['tests/gpt5/unaided_colour_coefficient_confirm.py','tests/gpt5/unaided_colour_unit_parameter_swap.py','tests/gpt5/unaided_colour_strong_unit_community.py',
           'tests/gpt5/unaided_colour_layer_sparsity.py','tests/gpt5/real_object_color_atlas.py','tests/glm5/kv_bf_q14.py','tests/gpt5/c022_bounded_bf16_reader.py',
           'tests/gpt5/unaided_colour_batch_layout.py','tests/gpt5/result/routine-work/run-a14e8pwn/protocol.json','tests/gpt5/result/routine-work/run-a14e8pwn/questions.jsonl',
           'tests/gpt5/result/routine-work/run-a14e8pwn/case_results.jsonl','tests/gpt5/result/real_object_color_atlas_v1/plan.json',
           'tests/gpt5/result/unaided_colour_identity_controls_v1/questions.jsonl','tests/gpt5/result/unaided_name_colour_memory_v1/questions.jsonl',
           'tests/gpt5/result/unaided_colour_strong_unit_community_v1/nomination.json','tests/gpt5/result/unaided_colour_strong_unit_community_v1/protocol.json',
           'tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/protocol.json','tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/donor-means.npz',
           'tests/gpt5/result/unaided_colour_unit_parameter_swap_v2/conclusion.json','research/gpt5/docs/COLOUR_B3_COEFFICIENT_CONFIRM_PREREG_v1.md']
    return {n:file_sha(REPO/n) for n in names}


def client():
    cli=Client(CENTER,token_file=TOKEN_FILE);assert_closed(Center(CENTER,TOKEN_FILE))
    return cli


def search():
    cli=client();matches={}
    for k,v in [('method',METHOD),('q','单层系数'),('q','正对照'),('q','系数来源'),('q','头置零'),('q','残差交换'),('q','确认轮')]:
        data=cli.request('/runs?'+urlencode({k:v,'limit':100}))
        matches[v]=dict(total=data['total'],runs=[[r['id'],r['plan']['title']] for r in data['items']])
    parents={FIXED.name:parent_receipt(cli,FIXED,('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json'))}
    assert all(x['status']=='current_center_verified' for x in parents.values())
    for tag,folder in (('B step',Path(read(B_OUT/'run-location.json')['record'])),('B2 step',Path(read(B2_OUT/'run-location.json')['record']))):
        try:
            parents[tag+' '+folder.name]=parent_receipt(cli,folder,('protocol.json',))
        except Exception as e:  # noqa: BLE001
            parents[tag+' '+folder.name]=dict(sha256=file_sha(folder/'protocol.json'),status='local_sha_only',error=type(e).__name__)
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parents={k:v['status'] for k,v in parents.items()}),ensure_ascii=False),flush=True)


def freeze():
    assert not (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');old=read(B2_OUT/'protocol.json');acq=old['acquisition']
    qs=materials()
    with (OUT/'questions.jsonl').open('w',encoding='utf-8',newline=NL) as stream:
        for q in qs:
            stream.write(json.dumps(q,ensure_ascii=False,separators=(',',':'))+NL)
    qs=lines(OUT/'questions.jsonl');sha=file_sha(OUT/'questions.jsonl')
    assert len(qs)==1096 and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256'] and len({q['case_id'] for q in qs})==1096
    assert all(len(q['input_ids'])<=WIDTH for q in qs)
    assert [q for q in qs if q['stratum']=='old']==lines(FIXED/'questions.jsonl') or file_sha(FIXED/'questions.jsonl')!=sha
    code=file_sha(SCRIPT);reh=read(REH/'rehearsal.json')
    assert reh['script_sha256']==code and reh['basic_gates_passed'],'record-mode rehearsal must pass its basic gates on the current script'
    spec=provisional_spec(qs);spec['dependencies']=dependencies();spec['smoke_packets']={k:list(v) for k,v in SMOKE.items()};spec['packet_count']=len(packets(qs))
    assert spec['halves_old']==read(B2_OUT/'protocol.json')['analysis']['selection']['halves']
    plan=old|dict(title='无档案物名问色：单层系数交换确认轮（有根据的正对照、新物体与新问法、B34 G+ 系数来源）',
        objective=RULE['question'],principle=RULE['correction']+' '+RULE['arms']+' '+RULE['positive']+' '+RULE['sources']+' '+RULE['heads'],
        hypothesis='B2 的交换臂自起始层持续替换到 B39。若 B34 这一层的 G+/G5 激活确实随颜色变且被下游读取，则只在 B34 做的单层交换应在 OLD、新物体、新问法三个层位上过 T-S 与 T-SM；若效应只来自持续强制，则单层不过而持续臂过。',
        alternatives='效应来自 B35–B39 被持续强制写入 rival 剖面（单层不过）；类平均供体在新问法或新物体上不成立（res@B39 不过）；线性注入不能翻转首 token（终点或编码有误）；对齐能量最高的头不是因果写入者（头检验不过）。',
        criteria=RULE['gates']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-coefficient-confirm',revision='v1',case_count=1096,exposure=RULE['material'],questions_file_sha256=sha,content_sha256=sha),
        acquisition=acq|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=code,code_sha256=code,questions_file_sha256=sha,
            generation=dict(script_args=['worker'],batch=BATCH,width=WIDTH,greedy_steps=1),
            capture=dict(layers=list(range(LAYERS)),readouts=['answer'],boundary=RULE['arms']+' '+RULE['sources'])),
        analysis=dict(method_version=METHOD,selection=spec,scoring_sha256=digest(RULE),code_sha256=code,
            required_artifact_roles=['case_results','questions','results','native_field','log','script','reproducibility','protocol']),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print(json.dumps(dict(frozen=1096,scoring_sha256=digest(RULE)[:16],power=spec['power'],plan_sha=digest(plan)[:16]),ensure_ascii=False),flush=True)


def launch():
    assert not (OUT/'run-location.json').exists() and (OUT/'protocol.json').exists()
    proof=read(OUT/'centre-search.json');cli=client()
    assert proof['matches'][METHOD]['total']==0 and not [k for k in cli.request('/runs?method='+METHOD+'&limit=40')['items'] if k['state']!='failed'],\
        'a non-failed run under this method already exists'
    plan=read(OUT/'protocol.json');acq=plan['acquisition'];spec=plan['analysis']['selection']
    assert snapshot(MDL)==acq['model_snapshot'] and file_sha(MDL/'tokenizer.json')==acq['tokenizer_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items()),'a dependency changed after freeze'
    assert file_sha(OUT/'questions.jsonl')==plan['dataset']['questions_file_sha256'] and file_sha(SCRIPT)==plan['entrypoint_sha256']
    st=read(REH/'technical.json');rh=read(REH/'rehearsal.json')
    assert rh['script_sha256']==file_sha(SCRIPT) and rh['basic_gates_passed'],'record-mode rehearsal must pass on the current script'
    load=st['seconds']-st['stage1_seconds']-st['stage2_seconds'];n_smoke=sum(len(v) for v in SMOKE.values())
    projected=load+(st['stage1_seconds']+st['stage2_seconds'])/n_smoke*spec['packet_count']
    assert projected<CAP*.5,f'projected run time {projected:.0f} s exceeds half the cap'
    plan['acquisition']=acq|dict(environment_sha256=digest(runtime_identity()))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=1.0,
        archive_decision='new_acquisition',archive_source_run_id='',
        archive_reason='Phase 3768 预注册的确认轮：复核发现 B2（3767）的交换臂自起始层持续替换到 B39、不是单层交换，其对 B34 的读数混合了本层与后续层被强制两个因素。本轮以单层交换为主检验，并把 B2 的持续做法作为复现对照；另设两个有根据的正对照（末位线性注入验终点、B39 输入残差类平均交换验供体构造），并把材料扩到新物体（photo 切分 356 行）与新问法（对话模板 350 行）。同时对 B34 G+ 激活做来源分解，并把对齐能量前 8 的注意力头在答前位置置零做交叉拟合检验。中心无同口径运行。排练模式已在 6 个包（OLD 36 题 + 两个新层位各 12 题）上走过完整路径，其输出只用于技术门与时长推算，未据此改动任何阈值。',
        center=CENTER,token_file=TOKEN_FILE,model_snapshot=acq['model_snapshot'],tokenizer_sha256=acq['tokenizer_sha256'],seed=acq['seed'],script_args=['worker'])
    def registered(reg,folder):
        save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)


def worker():
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    plan=read(qp.parent/'protocol.json');spec=plan['analysis']['selection'];qs=lines(qp)
    assert file_sha(qp)==plan['dataset']['questions_file_sha256'] and file_sha(Path(__file__))==plan['entrypoint_sha256']
    assert all(file_sha(REPO/k)==v for k,v in spec['dependencies'].items())
    declared={}
    def keep(name,role,retention=None):
        assert (name not in declared or declared[name]['role']==role) and name!='case_results.jsonl',name
        declared[name]=dict(path=name,role=role,retention=retention or ('important' if role=='native_field' else 'core'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=list(declared.values())))
    files=[('donor-means.npz','native_field'),('source-energy.npz','native_field'),('record-raw.npz','native_field'),('scan-raw.npz','native_field'),
        ('head-nomination.json','reproducibility'),('technical.json','reproducibility'),('arm-names.json','reproducibility')]
    shutil.copyfile(OUT/'centre-search.json',work/'centre-search.json');keep('centre-search.json','reproducibility')
    start=monotonic()
    try:
        print(f'Starting single serial GPU worker with {CAP} s wall cap.',flush=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,'acquire'],timeout=CAP,check=True)
        elapsed=monotonic()-start
        for name,role in files:
            keep(name,role)
        conclusion=analyse(work,spec,qs);keep('confirm-profile.md','derived')  # case_results.jsonl is declared by the runner
        print(json.dumps(dict(verdict=conclusion['verdict'],gpu_seconds=conclusion['gpu_seconds'],worker_wall_seconds=round(elapsed,2)),ensure_ascii=False),flush=True)
    except Exception as e:
        fail=dict(stage='GPU acquisition or analysis',error=type(e).__name__,detail=str(e),elapsed_seconds=round(monotonic()-start,2))
        for name,role in files:
            if (work/name).is_file():
                keep(name,role)
        prior=read(work/'conclusion.json') if (work/'conclusion.json').exists() else {}
        save(work/'conclusion.json',prior|dict(technical_failure=fail))
        raise


def read_back():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    receipt=read(record/'server-receipt.json')
    assert receipt['run_id']==loc['run_id'] and receipt['readback_verified']
    center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    readback(center,OUT,RUN,receipt)
    for n in ('conclusion.json','technical.json','arm-names.json','head-nomination.json','confirm-profile.md','donor-means.npz','source-energy.npz','record-raw.npz','scan-raw.npz','case_results.jsonl'):
        if (work/n).is_file() and not (OUT/n).exists():
            os.link(work/n,OUT/n)
    print('Downloaded and verified',len(receipt['artifacts']),'objects; source',work,flush=True)


def report():
    loc=read(OUT/'run-location.json');record=Path(loc['record']);work=Path(read(record/'review.json')['scratch'])
    spec=read(record/'protocol.json')['analysis']['selection'];qs=lines(record/'questions.jsonl')
    conclusion=analyse(work,spec,qs)
    print(json.dumps(J(conclusion['verdict']),ensure_ascii=False,indent=1),flush=True)


if __name__=='__main__':
    if sys.argv[1] in ('worker','acquire'):
        worker() if sys.argv[1]=='worker' else acquire('--rehearsal' in sys.argv)
    else:
        sys.exit({'search':search,'freeze':freeze,'launch':launch,'readback':read_back,'selftest':selftest,'report':report,'rehearsal':rehearsal}[sys.argv[1]]())
