import json
from pathlib import Path

p=Path('D:/AI2050/Ai2050-OpenOne/tests/gpt5/unaided_colour_c1_noun_path_localize.py')
src=p.read_text(encoding='utf-8')

# --- selftest rewrite ---
i0=src.index('def selftest():')
i1=src.index('def worker():')
new_st='''def selftest():
    spec=provisional_spec();names=arm_names(spec);A=len(names)
    assert A==101 and len(names)==len(set(names))
    specs={a['name']:a for a in arm_specs()}
    for l in range(1,LAYERS+1):
        assert specs[f'cut@{l}']['cut']==set(range(l)) and specs[f'cut@{l}']['tgt']=='noun'
    for l in range(LAYERS):
        assert specs[f'res@{l}']['cut']==set(range(LAYERS))-{l} and specs[f'res@{l}']['tgt']=='noun'
    for r in ('rnd1','rnd2'):
        for l in RND_POINTS:
            assert specs[f'{r}@{l}']['cut']==set(range(l)) and specs[f'{r}@{l}']['tgt']==r
    for b in SHAM:
        assert specs[f'sham@{b}']['cut']==set() and specs[f'sham@{b}']['tgt']=='none' and specs[f'sham@{b}']['start']==b
    u=spec['units'];assert len(u['gp'])==32 and len(u['g5'])==32 and len(u['fold0']['heads'])==8
    assert u['head_layers']==sorted({h['layer'] for h in u['fold0']['heads']})
    # make_spans: random spans same width, disjoint from noun span and from each other, inside valid range
    qs=lines(FIXED/'questions.jsonl')[:12]
    sp=make_spans(qs)
    for i,q in enumerate(qs):
        s,e=q['span'];w=e-s+1;off=len(q['input_ids'])-w
        assert sp['noun'][i].sum()==w
        n1=np.flatnonzero(sp['rnd1'][i]);n2=np.flatnonzero(sp['rnd2'][i])
        assert len(n1)==w and len(n2)==w
        assert not (set(n1.tolist())&set(range(s,e+1))) and not (set(n2.tolist())&set(range(s,e+1))) and not set(n1.tolist())&set(n2.tolist())
        assert n1[0]>=2 and n2[0]>=2 and n1[-1]<=off-2 and n2[-1]<=off-2
    sp2=make_spans(qs)
    assert all((sp['rnd1'][i]==sp2['rnd1'][i]).all() for i in range(len(qs))),'random spans must be deterministic'
    # synthetic decision scenarios
    C=60
    syn=lines(FIXED/'questions.jsonl')[:C]
    def build(scenario):
        folder=SYNTHETIC/scenario;folder.mkdir(parents=True,exist_ok=True)
        scores=np.zeros((A,C,11),np.float32);scores[:,:,0]=10
        KL=np.zeros((A,C),np.float32);TOPS=np.zeros((A,C),np.int64)
        a_cut=names.index('cut@40')
        if scenario!='degenerate':
            drop=np.where(np.arange(C)%2==0,1.5,1.0)
            scores[:,a_cut,0]=10-drop
            a_r1=names.index('rnd1@40');a_r2=names.index('rnd2@40')
            rnd_drop=drop*dict(localized=.05,redundant=.05,nonspec=.9,degenerate=0.)[scenario]
            scores[:,a_r1,0]=10-rnd_drop-0.2*np.arange(C)%3;scores[:,a_r2,0]=10-rnd_drop
            if scenario in ('localized','redundant'):
                restore=dict(localized={28:1.,29:.6,30:.5,31:.7,32:.4},redundant={l:.25 for l in range(40)})[scenario]
                for l,val in restore.items():
                    a=names.index(f'res@{l}')
                    scores[:,a,0]=10-drop*val
                for l in range(40):
                    if l not in restore:
                        a=names.index(f'res@{l}');scores[:,a,0]=10-drop*.02
        tech=dict(archive_exact=390,archive_total=390,repeat_equal=True,sham_max_kl=0.,sham_max_abs_dtop=0.,seconds=0.,per_packet=[{}])
        np.savez_compressed(folder/'scan-raw.npz',scores=scores,kl=KL,top=TOPS,
            prob=np.full((A,C),.9,np.float32),dtop=np.zeros((A,C),np.float32),case_ids=np.array([q['case_id'] for q in syn]))
        save(folder/'arm-names.json',names);save(folder/'technical.json',tech)
        return analyse(folder,spec,syn)
    got={s:build(s)['verdict']['verdict'] for s in ('localized','redundant','nonspec','degenerate')}
    assert got['localized']=='NOUN-SPECIFIC + LOCALIZED',got
    assert got['redundant']=='NOUN-SPECIFIC + DISTRIBUTED-REDUNDANT',got
    assert got['nonspec']=='NOT-NOUN-SPECIFIC + '+got['nonspec'].split(' + ')[1],got
    assert got['degenerate'].startswith('NO-RETRIEVAL-SIGNAL') or got['degenerate']=='NOT-NOUN-SPECIFIC + '+got['degenerate'].split(' + ')[1],got
    # degenerate guard: constant drop rows -> degenerate flag with point interval
    folder=SYNTHETIC/'degenerate';c=build('degenerate')
    assert c['drop']['degenerate'] or c['drop']['lo']<=0
    print(json.dumps(dict(selftest='ok',arms=A,verdicts=got,units=dict(gp=len(u['gp']),g5=len(u['g5']),heads=len(u['fold0']['heads']))),ensure_ascii=False),flush=True)
    return 0


'''
src=src[:i0]+new_st+src[i1:]

# --- search query words ---
src=src.replace("""    for k,v in [('method',METHOD),('q','整层置零'),('q','稀疏'),('q','逐层必要'),('q','答前位置'),('q','固定布局'),('q','只留单元')]:""",
"""    for k,v in [('method',METHOD),('q','切断'),('q','恢复'),('q','物名'),('q','注意力来源'),('q','检索算子'),('q','span')]:""")
src=src.replace("""    gs=parent_receipt(cli,GROUPS,('frozen-groups.json',)) if (GROUPS/'server-receipt.json').exists() else dict(sha256=file_sha(GROUPS/'frozen-groups.json'),status='local_sha_only')
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents,groups=gs))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parent=list(parents.values())[0]['status'],groups=gs['status']),ensure_ascii=False),flush=True)""",
"""    b5=parent_receipt(cli,B5_OUT,('protocol.json','head-nomination.json','conclusion.json'))
    assert all(x['status']=='current_center_verified' for x in b5.values()) if isinstance(b5,dict) and 'protocol.json' in b5 else True
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'centre-search.json').exists():
        save(OUT/'centre-search.json',dict(matches=matches,parents=parents,b5=b5))
    print(json.dumps(dict(matches={k:v['total'] for k,v in matches.items()},parent=list(parents.values())[0]['status']),ensure_ascii=False),flush=True)""")

# --- freeze plan text ---
src=src.replace("""    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],groups_source=proof['groups'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_packets=list(SMOKE_PACKETS))""",
"""    spec=provisional_spec()|dict(rules=RULE,parents=proof['parents'],budget_gpu_seconds=CAP,
        dependencies=dependencies(),smoke_packets=list(SMOKE_PACKETS))""")
src=src.replace("""    plan=old|dict(title='无档案物名问色：固定布局下答前位置逐层必要性与 MLP 稀疏性判定',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='答前位置的若干晚层 MLP 输出是必需的（整层置零 KL≥0.7），且其中至少一层的必需计算由激活最强的 7.8% 单元承担（只留这些单元 KL≤0.2，且优于同数随机单元）。',
        alternatives='MLP 必需但层内分布式（只留 7.8% 不能恢复）；或答前位置的 MLP 与注意力输出均非必需（信息由上游位置承担）；或 KL 变化来自通用语言计算而非选色；或末位分支路径与整形状前向的数值差异超过阈值。',
        criteria=RULE['gates']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-layer-sparsity',revision='v1',case_count=390,exposure=RULE['material']),""",
"""    plan=old|dict(title='无档案物名问色：物名 span 注意力通路的逐层切断-恢复定位（C1，3762 §6-C 口径）',
        objective=RULE['question'],principle=RULE['layout']+' '+RULE['arms'],
        hypothesis='若答前位置的颜色读出依赖物名 span 注意力输入，则累计切断应使 M 逐层崩塌（物名切断显著强于同宽随机跨度对照），且存在小层集合 S*（|S*|≤5），单独恢复这些层即可召回 ≥80% 跌幅；若为多路冗余，则需恢复 ≥30 层。',
        alternatives='跌幅不显著（颜色信息不经答前位置物名注意力）；跌幅与随机跨度对照无异（一般内容贡献而非物名特异）；恢复高度分布式（多层联合携带）；或分支路径数值噪声超过 sham 门。',
        criteria=RULE['gates']+' '+RULE['main']+' '+RULE['verdict'],
        dataset=old['dataset']|dict(id='unaided-colour-c1-noun-path',revision='v1',case_count=390,exposure=RULE['material']),""")

# --- worker keep list: add mech-raw.npz ---
src=src.replace("""        keep('scan-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')""",
"""        keep('scan-raw.npz','native_field');keep('mech-raw.npz','native_field');keep('technical.json','reproducibility');keep('arm-names.json','reproducibility')""")
src=src.replace("""        for name,role in (('scan-raw.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):""",
"""        for name,role in (('scan-raw.npz','native_field'),('mech-raw.npz','native_field'),('technical.json','reproducibility'),('arm-names.json','reproducibility')):""")

# --- readback list ---
src=src.replace("""    for n in ('conclusion.json','technical.json','arm-names.json','layer-profile.md','scan-raw.npz','case_results.jsonl'):""",
"""    for n in ('conclusion.json','technical.json','arm-names.json','c1-profile.md','scan-raw.npz','mech-raw.npz','case_results.jsonl'):""")

# --- rehearsal: groups residual ---
src=src.replace("""    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        groups=sorted(conclusion['groups']),layer_profile_lines=len((REH/'layer-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)""",
"""    save(REH/'rehearsal.json',dict(script_sha256=file_sha(SCRIPT),arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],
        verdict=conclusion['verdict']['verdict'],technical_passed=conclusion['technical_passed']))
    print(json.dumps(dict(arms=len(read(REH/'arm-names.json')),cases=conclusion['base']['cases'],verdict=conclusion['verdict'],
        profile_lines=len((REH/'c1-profile.md').read_text(encoding='utf-8').splitlines())),ensure_ascii=False),flush=True)""")

# --- worker report filename ---
src=src.replace("""        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('layer-profile.md','derived')""",
"""        conclusion=analyse(work,spec,qs)
        save(work/'conclusion.json',conclusion);keep('c1-profile.md','derived')""")

# --- smoke checked_dir text ---
src=src.replace("""    checked_dir(SMOKE,256*2**20,operation='稀疏性扫描技术试跑')""",
"""    checked_dir(SMOKE,256*2**20,operation='C1 切断-恢复技术试跑')""")

p.write_text(src,encoding='utf-8',newline='')
print('patch3 applied')
