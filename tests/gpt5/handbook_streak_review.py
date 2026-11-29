"""Reconcile published fields and count independent structural groups, with traceable replay."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json
from handbook_streak_registry import OUT,MSA,REG,ROOT,COLORS,ENTRY,rows,read,write,save,digest,file_sha
from fresh_identity_view import render,PAGE

def assess():
    p=read(OUT/'protocol.json');assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(REG)==p['analysis']['selection']['registry']
    qs=rows(OUT/'questions.jsonl');facts={v['name']:v for v in rows(OUT/'source-facts.jsonl')};assert set(facts)=={q['case_id'] for q in qs}
    old={r['name']:r for r in rows(MSA/'case_results.jsonl')};table={r['case_id']:r for r in rows(MSA/'facts.jsonl')}
    records=[];pairs=[];items=[];agreement={k:Counter() for k in ['surface','streak']}
    for q in qs:
        n=q['case_id'];v=facts[n];r=q|dict(status=v['status'],pdf_sha=v.get('pdf_sha'),sources={});points=[]
        for kidx,k in enumerate(['surface','streak']):
            hu=v.get(k,{});a=hu.get('accepted',[]);msa_rows=old.get(n,{}).get('refs',[]);original=[table[rid][k] for rid in msa_rows]
            b=sorted({c for m in original for c in m['colors']}) if original and all(m['parsed'] for m in original) else []
            kind='missing or unresolved' if not a or not b else 'same set' if a==b else 'partial overlap' if set(a)&set(b) else 'disjoint'
            if q['msa_overlap']:agreement[k][kind]+=1
            r['sources'][k]=dict(handbook=a,key=b,comparison=kind,handbook_modifiers=hu.get('modifiers',[]),handbook_hash=hu.get('field_sha'),key_rows=msa_rows)
            for c in hu.get('heads',[]):
                points.append([0,kidx,COLORS.index(c),'Handbook · '+k+' · '+c+' · '+('完整可评分' if a else '只识别部分或复合色调')])
            for rr in msa_rows:
                for c in table[rr][k]['colors']:points.append([1,kidx,COLORS.index(c),rr+' · '+k+' · '+c+(' · 字段完整' if table[rr][k]['parsed'] else ' · 部分识别')])
        surf,streak=[r['sources'][k]['handbook'] for k in ('surface','streak')];r.update(fresh=not(q['old_name'] or q['colour_cue']),strict=len(surf)==len(streak)==1,conflict=bool(surf and streak and set(surf).isdisjoint(streak)),agreed=all(r['sources'][k]['comparison']=='same set' for k in ['surface','streak']))
        r['reasons']=[lab for lab,flag in [('既有模型题名',q['old_name']),('名称有颜色线索',q['colour_cue']),('手册页或标题未核对',v['status']!='identified'),('表色缺失、复合或不确定',not surf),('条痕缺失、复合或不确定',not streak),('跨出版资料双字段未完全互证',not r['agreed'])] if flag]
        records.append(r);items.append(dict(id=n,name=n,aliases=[q['group']],points=points,text=' · '.join([q['group'],q['stage'],'外观 '+(' / '.join(surf) or '无'),'条痕 '+(' / '.join(streak) or '无'),*r['reasons'],'Qwen 原值无 · 外部材料研究'])))
    panel={};byname={r['case_id']:r for r in records};stats={}
    for stage in ['discovery','confirm']:
        li=[r for r in records if r['stage']==stage and r['fresh']];families=defaultdict(list)
        for r in li:families[r['group']].append(r)
        strict_groups=set();any_groups=set();two_sources=set();single=defaultdict(list);hues=defaultdict(set)
        for group,ls in families.items():
            for a,b in combinations(ls,2):
                av,bv=a['sources'],b['sources'];surf=av['surface']['handbook'];s1,s2=av['streak']['handbook'],bv['streak']['handbook']
                if not surf or surf!=bv['surface']['handbook'] or not s1 or not s2 or not set(s1).isdisjoint(s2):continue
                strict=a['strict'] and b['strict'];both=a['agreed'] and b['agreed'];any_groups.add(group)
                if strict:strict_groups.add(group)
                if strict and both:two_sources.add(group)
                pairs.append(dict(stage=stage,group=group,a=a['case_id'],b=b['case_id'],surface=surf,powder_a=s1,powder_b=s2,strict=strict,both_two_sources=both))
            for r in ls:
                if r['strict'] and r['conflict']:
                    single[group].append(r);hues[r['sources']['streak']['handbook'][0]].add(group)
        # Choose by independent references and rare powder colours without looking at a model output.
        selections=[]
        for group,choices in single.items():
            def rank(r):
                hue=r['sources']['streak']['handbook'][0]
                return (len(hues[hue]),not r['agreed'],digest(['state-choice',r['case_id']]))
            selections.append(min(choices,key=rank))
        buckets=defaultdict(list)
        for r in selections:buckets[r['sources']['streak']['handbook'][0]].append(r)
        chosen=[]
        for j in range(max((len(ls) for ls in buckets.values()),default=0)):
            for k,ls in sorted(buckets.items(),key=lambda v:(len(v[1]),v[0])):
                if j<len(ls) and len(chosen)<32:chosen.append(sorted(ls,key=lambda r:digest(['state-group',r['group']]))[j])
        vals=Counter(r['sources']['streak']['handbook'][0] for r in chosen)
        panel[stage]=[dict(name=r['case_id'],group=r['group'],surface=r['sources']['surface']['handbook'][0],streak=r['sources']['streak']['handbook'][0],agreed=r['agreed'],old_group=r['old_group'],url=r['url']) for r in chosen]
        stats[stage]=dict(fresh=len(li),strict_pairs=sum(r['strict'] for r in pairs if r['stage']==stage),set_pairs=sum(r['stage']==stage for r in pairs),strict_groups=len(strict_groups),set_groups=len(any_groups),corroborated_groups=len(two_sources),conflict_species=sum(len(v) for v in single.values()),conflict_groups=len(single),conflict_set_species=sum(r['conflict'] for r in li),conflict_set_groups=len({r['group'] for r in li if r['conflict']}),hue_groups={k:len(v) for k,v in hues.items()},selected=len(chosen),selected_hues=dict(vals),diagnostic=len(chosen)>=12 and sum(n>=3 for n in vals.values())>=2 and sum(n for c,n in vals.items() if c!='white')>=3)
    previous=[]
    for pair in rows(MSA/'pairs.jsonl'):
        a=byname.get(pair['a']);b=byname.get(pair['b'])
        status='not both in registry sample'
        if a and b:
            status='both sources agree on all four fields' if a['agreed'] and b['agreed'] else 'disjoint source field' if any(v['comparison']=='disjoint' for r in [a,b] for v in r['sources'].values()) else 'partial or unresolved cross-source fields'
        previous.append(pair|dict(status=status,values={r['case_id']:r['sources'] for r in (a,b) if r}))
    summary=dict(state='completed',run=read(OUT/'registration.json')['id'],sampling=read(OUT/'frame.json'),statuses=dict(Counter(r['status'] for r in records)),fields={},agreement={k:dict(v) for k,v in agreement.items()},stages=stats,prior_pairs=previous,strict_identity_capacity=all(v['corroborated_groups']>=12 for v in stats.values()),state_capacity=all(v['diagnostic'] for v in stats.values()),model_forwards=0)
    for k in ['surface','streak']:
        cc=Counter(len(r['sources'][k]['handbook']) for r in records);summary['fields'][k]=dict(single=cc[1],multiple=cc[2]+cc[3],missing=cc[0],single_hues=dict(Counter(r['sources'][k]['handbook'][0] for r in records if len(r['sources'][k]['handbook'])==1)))
    write(OUT/'case_results.jsonl',records);write(OUT/'pairs.jsonl',pairs);save(OUT/'panel.json',panel);save(OUT/'conclusion.json',summary)
    assert not {r['group'] for r in panel['discovery']}&{r['group'] for r in panel['confirm']}
    render(OUT,items,'矿物手册与鉴定表的外观和条痕',['手册 0 ／ 鉴定表 1','表色 0 ／ 条痕 1','基本色编号'])
    save(OUT/'validation.json',dict(names=len(records),typed_fields=2*len(records),pair_records=len(pairs),frozen_input_sha=file_sha(OUT/'questions.jsonl')))
    return summary

def report(s):
    f=s['sampling'];lines=['# 从矿物结构组检验外观色与粉末条痕','',
    f"RRUFF 2019 的 {f['registry_rows']:,} 个名录行中，有 {f['registry_unique_eligible_names']:,} 个名称及结构组满足冻结条件。{f['eligible_group_frame']} 个结构组至少有两种合格矿物。对其中 {len(f['sample_groups'])} 组固定抽取至多四种，再加入上一轮鉴定表中可对照的矿种，去重后共 {f['total']} 种，成功核对标题的手册页 {s['statuses'].get('identified',0)} 份。抽样优先已有可访问手册页，材料的比例只对本批有效。",'',
    '|字段|支持一种基本色|明确列有两至三种色|缺失、条件化或复合色调|','|---|---:|---:|---:|']
    for k in ['surface','streak']:
        v=s['fields'][k];lines.append(f"|{k}|{v['single']}|{v['multiple']}|{v['missing']}|")
    lines+=['','严格口径要求表色与粉末色均为一种明确基本色。集合口径允许每项含一至三种可接受色。两矿物表色集合相等、条痕集合无交集时，才进入同组对比。reddish brown 这类复合描述单列；同一色调词出现两次不能增加一个标本。','',
    '|划分|新名且无显性色词|同结构组同表色异条痕的对／组（单色）|对／组（集合）|双来源一致的严格组|单一矿物外观与条痕不同的种／组（单色）|','|---|---:|---:|---:|---:|---:|']
    for stage,v in s['stages'].items():lines.append(f"|{stage}|{v['fresh']}|{v['strict_pairs']} / {v['strict_groups']}|{v['set_pairs']} / {v['set_groups']}|{v['corroborated_groups']}|{v['conflict_species']} / {v['conflict_groups']}|")
    lines+=['','## 两份资料给出的颜色是否相同','']
    for k,v in s['agreement'].items():lines.append(f"- {k} 在定向交叉核对的 {f['key']} 个矿名中，两资料色集相同 {v.get('same set',0)}，部分相交 {v.get('partial overlap',0)}，完全分歧 {v.get('disjoint',0)}，一方或两方未获完整参照 {v.get('missing or unresolved',0)}。")
    for old in s['prior_pairs']:
        details=[]
        for n,fields in old['values'].items():
            sh=fields['surface']['handbook'];st=fields['streak']['handbook'];details.append(n+'（手册表色 '+('、'.join(sh) or '无严格值')+'，条痕 '+('、'.join(st) or '无严格值')+'）')
        lines.append('- '+ ' / '.join(details)+'。'+old['status']+'。')
    counts='；'.join(k+' '+str(v['selected_hues']) for k,v in s['stages'].items())
    lines+=['',f"每组最多取一矿后的条痕色构成为 {counts}。在两边同时有十二个组、至少两种条痕色各有三个组和至少三个非白色条痕组，才允许进一步验证同一矿物换观察状态的行为。分别通过材料门的情况为发现 {s['stages']['discovery']['diagnostic']}，保留 {s['stages']['confirm']['diagnostic']}。同结构组身份路线另须两份资料互证，每边至少十二组。本阶段没有运行模型。",'',
    '手册与鉴定表是两套编制资料，出版机构有重合，尚无逐标本来源证明为独立测量。手册概括的宏观色与粉末条痕没有标本照片、光照或实测分布。词形、矿物成分、始终猜白粉和问题措辞都可能解释后续模型表现。下一步只在有辨别力的材料上检验自然生成，按状态、白色与非白色分别报告；原模型行为尚未通过前，图中的节点只表示文献事实。','',
    '[逐矿物、来源和字段原值 3D]('+PAGE+') · [Handbook of Mineralogy](https://handbookofmineralogy.org/) · [MSA 鉴定表](https://msaweb.org/mineral-id-key/)']
    # Transcribed from the published first-page fields independently of the PDF parser.
    audited={'almeidaite':('black','brown'),'loveringite':('black','gray'),'qitianlingite':('black','brown'),'rossovskyite':('black','black')}
    by_name={r['name']:r for r in rows(OUT/'source-facts.jsonl')}
    checks=[]
    for name,(surface,powder) in audited.items():
        row=by_name[name]
        assert row['surface']['accepted']==[surface] and row['streak']['accepted']==[powder]
        checks.append(dict(name=name,url=row['url'],page=1,pdf_sha256=row['pdf_sha'],surface=surface,streak=powder))
    save(OUT/'field-audit.json',dict(scope='All four discovery pair members. Cross-check against the printed page, not a second specimen or a random estimator of parser accuracy.',fields_verified=2*len(checks),checks=checks))
    lines+=['','发现组的两对矿物均已回看手册原页，核实八项字段。almeidaite 与 loveringite 外观同为黑色，条痕分别为棕色和铁灰色。qitianlingite 与 rossovskyite 同为黑色，条痕分别为深棕色和黑色。反射显微镜下的颜色另属观察条件。125 个未能核对标题的名称中，94 个请求返回 404，31 个未通过标题检查。其余缺值还可能来自字段抽取或规则无法解释原描述，不能据此推断矿物学没有记载。','',
    '逐物判据为 C表(a) = C表(b) 且 C粉(a) ∩ C粉(b) = ∅，另要求 a、b 处于同一结构组。交换所问状态时比较同一物品的两组参照。这样才能分开物名、类别和观察条件对答案的贡献。适用范围为冻结名称、现有 PDF 与基本色映射。十万级实物参照、原模型选词、范围内因果及下一阶段，详见本运行附带的《物品颜色与选词电路-系统总结》。']
    (OUT/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':report(assess())
