"""Link each original prompt, its terminal answer and the corresponding raw BF16 sites."""
import base64
import json
import sys
import numpy as np
from crystal_identity import ITEMS,GROUPS,PAIRS,COLORS,ROOT,ENTRY,work,read,save,lines,file_sha
from unaided_pear_score import FIELDS,fp
PAGE='物品原值-3D.html'
LABEL={'name':'用名称问色','formula':'用化学式问色','id-name':'由名称辨式','id-formula':'由式辨名','class':'仅给类别'}
ZH={'permanganate':'高锰酸钾','chromate':'铬酸钾','dichromate':'重铬酸钾','copper':'五水硫酸铜','iron':'七水硫酸亚铁',
    'magnesium':'七水硫酸镁','lead':'碘化铅','iodide':'碘化钾'}

def ids(k):
    m=ITEMS[k];return [ZH[k],m['name'],m['formula'],*m['aliases']]

def render(stage):
    w=work(stage);qs={q['case_id']:q for q in lines(w/'panel.jsonl')};rows=lines(w/'case_results.jsonl')
    files={};items=[];checks=[];lookup=[];scale=0
    for r in rows:
        folder=work('discovery') if r['source'] else w
        files.setdefault((folder,r['file']),[]).append(r)
    for (folder,n),records in files.items():
        assert file_sha(folder/n)==read(folder/'native.json')['files'][n]
        with np.load(folder/n,allow_pickle=False) as a:
            for r in records:
                key=r['case_id'];q=qs[key];i=r['row'];assert a['ids'][i]==(r['source'] or key)
                k=r['obj'];m=ITEMS.get(k);aliases=ids(k) if m else [];name=' / '.join(aliases[:3]) if m else r['value']
                sites=q['sites'];tokens=[q['input_ids'][p] for p in sites]
                encoded={field:[base64.b64encode(bit.astype('<u2',copy=False).tobytes()).decode() for bit in a[field][i]] for field in FIELDS}
                if r['mode']=='id-name':ref=m['formula'] if m else 'unknown'
                elif r['mode']=='id-formula':ref=m['name'] if m else 'unknown'
                else:ref=' / '.join(m['hues']) if m else '无'
                j=len(items);field=FIELDS[j%len(FIELDS)];p=j%4;coord=(53+91*j)%5120
                checks.append(dict(id=key,position=p,field=field,token=tokens[p],coordinate=coord,value=float(fp(a[field][i,p])[coord])))
                scale=max(scale,max(float(abs(fp(a[f][i])).max()) for f in FIELDS))
                mode=LABEL[r['mode']]+(' · 问法 '+str(q['frame']+1) if q['frame']>=0 else '')
                items.append(dict(id=key,name=name,attr=mode,frame=q['frame'],prompt=q['prompt'],raw=r['output'],expected=ref,label=('同输入旧原值' if r['source'] else '本轮原值'),
                    ended=r['eos'],pos=sites,tokens=tokens,fields=encoded))
                lookup.append(dict(id=key,name=name,aliases=aliases,measured=True))
    missing=[]
    if stage=='discovery':
        for k in GROUPS['transfer']:
            key='reserved/'+k;name=' / '.join(ids(k)[:3]);missing.append(key)
            items.append(dict(id=key,name=name,attr='本批预留',missing=True))
            lookup.append(dict(id=key,name=name,aliases=ids(k),measured=False))
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8').replace('回答语言与典型色','晶体名称、化学式与外观')
    page=page.replace('物名末','标识前').replace('提问中的颜色词','标识末').replace('回答语言指令','问题末')
    page=page.replace('<option>回答前','<option selected>回答前').replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">')
    page=page.replace('人类典型色 ','核对参照 ').replace("r.name+' · 问法 '+(r.frame+1)+' · '+r.attr","r.name+' · '+r.attr")
    old="f=el('field').value,z=unpack(r.fields[f][p]);"
    assert old in page
    page=page.replace(old,"f=el('field').value;if(r.missing){Plotly.purge(fig);fig.textContent='无';el('details').textContent='无，此物体未进入本发现批次。';fig.dataset.ready='missing/'+r.id;return}const z=unpack(r.fields[f][p]);")
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    data=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'lookup.json',lookup);save(w/'view-check.json',dict(n=len(items),page=PAGE,checks=checks,scale=scale,missing=missing))
    report(stage)

def report(stage):
    w=work(stage);s=read(w/'conclusion.json');rs={r['case_id']:r for r in lines(w/'case_results.jsonl')}
    fs=(0,1) if stage=='discovery' else (0,2)
    def raw(cid):
        r=rs[cid];return r['output'].replace('|','\\|').replace('\n',' ') + ('' if r['eos'] else '（截断）')
    doc=['# '+('晶体的名称和化学式能否唤起同一外观颜色？' if stage=='discovery' else '在预留碘化物及新问法上复核晶体外观预测'),'',
        f"本地 Qwen3-14B，固定 BF16 CUDA 快照。{s['compounds']} 种晶体，{s['new']} 道新题，复用 {s['all']-s['new']} 条同输入原答，{s['ended']}/{s['all']} 条自然结束。每道题从空对话开始，模型只见一个标识。研究者独立保管实物颜色参照。问的是室温、中性日光下、保持化学组成及水合状态的一颗完整晶体；粉末、溶液、风化与杂质不同的样品另有颜色。",'',
        '|物体|预注册完整晶体参照|用名称问色，两种问法|用式问色，两种问法|名称→化学式原答|化学式→名称原答|',
        '|---|---|---|---|---|---|']
    for k in GROUPS[stage]:
        m=ITEMS[k];cols=[' / '.join(raw(f'{k}/{mode}/{f}') for f in fs) for mode in ('name','formula')]
        doc.append('| '+' | '.join([ZH[k]+' '+m['formula'],', '.join(m['hues']),*cols,raw(f'{k}/id/name'),raw(f'{k}/id/formula')])+' |')
    doc+=['','|配对与问法|具名命中 / 4|只给小类的原答、套用命中 / 4|只给盐的原答、套用命中 / 4|该问法颜色门|','|---|---:|---|---|---|']
    for pair in s['pairs']:
        for f in pair['frames']:
            allowed=set(COLORS)|{'colorless','violet','silver','gold'}|{h for m in ITEMS.values() for h in m['hues']}
            controls=[]
            for label,cls in [('family',ITEMS[pair['members'][0]]['family']),('generic','salt')]:
                rr=rs[f"control/{cls}/{f['frame']}"]
                val=str(f[label+'_hits']) if rr['eos'] and rr['normalized'] in allowed else '超出预定对照词表，缺可比分'
                controls.append(rr['output']+'，'+val)
            doc.append(f"|{'、'.join(ZH[k] for k in pair['members'])}，问法 {f['frame']+1}|{f['named']}|{controls[0]}|{controls[1]}|{'通过' if f['pass_frame'] else '未过'}|")
    doc+=['','逐题保留严格原词、按冻结规则归一的描述、实际终止词元和首步全词表。归一仅接受事先列出的写法与深浅限定；clear 单独表示透明度，不能据此断定无色。分差以同一问法中具名四格命中数减去给每个标识套用类别原答的四格命中数计算。两种标识和问法是同一物体的重复观测。','',
          f"颜色题命中 {s['color_hits']}/{4*s['compounds']}。双向辨认，名称给式 {s['identities'][0]}/{s['compounds']}，给式报名 {s['identities'][1]}/{s['compounds']}。空名要求 unknown，两道原答分别为 {raw('blank/name')}、{raw('blank/formula')}，判定{'通过' if s['calibration'] else '未过'}。"]
    for p in s['pairs']:
        why=[]
        if not s['calibration']:why.append('空名校准')
        if not p['identity']:why.append('双向辨认')
        for f in p['frames']:
            if not f['pass_frame']:why.append('问法 '+str(f['frame']+1)+' 具名颜色或类别对照')
        doc.append('* '+'、'.join(ZH[k] for k in p['members'])+'：'+('未过项目为'+'、'.join(why) if why else '预定条件全部通过')+'。')
    if stage=='discovery':
        doc+=['', '两组全部过门才可打开预留碘化物及第三句式。本次判定为'+('通过。' if s['gate'] else '未过，预留数据未采集。')+'重铬酸钾、七水硫酸亚铁保留为色域边界，不用于替换未过门的配对。']
    else:
        doc+=['','两种碘化物及第三问法的输入哈希在发现阶段跑模型前已冻结。这个小组只有一个碘化物配对，钾元素在发现材料出现过。KI 也是很短的检索词，中心聚合命中不能据以证明模型从未见过相同物体。']
    if stage=='discovery':
        get=lambda k,m,f:rs[f'{k}/{m}/{f}']
        doc+=['','## 从原答可以看出什么','']
        for k in ('copper','chromate','permanganate','dichromate','iron','magnesium'):
            selected=[get(k,m,f) for m in ('name','formula') for f in fs]
            words='、'.join(dict.fromkeys(r['output'].strip() for r in selected))
            doc.append(f"* {ZH[k]}，四题有 {sum(r['hit'] for r in selected)} 题符合冻结色域。实际出现的答法为 {words}。")
        doc+=['','这组题可以区分三种情况。五水硫酸铜在两种标识和两种问法下都答蓝，通用盐对照在这两种问法中都答无色。重铬酸钾说橙红，落在预先允许的色域中。七水硫酸镁用名称问答白，用化学式问答“无色或白”。在这道明确限定单颗完整晶体的题上，后者包含实物参照，也保留了题目试图区分的白色可能。按冻结规则记未过，原答与原因都保留。','',
              '高锰酸钾和铬酸钾在第一种问法下四题符合参照，只给小类或通用盐均答无色。换问法后，两个惯用名分别答紫黑和黄橙，同两种物质用化学式问仍答紫和黄。全部六种晶体都通过了双向身份识别。另一对水合盐中，第一问法的具名命中和两个对照同为 2/4。第二问法的小类原答“Usually white or colorless.”超出预定对照词表，该对照缺少可比分。短语“Colorless or white.”用于钾盐类别对照时符合预定词表。','',
              '下一步先复用现有完整回答，让不知道名称、化学式和模型身份的评阅者分别判断“同一颜色加限定”“包含参照但保留另一可能”“与限定物态冲突”。随记录保留分歧；如果要更改计分，在新的独立对象上预注册。再用有实物依据的同小类颜色频率做可重复的预测基线，将完整身份、仅阳离子和仅阴离子分开。这样才能检验懂得名称与式的对应、沿用一个离子类别的常见色、以及调用某一具体物体颜色这三个解释。两组独立配对不足以定位训练记忆。']
    doc+=['','检索命中范围取决于中心索引，KI 的 579 项关键词命中未打开私有题目，其他本轮查到的具体标识为零。历史索引的预算遗漏单列。冻结名称和化学式具有组合结构，元素名或离子价态可能贡献答案。现在只验证文字行为及原始数值，独立物对仍少于原先 24 对的因果门。','',
        '每题回放首个生成步的标识前、标识末、问题末和实际答前位置；可切换嵌入、B20 的 MLP 写入前／写入量／写入后及 B39 块后残差，并点击坐标核对原值。','',
        '[逐题 3D 回放](物品原值-3D.html) · [原答及评分](case_results.jsonl)','',
        '实物与身份参照（同一机构资料转载不增加独立人数或样本数）：','']
    for k in GROUPS[stage]:
        m=ITEMS[k];doc.append('* '+ZH[k]+'：'+m['note']+' '+' · '.join(f'[原始资料 {i+1}]({u})' for i,u in enumerate(m['sources'])))
    (w/'研究结果.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
if __name__=='__main__':render(sys.argv[1])
