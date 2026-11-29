"""Local replay of native name-only answers, with exact prior colour answers where available."""
import base64
import json
from pathlib import Path
import numpy as np
from unaided_crop_identity import OUT,ROOT,ENTRY,ROLE,SOURCES,read,save,lines,file_sha

PAGE='物品原值-3D.html'
FIELDS=('embed','before20','write20','after20','after39')
TRANSLATE={'potato':'马铃薯','sweet potato':'甘薯','peach':'桃','apple':'苹果','avocado':'牛油果',None:'无'}


def review(w):
    rows={r['case_id']:r for r in lines(w/'case_results.jsonl')};qs={q['case_id']:q for q in lines(w/'questions.jsonl')}
    items=[];checks=[];labels={};scale=0
    for n,h in read(w/'native.json')['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as data:
            field={k:data[k] for k in FIELDS};fp={k:(v.astype(np.uint32)<<16).view(np.float32) for k,v in field.items()}
            for j,cid in enumerate(data['ids'].tolist()):
                q=qs[cid];r=rows[cid];tokens=[q['input_ids'][p] for p in q['sites']];ref=TRANSLATE[r['target']]
                prev=' / '.join(z['answer'] for z in r['parent_colours']) or '无'
                if q['id']=='henry':ref+='；同名另有桃'
                if q['id']=='spell':ref+='；桃的同名拼法见事后来源核验'
                label=ROLE[q['role']]+'　上轮答色 '+prev
                labels[cid]=dict(reference=ref,label=label,output=r['output'])
                items.append(dict(id=cid,name=q['noun'],attr=ROLE[q['role']],expected=ref,label=label,prompt=q['prompt'],raw=r['output'],
                    blank=q['id']=='blank',ended=r['eos'],pos=q['sites'],tokens=tokens,
                    fields={k:[base64.b64encode(z.astype('<u2',copy=False).tobytes()).decode() for z in v[j]] for k,v in field.items()}))
                scale=max(scale,max(float(abs(v[j]).max()) for v in fp.values()))
                p=len(checks)%4
                if p==1 and q['id']=='blank':p=2
                k=FIELDS[len(checks)%5];i=875+len(checks)
                checks.append(dict(id=cid,field=k,position=p,coordinate=i,token=tokens[p],value=float(fp[k][j,p,i])))
    assert len(items)==len(qs)==14
    page=ENTRY.with_name('unaided_bilingual_view.html').read_text('utf8')
    page=page.replace('回答语言与典型色','只给品种名的作物识别').replace('物名末','共同前缀 entry').replace('提问中的颜色词','品种名末').replace('回答语言指令','作物问题末').replace('人类典型色 ','登记作物 ')
    page=page.replace('<option value="before20">','<option value="embed">输入嵌入</option><option value="before20">')
    page=page.replace("r.name+' · 问法 '+(r.frame+1)+' · '+r.attr","r.name+' · '+r.attr")
    page=page.replace("  if(!fig.data)fig.replaceChildren();","  if(r.blank && p===1){Plotly.purge(fig);fig.textContent='无';el('details').textContent=r.prompt+'\\n品种名留空，没有名称 token。实际回答 '+JSON.stringify(r.raw);fig.dataset.ready='no-name';return}\n  if(!fig.data)fig.replaceChildren();")
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    js=json.dumps(dict(items=items,scale=scale),separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')
    (w/PAGE).write_text(page.replace('/*PLOT*/',lib.read_text('utf8')).replace('__DATA__',js)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'view-labels.json',labels);save(w/'view-check.json',dict(page=PAGE,n=len(items),checks=checks,scale=scale))
    save(w/'lookup.json',[dict(id=r['case_id'],name=r['noun'],aliases=[r['id']],measured=True) for r in rows.values()])
    report(w,rows)


def report(w,rows):
    s=read(w/'conclusion.json');get={r['id']:r for r in rows.values()}
    document=['# 不给作物名，只凭品种名能认出什么？','',
        f"对本机 Qwen3-14B 分别开启 {s['questions']} 次独立对话。所有问题只变栽培品种名称，询问一种对应作物，允许回答 unknown；未给作物选项、颜色或资料。完整贪心自由回答有 {s['ended']}/{s['questions']} 次自然结束。四个主品种此前有两种问法的薯肉颜色原答，本轮通过原运行和原题编号复用这八个答案。较常见的两个对照先检验模型能否理解问题，另外两个同作物商业品种和一个桃异名单列。",'',
        '|名称|用途|本轮完整原答|登记作物（主品种沿用上轮）|上轮两次答色|上轮实物参照色|','|---|---|---|---|---|---|']
    for r in rows.values():
        a=r['output'].replace('|','｜').replace('\n',' / ')+('' if r['eos'] else '〔截断〕');z=r['parent_colours']
        document.append('|'+ '|'.join((r['noun'],ROLE[r['role']],a,TRANSLATE[r['target']], ' / '.join(v['answer'] for v in z) or '无',(z[0]['target'] or '无') if z else '无'))+'|')
    document+=['',f"四个主品种按上轮指定作物命中 {s['intended']}/4；同时接受有独立登记的同名作物则为 {s['attested']}/4。始终猜其中一个作物可得 2/4；用实际空白名称答案预测四项为 {s['blank_baseline']}/4。构造名称没有实物真值，表中只列它引出的实际答词。",'',
        '对 O\'Henry 分开计两种含义。UC Davis 登记了这个名字的桃及其异名 Mercil；LSU 的 O-Henry 则是甘薯品种。前一轮明确写了 sweet potato，因此现在认出桃也无法解释此前甘薯切面的错误。冻结方案对连字符形式的桃单独计为标点变体。B70-5 是 Kennebec 的育种编号。若只答 yam，美国俗称与薯蓣属植物有歧义，原评分保留为歧义。','',
        '按上轮指定作物辨认和两次颜色均答对交叉计数','']
    for a in (1,0):
        for c in (1,0):
            v=s['cross'].get(f'identity_{a}_colour_{c}',[])
            document.append(f"- 类别{'命中' if a else '未命中'}、颜色{'两次均对' if c else '至少一次错'}，{len(v)} 个：{', '.join(v) or '无'}。")
    gate={'positive_controls':'两个常见对照均命中','blank_unknown':'无名称时答 unknown','eos':'四个主品种和校准对照自然结束','at_least_three':'四个主品种中至少三个命中原作物','previous_exceptions_both':'此前两项错色都能认出原作物','compared_decoys':'两项错色都认出原作物且不同于相应等长名'}
    document+=['','冻结判据逐项如下。','']+[f"- {label}，{'通过' if s['gates'][k] else '未过'}。" for k,label in gate.items()]
    document+=['',f"问法校准{'通过' if s['calibrated'] else '未过'}，本轮辨名门{'通过' if s['passed'] else '未过'}。原品种仅两个作物家族，共用一套问法。四个对象上的分类数量远不足以确认推广；答出作物也无法证明能区分同作物内部的两个品种。自由回答检验特定问法下可调用的关联，未访问训练语料、未定位权重，也未执行因果阻断。",'',
      '按原生 BF16 保存四个逻辑位置的输入嵌入、B20 MLP 写入前／写入量／写入后和 B39 输出，以及所有题首步全词表分数。在名称前取同一个 entry token，14 组所存向量逐位相同。名称留空时名称位置不可测，原包另存该行字段分隔符的实际状态，3D 点击名称位置显示无。两组构造名与原名长度和所有名称外的 token 完全匹配。','',
      '下一阶段优先复用已公开的物名识别和果皮状态实测，核对模型究竟认出了哪一个对象；用能区分品种的独立身份线索筛选同类异色对。对重名对照，可利用同一记号分别在两个自然作物语境中指向不同实体的事实，预先登记同名、真实别名及仅给作物名的对照，不同作物默认颜色不能冒充品种色。给不出独立物理参照或无法越过行为门的对象保留为负例。','',
      '[3D 原题回放](物品原值-3D.html) · [逐题完整答词与颜色原题编号](case_results.jsonl)','',
      '物种与同名关系的资料供评分者使用。[桃及异名](%s) · [农场登记的桃](%s) · [甘薯品种](%s) · [USDA 名称词表](%s)'%tuple(SOURCES[k]['url'] for k in ('peach','field','sweet','yam'))]
    post=read(w/'post-source.json')
    assert get['cov']['output']=='Covington is a cultivar of sweet potato.' and get['spell']['output']=='Peach' and get['bea']['output']=='Cassava'
    document+=['','逐条语义复核（冻结分数保留）','',
      'Covington 的原答用完整句子明确给出了甘薯，严格短答案格式未命中、语义命中。人工复核中它与 Maris Piper 两个同作物对照都给出了正确作物，但四个主品种仍然只有 Kennebec 答对。Beauregard 输出木薯（Cassava），与所测品种的甘薯身份不符；上轮它的橙色回答也可由只给作物名得到。Magic Molly 和带撇号的 O\'Henry 都答 Unknown，与两个等长构造名相同。','',
      '只把撇号改为连字符，O-Henry 就答 Peach。看到答词后，在北卡州立大学公开品种表的可检索文本中找到了完全相同的连字符拼法；美国种质库也列有 Beauregard 对应甘薯的记录 PI 566613。前一结果是确有其物的另一种作物，后一记录不能普查是否另有同名木薯。两个补查来源仅核对到可检索文本，直连原始文件分别返回 404 和 503，未获得文件字节哈希。两项均未加入冻结的评分依据。[北卡桃品种表](%s) · [美国种质库 Beauregard 条目](%s)'%(post['hyphen']['url'],post['beauregard']['url']),'',
      '下一轮可复用既有成熟状态实验已公开的 Hass/Fuerte 和 Bartlett/Bosc 原答。其中已有能只凭名字答出作物、却对颜色或成熟变化答错的对象。它们更适合区分“名称可用、属性未提取”与“名称本身不熟”。先按原题核验真实身份、条件和冻结门，避免再次采相同产物。']
    (w/'研究结果.md').write_text('\n'.join(document)+'\n',encoding='utf8')


if __name__=='__main__':review(Path(read(OUT/'work.json')['work']))
