"""Verify the source independently with positioned PDF words and a constructive pairing."""
from pathlib import Path
import sys
import json
import unicodedata
from collections import defaultdict,Counter
from heapq import heapify,heappop,heappush


def independent_table(path):
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        ws=pdf.pages[11].extract_words(x_tolerance=1,y_tolerance=2)
    head=next(w['top'] for w in ws if w['text']=='Index')
    starts=sorted(w['x0'] for w in ws if abs(w['top']-head)<1)
    assert len(starts)==8
    grid=defaultdict(lambda:[[] for _ in starts])
    for w in ws:
        if not head+3 < w['top'] < head+560:continue
        col=max((i for i,x in enumerate(starts) if w['x0']>=x-1),default=-1)
        if col>=0:grid[round(w['top'])][col].append(w['text'])
    out=[]
    for line in grid.values():
        for fields in (line[:4],line[4:]):
            idx,descriptor,noun,color=[' '.join(x) for x in fields]
            if idx.isdigit() and noun:
                out.append([int(idx),descriptor,noun,color])
    print(json.dumps(sorted(out),ensure_ascii=True))

def maximum_pairs(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['reference']].append(r['index'])
    heap=[(-len(v),k) for k,v in grouped.items()]
    heapify(heap);pairs=[]
    while len(heap)>1:
        n,a=heappop(heap);m,b=heappop(heap)
        pairs.append([grouped[a].pop(),grouped[b].pop()])
        if n+1<0:heappush(heap,(n+1,a))
        if m+1<0:heappush(heap,(m+1,b))
    return pairs

def review():
    import subprocess
    from memory_colours_novelty import OUT,SURVEYS,COLORS,lines,read,save,file_sha,normalized
    from fresh_identity_view import PAGE,render
    s=read(OUT/'conclusion.json');rr=lines(OUT/'case_results.jsonl')
    dep=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    external=json.loads(subprocess.check_output([str(dep),'-B',str(Path(__file__).resolve()),'--table',str(OUT/'publisher.pdf')],text=True))
    local=[[r['index'],r['descriptor'],r['noun'],r['author_colour']] for r in rr]
    def shape(seq):
        return [[i,*[''.join(unicodedata.normalize('NFKC',t).casefold().split()) for t in (d,n,c)]] for i,d,n,c in seq]
    assert shape(local)==shape(external) and len(local)==109
    # Also check all within-cell word boundaries by using the PDF glyph gap;
    # PDF extraction engines can disagree on splits even when the spelling agrees.
    spelling_diffs=[dict(row=i[0],layout=i[1:],glyph=j[1:]) for i,j in zip(local,external) if i!=j]
    pairs={k:maximum_pairs([r for r in rr if r[k]]) for k in s['counts']}
    assert all(len(v)==s['counts'][k]['upper'] for k,v in pairs.items())
    modes=defaultdict(list)
    for folder in SURVEYS:
        for q in lines(folder/'questions.jsonl'):
            if q.get('source')=='CoDa' and q.get('frame')==0:
                weights=q['label'];w=max(weights)
                if weights.count(w)==1:modes[normalized(q['noun'])].append((COLORS[weights.index(w)],round(w,4)))
    comparable=[];items=[];examples={}
    for r in rr:
        mode=sorted(set(modes[r['normalized']]))
        if len(mode)==1:comparable.append(dict(name=r['noun'],descriptor=r['descriptor'],author=r['reference'],coda=mode[0][0],share=mode[0][1]))
        raw=dict(row=r['index'],name=r['noun'],descriptor=r['descriptor'],reference=r['reference'],previous=r['prior'],synonyms=r['alias_matches'],
            reasons=r['excluded'],coda_modes=mode,raw_model=None,missing=r['missing'])
        points=[[i,r['index'],n,t] for i,(n,t) in enumerate([(1,'原论文中有一条物名参照'),(len(r['prior']),'旧调查中使用同名的题数'),
            (len(r['alias_matches']),'旧调查可追溯的词义与别名对应数'),(int(r['strict_candidate']),'仍待完整查新的候选标记')])]
        it=dict(id=str(r['index']),name=r['noun'],aliases=[],points=points,source=raw,text='人类典型色 '+r['reference']+'。'+('；'.join(r['excluded']) or '两项已比对的调查中未发现同名或所查词典别名。')+' 模型原值无。')
        items.append(it)
        tag='same' if r['prior'] else 'pending' if r['strict_candidate'] else 'excluded'
        examples.setdefault(tag,dict(id=it['id'],name=r['noun'],record=raw,point=points[1]))
    render(OUT,items,'人类典型色与旧题物名核对',['核对步骤','表 5 行号','原始计数或候选标记'])
    page=(OUT/PAGE).read_text('utf8').replace('逐照片原始观察','出处与旧题编号').replace("colors:r.color_codes,signed_confidence:'正值为肯定，负值为否定；绝对值为原把握度编码。0 表示无该属性字段。',observations:r.source","record:r.source").replace('cmin:0,cmax:r.source?4:10',f"cmin:0,cmax:{max(v[2] for it in items for v in it['points'])}")
    (OUT/PAGE).write_text(page,'utf8')
    v=read(OUT/'view-check.json');v['checks']=examples;save(OUT/'view-check.json',v)
    conflicts=[x for x in comparable if x['coda']!=x['author']]
    save(OUT/'validation.json',dict(rows=len(local),source_hash=file_sha(OUT/'publisher.pdf'),source_comparisons=len(comparable),
        conflicts=conflicts,spelling_diffs=spelling_diffs,constructive_pairs_without_category_or_alias=pairs,provenance=s['provenance']))
    q='[Norlund、Hagström、Johansson，2021，表 5](https://aclanthology.org/2021.blackboxnlp-1.10/)'
    (OUT/'来源与许可.md').write_text('本轮提取公开论文表 5 的物名、限定语及典型色，添加名称规范化、既有测试对应和容量计数。原文、取值与作者归属可回查。'+q+' · [ACL 许可](https://aclanthology.org/faq/copyright/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)\n','utf8')
    report=['# 这份人类典型色资料能否单独支持未见物名确认？','',
        f'作者收录 109 项，典型色要求 11 位判断者中至少 8 位同意。具体每项的同意票数没有从汇总门槛推定。我们逐项比对正式中心已归档的两次真实 Qwen 调查，涉及 {s["known_names"]:,} 个已测规范化英文名称。旧题需要有真实模型输出才计为已用。采用大小写、空格、标点统一的全名匹配，保留单复数差异。本轮未读封存集、未运行模型。'+q,'',
        '|筛选范围|仍可作为候选的条数|互不重复的异色物对最多可有多少|','|---|---:|---:|']
    for k,label in [('literal_candidate','排除旧题同名'),('strict_candidate','再排除旧义项别名、色词线索、本表同名')]:
        a=s['counts'][k];report.append(f"|{label}|{a['n']}|{a['upper']}|")
    report+=['',f"有 {s['literal_overlap']} 项在两次旧调查里已直接使用同名。若余下 N 个名字中，最多的颜色有 M 个，则任意不重用物体的异色配对至多有 min(⌊N/2⌋, N−M) 对。程序另以最大两组优先的实际配对复算了两个上限。这里甚至还允许跨类别、不给第二个真名。连这样最有利的配法也到不了预注册的 24 对，故该来源单独使用时停止。未发生 Qwen 采集、确认或干预。",
        '',f"在两份参照都能按同名取唯一众数的 {len(comparable)} 项中，{len(conflicts)} 项的典型色不同。措辞、作答人群、物体部位和样本分布都可能影响判断。不能把外部资料之间的分歧记作模型答错。"]
    if conflicts:
        report+=['','|物名|原表限定语|Memory Colors|CoDa 众数（份额）|','|---|---|---|---|']
        report.extend(f"|{a['name']}|{a['descriptor'] or '无'}|{a['author']}|{a['coda']}（{a['share']:.1%}）|" for a in conflicts)
    report+=['','西瓜是具体的部位反例。作者表 5 第 42 项明写 “the inside of a watermelon”，给红色；CoDa 可对齐的是一般物名 watermelon，绿色占 78.03%。两处指称范围不同，无法据此推出人类对同一部位的颜色有矛盾。旧名仍可用于以后专门验证果肉与外皮，但不会成为未见物名。']
    a=s['counts']['strict_candidate']
    report+=['',f"严格筛后仍有 {a['n']} 项，含 {len(a['colors'])} 种颜色；这些只是在两项调查的有限排查内留下。已有旧题正例和缺测原因可逐行核对。即使这批全部通过身份核验，要组成 24 个不重叠物对也至少需要另补 {max(0,48-a['n'])} 个合法物名；同类、别名与跨家族约束还可能增加需求。下一阶段寻找互补的人类判断来源，优先补已有物名家族中的异色同类和经核实可替换的别名，先筛新颖性和歧义，再冻结行为确认。旧材料可用来检查评分，不恢复其盲测身份。",
        '',f"执行中心查重和登记、memory_colours_novelty.py analyse、第二套 PDF 取词与异色配对复算，然后核对原题链接和 3D 空状态。每项原值指向外部标注或历史题号。本轮运行 {s['run']}。[逐项核对与 3D]({PAGE}) · [完整候选及失败原因](case_results.jsonl)"]
    (OUT/'研究结果.md').write_text('\n'.join(report)+'\n','utf8')

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--table':independent_table(sys.argv[2])
    else:review()
