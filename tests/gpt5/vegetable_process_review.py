from pathlib import Path
from collections import defaultdict
import json,math,sys
from fresh_identity_view import render,PAGE
from dual_name_identity_colour import read,save

def report(w):
    s=read(w/'conclusion.json');src=read(w/'source-fields.json')
    rows=[json.loads(l) for l in (w/'case_results.jsonl').open(encoding='utf8')]
    raw={(r['year'],r['name'],r['site']):r for r in rows if r.get('method')=='raw'}
    obs=defaultdict(list);gold={}
    if 'table' in src['2024']:
        # Direct transcription of the printed Table 3 mean triples (L*, a*, b*), used only for audit.
        gold={'pumpkin':[[51.5,19,45],[38.3,10.9,35.4],[39.3,12.6,37],[34,11,26],[36,9.27,27]],
              'carrot':[[48,28,36],[38,20,30],[40.9,20.7,34],[26.8,14.9,18],[39.1,21.4,35.9]]}
    for r in rows:
        if 'missing' in r:continue
        ref=raw[r['year'],r['name'],r['site']];assert abs(math.dist(ref['lab'],r['lab'])-r['deltaE76'])<1e-10
        if r['year']=='2024':
            target=gold[r['name']][['raw','tc','pc','sv','cv'].index(r['method'])];assert target==r['lab']
        n=r['name'];L,a,b=r['lab'];obs[n].append([a,b,L,f"{r['year']} · {r['site']} · {r['method']} · L*,a*,b* {r['lab']} · SD {r['sd']} · ΔE76 {r['deltaE76']:.2f}"])
    items=[dict(id=k,name=k,aliases=[],points=v,text='点选看处理、部位、三项均值、标准差和与同部位原样的色差。标记按 L* 着色。') for k,v in sorted(obs.items())]
    render(w,items,'受控处理前后同部位的实测颜色坐标',['a* 绿到红','b* 蓝到黄','L* 明度'])
    p=w/PAGE;h=p.read_text('utf8').replace('cmin:0,cmax:r.source?4:10','cmin:0,cmax:100');p.write_text(h,'utf8')
    save(w/'validation.json',dict(printed_means_checked=3*sum(len(v) for v in gold.values()),paired_norms_checked=sum('lab' in r for r in rows),missing=s['missing']))
    lines=['# 热处理改变了多少颜色，能否据此推断换了色词？','',
       f"两份预选原始文献中，自动取得完整数表 {2-len(s['missing'])} 份。记录 {s['fields']} 行部位与处理的 L*、a*、b* 均值及标准差。其中 {s['contrasts']} 个处理可和同一研究、同一部位的原样配对，处理后明度较低的有 {s['darker']} 个，较高的有 {s['lighter']} 个。不同处理共用原样，这些对比不能分别算作独立实物。",'',
       '2024 年研究的色度计使用 D65 光源和 10° 标准观察者，测食材切块顶面。每个处理报告八次测量的均值与标准差，未提供八个逐件色名。在一项处理内，取 δ = (L*处理 − L*原样, a*处理 − a*原样, b*处理 − b*原样)。两个均值的色差为 ‖δ‖₂。逐读数色差的平均值可与它不同。人眼对明度和色调的变化可以很敏感，研究没有采集受试者的自由色词。','',
       '|物品及处理|原样 L* → 处理 L*|a* 变化|b* 变化|均值间色差|','|---|---:|---:|---:|---:|']
    methods={'tc':'传统烹调','pc':'压力烹调','sv':'真空袋低温烹调','cv':'真空条件烹调'}
    for r in rows:
        if r.get('method') in (None,'raw'):continue
        b=raw[r['year'],r['name'],r['site']];lines.append(f"|{r['name']} · {methods.get(r['method'],r['method'])}|{b['lab'][0]:g} → {r['lab'][0]:g}|{r['delta'][1]:+.2f}|{r['delta'][2]:+.2f}|{r['deltaE76']:.2f}|")
    for year,reason in s['missing'].items():
        failures=src[year];lines+=['',f"{year} 年预选资料的缺口为 {reason}。"+'；'.join(v['error'] for v in failures['attempts'])+'。缺失的出版文件没有可核验的下载哈希，此运行不把它计入复现。']
    lines+=['','本轮使用明确实施的热处理来定义状态，解决了看照片可能用颜色反推状态的问题。已有读数描述的是两种食材的表面。是否说出同一个基本色、换成哪个词，需要同一观察条件下的人类命名或经过验证的命名映射。没有满足新物名与独立家族门，故新模型前向和电路干预均为零。其他处理、组织部位、品种可能出现相反方向。','',
       '[实测色度 3D]('+PAGE+') · [逐条件数值](case_results.jsonl) · [2024 年研究表 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11311475/#foods-13-02405-t003) · [2008 年原始研究](https://doi.org/10.1021/jf072304b)']
    (w/'研究结果.md').write_text('\n'.join(lines)+'\n','utf8')
if __name__=='__main__':report(Path(sys.argv[1]))
