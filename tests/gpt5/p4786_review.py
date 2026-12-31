"""Post-hoc matched subsets and seven-token diagnostic. No tuning."""
from p4786_stats import *
import csv
def overlap():
    z=[read(R/tag/'restricted.json')['matched']for tag in MODELS]
    lines=['# 事后核查 · 三模型相同接收物体和供体','','要求三个模型各自通过实际首词匹配，按行取交集。列值为同值异物与异值异物回填后原赢家对数概率之差，单位 nat。未校正供体复用或剂量，不能从符号给单元定性。','','|行|属性|物体|同值供体|异值供体|Qwen|GLM|Llama|','|---|---|---|---|---|---:|---:|---:|']
    data={k:[json.loads(r)['arms']for r in (R/k/'cases.jsonl').read_text('utf8').splitlines()] for k in MODELS}
    for a in range(3):
        for i in sorted(set.intersection(*(set(v[a]['ids'])for v in z))):
            r=rows[i];v=[m[i][7]['lp']-m[i][8]['lp']for m in data.values()]
            lines.append(f"|{i}|{names[a]}|{r['name']}|{rows[r['same']]['name']}|{rows[r['different']]['name']}|"+'|'.join(f'{w:+.4f}'for w in v)+'|')
    lines+=['','## GLM 颜色首词匹配中的反例','','拆开 GLM 的 12 行以检查均值是否普遍，黄色分组为事后审查。若两个受体共用同一供体，不得计作两次独立的供体效应。','']
    for w in [True,False]:
        ii=[i for i in z[1][0]['ids']if (rows[i]['answers']==['yellow'])==w]
        m=data['glm']
        lines.append(('- 黄色' if w else '- 其他颜色')+f" {len(ii)} 行 {ii}，同值减异值均值 {mean([m[i][7]['lp']-m[i][8]['lp']for i in ii]):+.4f} nat。")
    (R/'overlap.md').write_text('\n'.join(lines)+'\n','utf8')
    with (R/'facts.csv').open('w',encoding='utf-8-sig',newline='') as h:
        x=csv.writer(h);x.writerow(['row','name','object','class','split','attribute','manual_candidates','form1','form2','both_qwen','both_glm','both_llama'])
        for i in range(0,n,2):
            r=rows[i];x.writerow([i,r['name'],r['sid'],r['cl'],r['split'],names[r['task']],'/'.join(r['answers']),r['text'],rows[i+1]['text'],*[int(m[i][0]['hit']and m[i+1][0]['hit']) for m in data.values()]])
def gen():
    m=['# 十二例首词失守的原模型续写','','探索性补查。以原问尾为唯一干预位置，后续位置按更新后的完整前缀逐步贪心生成。每格最多七个词元，保留空格、标点和换行（JSON 字符串）。缺供体留空。没有独立语义裁判，不按截断改判。','']
    for key in MODELS:
        p=R/('tail_'+key)
        for f,h in read(p/'done.json').items():assert sha(p/f)==h
        assert read(p/'plan.json')['seal']==sha(R/'retry.json')
        d=read(p/'continuations.json')
        assert d['peakLogit']<.03 and d['peakNorm']<.003
        a={};tok=Tokenizer.from_file(str(MODELS[key]/'tokenizer.json'))
        ref=np.load(R/key/'output.npz')['tokens']
        for r in d['data']:
            i,j=r['i'],r['arm']
            assert ref[j,i,0]==r['tokens'][0] and r['prompt']==rows[i]['text']
            assert tok.decode(r['tokens'],skip_special_tokens=False)==r['output']
            a.setdefault(i,{})[j]=json.dumps(r['output'],ensure_ascii=False).replace('|','&#124;')
        planned=sorted(sum([v['affected']for v in read(R/'audit.json')[key]['diagnostic']],[]))
        assert sorted(a)==planned
        m+=[f"## {key}",'',f"{len(d['data'])} 臂，首位回放全同，首选 logit 最大偏差 {d['peakLogit']:.6g}，幅度误差 {d['peakNorm']:.6g}。",'',
        '|行与物体|原样|撤目标群|等幅|同物换问|同值异物|异值异物|','|---|---|---|---|---|---|---|']
        for i,v in a.items():
            m.append(f"|{i} {rows[i]['name']}|"+'|'.join(v.get(j,'—')for j in [0,task[i]+1,5,6,7,8])+'|')
        m.append('')
    (R/'continuations.md').write_text('\n'.join(m),'utf8')
if __name__=='__main__':
    overlap()
    if 'all'in sys.argv:gen()
