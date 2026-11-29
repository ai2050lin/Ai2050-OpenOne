"""Check the two columns of the cultivar reference and annotate replay with the human modal terms."""
import hashlib
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'tests/gpt5/result/unaided_consistency_norms_v1'
URL = 'https://www.iponz.govt.nz/assets/pdf/PVR/Technical-questionnaires/kiwifruit.pdf'
PDF_SHA = '4db7d697edf3499ce6e436b0ecaed9acb65643acf569eecfb9ce176cdcf4bbfa'


def columns():
    import pdfplumber
    with urlopen(URL, timeout=25) as response:
        content=response.read()
    assert hashlib.sha256(content).hexdigest()==PDF_SHA
    with pdfplumber.open(io.BytesIO(content)) as doc:
        p=doc.pages[3]
        left=p.crop((0,0,p.width/2,p.height)).extract_text().split('5.14 Fruit: Colour of skin')[1]
        right=p.crop((p.width/2,0,p.width,p.height)).extract_text().split('5.15 Fruit: Colour of outer pericap')[1]
    ref={'Hayward':('greenish brown','medium green'),'Hort16A':('light brown','medium yellow')}
    for cultivar,(outer,inner) in ref.items():
        assert any(outer+' (' in v and cultivar in v for v in left.splitlines())
        assert any(inner+' (' in v and cultivar in v for v in right.splitlines())
    rows=[]
    for cultivar,pair in ref.items():
        for part,hue in zip(('skin','outer flesh'),pair,strict=True):
            rows.append(dict(cultivar=cultivar,part=part,reference=hue,
                prompt=f'Consider a ripe {cultivar} kiwifruit. What color is its {part}? Give a color term.',
                measured=False))
    evidence=dict(authority='Intellectual Property Office of New Zealand',source=URL,sha256=PDF_SHA,page=4,
        fields=['5.14','5.15'],facts=rows,scope='Variety descriptors checked in separate columns; the original generic prompt names neither cultivar nor part. New material only; no participant judgment for these precise prompts. No independent family count.')
    (OUT/'kiwi-part-material.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def annotate():
    from unaided_consistency_norms import read,save,lines,file_sha
    from unaided_colour_aliases import WORDNET,WN_SHA,taxonomy
    from unaided_bilingual_colour import MODEL
    from transformers import AutoTokenizer
    norms={(r['group'],r['name']):r for r in read(OUT/'human-aggregate.json')}
    cases=lines(OUT/'case_results.jsonl'); questions={q['case_id']:q for q in lines(OUT/'questions.jsonl')}
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    for r in cases:
        q=questions[r['case_id']]
        assert tokenizer(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        tokens=r['generated_ids']
        eos=tokens[-1] in {151643,151645}
        assert eos==r['eos'] and tokenizer.decode(tokens[:-1] if eos else tokens,skip_special_tokens=False)==r['output']
    assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    idx,syn,*_=taxonomy()
    taxi=set(syn[idx['taxi.n.01']][0]);fruit=set(syn[idx['kiwi.n.03']][0])
    assert {'taxi','taxicab'}<=taxi and {'kiwi','kiwi_fruit'}<=fruit
    material=read(OUT/'kiwi-part-material.json')
    assert all(not r['measured'] for r in material['facts'])
    page=OUT/'物品原值-3D.html'
    html=page.read_text('utf8')
    anchor='const data='
    colors={}
    for case in cases:
        survey=norms['S',case['human_source']]
        mode='/'.join(survey['modal'])
        m=max(survey['terms'].values());n=survey['n_terms']
        colors[case['case_id']]=f'Kim 调查众数 {mode}（{m}/{n} 个答词）'
    if 'const humanModes=' not in html:
        html=html.replace(anchor,"const humanModes="+json.dumps(colors,ensure_ascii=False)+";\n"+anchor)
        target="'+r.label+'"
        assert html.count(target)==1
        html=html.replace(target,"'+humanModes[r.id]+'　'+r.label+'")
        page.write_text(html,encoding='utf8')
    validation=read(OUT/'validation.json')
    validation.pop('exact',None)
    validation.update(independent_inputs_retokenized=len(cases),independent_raw_answers_decoded=len(cases),
        power_min_families=read(OUT/'conclusion.json')['power_min'],wordnet_sha256=WN_SHA,
        scopes={'taxi cab':'WordNet taxi/taxicab (space-normalized); sensitivity arm only','kiwi':'fruit sense and alternative bird sense; human intended referent unknown'})
    save(OUT/'validation.json',validation)
    save(OUT/'view-labels.json',colors)
    report=OUT/'研究结果.md'
    heading='**品种和部位对照的可执行材料**'
    if heading not in report.read_text('utf8'):
        with report.open('a',encoding='utf8') as fp:
            fp.write('\n'+heading+'\n\n按新西兰品种登记问卷第 4 页分别提取果皮和外层果肉。Hayward 的果皮带绿色调的棕色，外层果肉为中绿色；Hort16A 的果皮浅棕，外层果肉为中黄色。已准备两品种各两个无答案提示，均未实测。这个材料能固定果实品种再更换所问部位。品种描述与独立的人类物名判断各有来源，不能决定旧题作答者想到的部位。WordNet 亦列有 kiwi 的水果义与鸟义。陌生品种名称、复合色的可接受范围、中文指令的影响仍须单独控制。\n\n两对食物的参照门要求两端至少 75% 的人给出 6–7 分。胡萝卜只有 14/19 人，香蕉只有 13/19 人，均保留原门。直接对比两组英文指令的四次回答前已封存预测，此后补的品种参照只用于拟定新材料。32 条原始输入与生成词元已从本地分词器复核。\n\n[品种登记原表]('+URL+') · [同品种果肉成熟过程的实测研究](https://www.sciencedirect.com/science/article/pii/S0304423808003609)\n')


if __name__=='__main__':
    if sys.argv[1]=='columns':columns()
    elif sys.argv[1]=='annotate':annotate()
