"""Independent replay checks for the bilingual free generation and native same-prefix fields."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import base64
import json
import numpy as np
from unaided_bilingual_colour import OUT,ROOT,MODEL,LANGS,read,save,lines,file_sha
from unaided_colour_aliases import WORDNET
import unaided_colour_score as fields
from fresh_identity_view import PAGE

def render(work):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(work/'questions.jsonl');ans=lines(work/'case_results.jsonl')
    native=read(work/'native.json');s=read(work/'conclusion.json');pairs=read(work/'pairs.json')
    source=read(work/'alias-pairs.json');tech=read(work/'history.json')['technical_retry']
    assert tech['questions']==file_sha(work/'questions.jsonl')
    with patch.object(fields,'D',work):ids,x=fields.matrices()
    assert ids==[r['case_id'] for r in qs]==[r['case_id'] for r in ans]
    truth=(x['before20']+x['write20']).view(np.uint32)
    rounded=((truth+0x7fff+((truth>>16)&1))>>16)<<16
    assert np.array_equal(rounded.view(np.float32),x['after20'])
    fs=('before20','write20','after20','after39')
    for k in fs:
        assert np.array_equal(x[k][::2,:,:][:,:2],x[k][1::2,:,:][:,:2]),k
    checks=[];items=[]
    for i,(q,r) in enumerate(zip(qs,ans,strict=True)):
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        end=r['generated_ids'][-1] in native['eos'];codes=r['generated_ids'][:-1] if end else r['generated_ids']
        assert end==r['eos'] and tok.decode(codes,skip_special_tokens=False)==r['output']
        row=dict(id=q['case_id'],prompt=q['prompt'],attr=q['language'],name=q['noun'],frame=q['frame'],expected=q['expected'],raw=r['output'],ended=end,
            label=(r['hue']+' / '+r['output_language'] if r['hue'] else r['reason']),tokens=[q['input_ids'][j] for j in q['sites']],pos=q['sites'],fields={})
        for k in fs:
            bits=(x[k][i].view(np.uint32)>>16).astype('<u2')
            row['fields'][k]=[base64.b64encode(v.tobytes()).decode() for v in bits]
        items.append(row)
        if i in (0,len(qs)-1):
            for pos,k in enumerate(fs):checks.append(dict(id=q['case_id'],field=k,position=pos,token=row['tokens'][pos],coordinate=1831,value=float(x[k][i,pos,1831])))
    scale=max(float(abs(x[k]).max()) for k in fs)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('unaided_bilingual_view.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8'))
    payload=json.dumps(dict(items=items,scale=scale),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (work/PAGE).write_text(page.replace('__DATA__',payload)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>','utf8')
    save(work/'lookup.json',[dict(id=r['id'],name=r['name'],aliases=[],measured=True) for r in items])
    save(work/'view-check.json',dict(page=PAGE,n=len(items),scale=scale,name=items[0]['name'],checks=checks))
    for cell in s['cells']:
        g=[r for r in ans if r['frame']==cell['frame'] and r['language']==cell['language']]
        assert cell['format']==sum(r['output_language']==r['language'] for r in g)
        assert cell['hit']==sum(r['output_language']==r['language'] and r['hue']==r['reference'] for r in g)
    expected=[];observed=[]
    for frame in (0,1):
        en,zh=([r for r in ans if r['frame']==frame and r['language']==l] for l in LANGS)
        valid=lambda a,b:a['output_language']=='English' and b['output_language']=='Chinese' and a['hue']==b['hue']
        observed.append(sum(valid(a,b) for a,b in zip(en,zh,strict=True)))
        expected.append(sum(valid(a,b) for a in en for b in zh)/len(en)**2)
        assert sum(a['hit'] and b['hit'] for a,b in zip(en,zh,strict=True))==s['both_correct'][frame]
    assert observed==s['same'] and max(abs(a-b) for a,b in zip(expected,s['permutation_expected']))<.02
    with ZipFile(WORDNET/'wordnet.zip') as zipf:(work/'wordnet-license.txt').write_bytes(zipf.read('wordnet/LICENSE'))
    save(work/'validation.json',dict(inputs=len(ans),same_prefix_pairs=len(qs)//2,prior_positions=2,raw_redecoded=len(ans),b20_exact=int(truth.size),
        analytic_permutation_expected=expected,observed_same=observed,earlier_pre_gpu_failure=tech,provenance=s['provenance']))
    reasons=Counter(reason for e in source['edges'] for reason in e['reasons'])
    text=['# 同一个物名，用英语和中文回答，模型能否保留同一种颜色？','',
        '本机 Qwen3-14B 原生 BF16 CUDA。20 个已曝光的发现家族，80 道新提示。每次都用英文给出相同物名、询问典型色，同一对只替换 English 或 Chinese 这一个 token。输入无参照色、示例、选项、档案或图像。直接问法和长句问法的要求分别固定。模型自由生成到自然结束或 16 token。', 
        '','人类典型色来自原 CoDa 调查。先遮蔽目标，从完整答词按冻结英汉词表提取颜色和语言，再与参照比较。单词后句点和已登记的引号等不影响内容评分。完整句、细分色词、混合色、错用语言、截断均保留原文。', 
        '', '|问法|答词语言|自然结束|按指定语言给出单一基本色词|答中参照色|单格过门|','|---|---|---:|---:|---:|---|']
    for c in s['cells']:
        n=c['n'];text.append(f"|{c['frame']+1}|{c['language']}|{c['eos']}/{n}|{c['format']}/{n}|{c['hit']}/{n}|{'通过' if c['passed'] else '未过'}|")
    text+=['','|问法|中英文同色|两语言均答对|两语言同错|跨物名错配预计同色率|校正 p|','|---|---:|---:|---:|---:|---:|']
    for f in (0,1):
        text.append(f"|{f+1}|{s['same'][f]}/20|{s['both_correct'][f]}/20|{s['same_wrong'][f]}/20|{expected[f]:.1%}|{s['p_adjusted'][f]:.4f}|")
    text+=['',f"冻结的发现行为门{'通过' if s['discovery_gate'] else '未过'}。单格阈值为自然结束率至少 90%、指定语言基本词格式至少 85%、参照色命中至少 65%；每种句式双语同对至少 60%。同色率 = 合法的两种语言输出同一颜色的配对数 / 全部物名数。用同一个随机次序跨物名打乱中文答词，保留词频和两种问法的对应关系，共 1999 次，用两问法中最大的中心化统计量校正。40 对在提及回答语言之前的两个位置，B20 和 B39 预定字段逐值相同，B20 残差加法以原精度复算一致。",
        '', '以下按原始顺序保留同对、异色、同错或格式未识别的实例；逐题文件包含所有反例。','',
        '|物名|问法|人类参照|英文要求下的原答|中文要求下的原答|','|---|---|---|---|---|']
    chosen=[]
    for pred in [lambda r:r['both_correct'],lambda r:r['same_wrong'],lambda r:not r['same']]:
        chosen.extend([r for r in pairs if pred(r)][:3])
    for r in chosen:
        safe=lambda v:v.replace('|','／').replace('\n',' ')
        text.append(f"|{r['noun']}|{r['frame']+1}|{r['expected']}|{safe(r['english'])}|{safe(r['chinese'])}|")
    yellow={}
    for f in (0,1):
        for lang in LANGS:
            group=[r for r in ans if r['frame']==f and r['language']==lang and r['hue']=='yellow' and r['format_ok']]
            yellow[f,lang]=[r['noun'] for r in group if r['reference']!='yellow']
    common=sorted(set(yellow[0,'Chinese']) & set(yellow[1,'Chinese']))
    text+=['',f"事后核对黄色答词。人类典型色为黄的物品只有一件。两种问法在中文要求下，另外有 {len(yellow[0,'Chinese'])}、{len(yellow[1,'Chinese'])} 件非黄色参照物被答成黄；英语要求下为 {len(yellow[0,'English'])}、{len(yellow[1,'English'])} 件。两种问法反复出现的是 {', '.join(common)}。这个现象可作为下一轮发现材料上的竞争解释，但尚不能判断是词频、翻译还是对象本身的歧义。灰褐色及 silver 是真实输出，在冻结的 11 基本色单词计分中保留原文且不给命中。"]
    text+=['',f"37 个潜在新物名按预先审查的近类别列出 {len(source['edges'])} 对，其中 {sum(len(set(e['colours']))==2 for e in source['edges'])} 对典型色不同，全部材料条件同时通过的有 {len(source['local_candidates'])} 对。重合的失败原因包括 "+'、'.join(f'{k} {v} 对' for k,v in reasons.items())+'。这些计数只覆盖本轮人工划定的类别和归档 WordNet 词义，未把词典缺项当作自然语言中没有别名。',
        '', '材料缺口具体在所指和独立身份。花卉需要固定到同一开花阶段、同一部位并有可靠的第二个物名。食物粉末需要分别核实粉末和饮品，并补不带色彩提示的别名。瓢虫与蝗虫有红绿对照潜力，但瓢虫翼鞘和斑点、蝗虫和树木的词义，以及已测别名仍需核清。冻结的确认门需要 24 对；本次双语试跑没有占用或打开确认材料。',
        '', '研究含义限于开放式行为。中英文词形不同仍能稳定答出同色时，可将物体关联的内容与说出哪个词作为两个后续检验目标。翻译或两套相互协调的词汇知识同样能造成这种结果。下一步优先在独立物名上确认，同时在保持英文或中文输出要求各自不变时检验物名位置写入与答前重新读取。直接定位存储位置仍需要原模型中的选择性阻断、等幅对照与恢复。本轮实际因果干预为零。', 
        '',f"运行 {s['run']}。首次启动 {tech['run']} 因脚本复制后无法解析依赖路径，在模型加载之前中断，已保留中心失败回执。修正后的原题文件与首次冻结逐字节相同。科研证据只计成功运行的一组实际提示。执行正式查重、freeze、run_bilingual_colour、原生 BF16 复算、浏览器点击核对和正式中心逐件读回。对于当前发现家族不能作独立确认；没有逐神经元值和参数级存储数据。", 
        '',f'[逐题原始轨迹与 3D]({PAGE}) · [完整回答和评分](case_results.jsonl)']
    (work/'研究结果.md').write_text('\n'.join(text)+'\n','utf8')

if __name__=='__main__':render(Path(read(OUT/'work.json')['work']))
