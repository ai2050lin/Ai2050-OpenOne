"""Verify complete outputs and archived native fields before building per-case replay."""
from pathlib import Path
from collections import Counter
import json
import sys
import numpy as np
from pigment_ph_qwen import ROOT, OUT, ACTIVE, PH, TABLE, normalize, summarize, native, rows, save, read, file_sha
from fresh_flower_review import fp

PAGE='提取液条件选词-3D.html'

def review(w):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    r=rows(w/'case_results.jsonl');qs=rows(w/'questions.jsonl');s=read(w/'conclusion.json')
    assert summarize(r)==s['panels'] and len(r)==len(qs)==54
    model=Path(native.F.B.MODEL);tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    stop=read(model/'generation_config.json')['eos_token_id'];stop={stop} if isinstance(stop,int) else set(stop)
    ref=read(w/'references.json');groups=read(ROOT/ref['candidate_group_file'])
    assert file_sha(ROOT/ref['candidate_group_file'])==ref['candidate_group_sha']
    units=sorted(set().union(*groups['group_ids'].values()));assert len(units)==52
    coords=list(range(0,5120,256));items=[];steps=0;verified=0;limits={};hashes={}
    hp='positions.npz';bp='observed-B39.npz'
    for name in [hp,bp]:hashes[name]=file_sha(w/name)
    emb='model.embed_tokens.weight';shard=read(model/'model.safetensors.index.json')['weight_map'][emb]
    with safe_open(model/shard,framework='pt',device='cpu',backend='pread') as weights,np.load(w/hp) as h,np.load(w/bp) as b:
        hs=h['hs'];tid=h['token_ids'];pos=h['positions']
        assert h['ids'].tolist()==b['ids'].tolist()==[q['case_id'] for q in qs]==[v['case_id'] for v in r]
        assert hs.shape==(54,41,3,5120) and hs.dtype==np.uint16 and np.array_equal(hs[:,40,2],b['y'])
        assert all(b[k].shape==(54,17408) and b[k].dtype==np.uint16 for k in ('g','u','a'))
        limits['hs']=float(max(abs(fp(block)).max() for block in hs));short={}
        for k in ('g','u','a'):
            all_values=fp(b[k]);limits[k]=float(abs(all_values).max());short[k]=all_values[:,units]
        embeddings=weights.get_slice(emb);seen={}
        for i,(q,v) in enumerate(zip(qs,r)):
            p=pos[i].tolist();ids=tid[i].tolist()
            assert q['landmarks']==p and [q['input_ids'][a] for a in p]==ids and q['prompt']==v['input']
            assert list(tok(q['actual_input'],add_special_tokens=False).input_ids)==q['input_ids']
            for j,token in enumerate(ids):
                if token not in seen:seen[token]=embeddings[token:token+1].contiguous().view(torch.uint16).numpy()[0].copy()
                assert np.array_equal(seen[token],hs[i,0,j]);verified+=1
            gen=v['generated_ids'];assert gen[0]==v['first_token_id'] and (gen[-1] in stop)==v['eos'] and not stop.intersection(gen[:-1])
            assert tok.decode(gen[:-1] if v['eos'] else gen,skip_special_tokens=False)==v['output']
            assert v['word']==normalize(v['output'].strip().casefold() if v['eos'] else None)
            steps+=len(gen)
            items.append(dict(id=q['case_id'],name=q['noun'] or '物名未给出',taxon='pH '+(q['ph'] or '未给出'),family='水提取液',stage='实测',
                form=q['arm'],frame=q['frame'],prompt=q['prompt'],expected=q['expected'] or '无 · 单线索对照',answer=v['output'],step_ids=gen,
                row=i,hp=hp,bp=bp,pos=p,tokens=ids,token_text=[tok.decode([t]) for t in ids],
                hs=fp(hs[i][:,:,coords]).tolist(),field={k:short[k][i].tolist() for k in short}))
    for n,values in TABLE.items():
        if n in ACTIVE:continue
        for ph,refword in zip(PH,values):
            reason='原料名称含显式色词。' if n=='violet cabbage' else '原研究采用醇提，且原花色限定或记载不一致。'
            items.append(dict(id=f'reference/{n}/{ph}',name=n,taxon='pH '+ph,family='实物记录',frame=0,form='实物',stage='仅参照',prompt='原研究表 3，试液条件 pH '+ph,expected=refword,answer=None,missing=reason))
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';ff=ROOT/'frontend/node_modules/fflate'
    template=Path(__file__).with_name('fresh_flower_review.html').read_text('utf8')
    template=template.replace('真实植物的颜色选词','植物提取液的实录颜色与模型选词').replace('物名后一 token','pH 字段末 token').replace('物名末 token','原料字段末 token')
    data=dict(items=items,limits=limits,hashes=hashes,coords=coords,units=units)
    html=template.replace('/*PLOT*/',lib.read_text('utf8')).replace('/*FFLATE*/',(ff/'umd/index.js').read_text('utf8')).replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    (w/PAGE).write_text(html+'<template>'+(lib.with_suffix('.js.LICENSE.txt').read_text('utf8')+(ff/'LICENSE').read_text('utf8')).replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'lookup.json',[dict(id=i['id'],name=i['name'],condition=i['taxon'],measured='hs' in i) for i in items])
    ex=items[0];save(w/'view-check.json',dict(page=PAGE,id=ex['id'],n=len(items),missing=items[-1]['id'],initial=ex['hs'][40][2][0],g=ex['field']['g'][0],unit=units[0],bp=bp,hp=hp,steps=steps,attested_embeddings=verified))
    memo(w,r,s,steps,verified)

def memo(w,rr,s,steps,verified):
    lines=['# 给出物名和溶液条件后，Qwen 能说对实测颜色吗？','',
       '核对 Thomas 2018 原论文表 1、2、3，按七种提取液与六个已记录试液 pH 配对，共 42 个实物条件。只将名称无色词、同为水提的甜菜根、姜黄粉和指甲花叶纳入模型测试。每种材料的六个条件都保留。其余四种逐项可查，页面显示未采集原场的原因。参考是研究者记录的颜色；未取得逐位观察者投票或各物体的重复编号。','',
       '本地 Qwen3-14B 以 BF16 自由生成。两种问法分别有 18 道完整原题，另有 3 道隐去 pH、6 道隐去原料的实际问题，共 54 道。单线索对照复用同一个原始回答给对应格评分。原题不提供色词选项。相邻两条件的参照不同，只有两端都答对才计入正确换色。参照相同的相邻条件也以两端都正确为准。','',
       '|问法|给物名及 pH|只给物名|只给 pH|两端均报对的换色对|两端均报对的同色对|','|---|---:|---:|---:|---:|---:|']
    for f,t in s['panels'].items():
        lines.append('|'+str(int(f)+1)+'|'+ '|'.join(f'{k}/18' for k in t['correct_total_ingredient_ph'])+'|'+'|'.join('/'.join(map(str,t[k])) for k in ('correct_adjacent_switch','correct_adjacent_stable'))+'|')
    lines+=['','|水提原料|试液 pH，按顺序|作者记录的色词（归并色调形容词）|问法一实际输出|问法二实际输出|','|---|---|---|---|---|']
    for n in ACTIVE:
        rs=[v for v in rr if v['noun']==n and v['arm']=='full']
        answers=[' → '.join(v['output'].strip().replace('|','／') for v in rs if v['frame']==i) for i in (0,1)]
        lines.append('|'+n+'|'+' / '.join(PH)+'|'+' → '.join(TABLE[n])+'|'+'|'.join(answers)+'|')
    lines+=['','具体反例按材料与问法独立保留。紫罗兰色按 purple 对齐，magenta 单列。完整原词、输出 token、结束标记和第一步候选色分数保存在逐题结果。表中使用的是提取液加入前的试液 pH；六种试液的化学组成也有变化，不能据此估计 pH 单独造成的效应或断言模型学会了色素化学。材料的原始参照已在设计前见过，三种材料没有独立的家族留出。两种措辞不是两次独立的实物测量。','',
       f'可视化中，物名和 pH 记录到各自最后一个 token，另保留回答起点。已将 {verified} 个位置的原生嵌入与本机词嵌入表逐位相核，每题最后残差与生成路径一致，并从 {steps} 个输出 token 还原完整作答。位置场为 41 个状态 × 3 处 × 5,120 坐标，回答起点有 B39 全部 17,408 个 G、U 和门控乘积。52 个旧绿灰候选仅用于原值导航。本轮未达到每个面板 12 个独立家族的条件，未检验注意力头至单元的因果边。此前末层绿灰因果范围仍为 39 种常见物类。','',
       '在题目层面，比较 S(物名,pH)、S(物名,缺省) 和 S(缺省,pH)，其中 S = 完整生成命中原作者色名的格数 / 18。单因素对照可揭示模型依赖何种线索。两种线索一起给出所得命中率以及一条路径的活动原值，仍须由未见条件上的预测和原模型干预连接起来。下一步应优先寻找独立测定的状态、可核对的制备条件与色名复测；保留没有精确复现和个体差异的样品。','',
       '[54 道原题与可点选原值的 3D 回放]('+PAGE+') · [逐题回答](case_results.jsonl) · [Thomas 原始论文表 3](https://ijcrt.org/papers/IJCRT1134587.pdf)']
    (w/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('verified embeddings',verified,'generated tokens',steps,flush=True)

if __name__=='__main__':review(Path(sys.argv[1]).resolve())
