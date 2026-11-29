"""Independently check the trial and build a per-token replay from saved native BF16 values."""
from collections import Counter
import base64
import json
from pathlib import Path
import numpy as np
from unaided_colour_memory import D,ROOT,MODEL,COLORS,lines,read,save
from unaided_colour_score import matrices
from fresh_identity_view import PAGE

def review():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    q=lines(D/'questions.jsonl');r=lines(D/'case_results.jsonl');s=read(D/'conclusion.json');native=read(D/'native.json')
    ids,X=matrices();assert ids==[v['case_id'] for v in q]==[v['case_id'] for v in r]
    # Round-to-nearest-even from float32; independent CPU check of the saved native residual.
    bits=(X['before20']+X['write20']).view(np.uint32)
    rounded=((bits+0x7fff+((bits>>16)&1))>>16)<<16
    assert np.array_equal(rounded.view(np.float32),X['after20'])
    selected=['name_B20','last_embedding','mean_embedding'];verified=0
    for f in (0,1):
        tr=[i for i,v in enumerate(q) if v['frame']!=f and v['stage']=='fit'];te=[i for i,v in enumerate(q) if v['frame']==f and v['stage']=='eval']
        for key,mat in zip(selected,(X['after20'][:,1],X['embed'][:,1],X['span_mean'])):
            a,b=mat[tr].astype(float),mat[te].astype(float);center=a.mean(0)
            a-=center;b-=center
            a/=np.maximum(np.linalg.norm(a,axis=1)[:,None],1.e-10);b/=np.maximum(np.linalg.norm(b,axis=1)[:,None],1.e-10)
            labels=np.eye(len(COLORS))[[COLORS.index(q[i]['expected']) for i in tr]];prior=labels.mean(0)
            u,sv,vt=np.linalg.svd(a,full_matrices=False)
            pred=((b@vt.T)*(sv/(1+sv**2)))@(u.T@(labels-prior))+prior
            assert [COLORS[k] for k in np.argmax(pred,1)]==[r[i]['predictions'][key] for i in te];verified+=len(te)
        x=s['heldout'][f]
        assert sum(r[i]['correct'] for i in te)==x['correct'] and sum(r[i]['word'] in COLORS for i in te)==x['format']
    items=[];scanmax=0;checks={}
    for i,(source,answer) in enumerate(zip(q,r,strict=True)):
        toks=answer['generated_ids'];eos=toks[-1] in native['eos']
        assert toks[0]==answer['first_id'] and eos==answer['eos'] and answer['output']==tok.decode(toks[:-1] if eos else toks,skip_special_tokens=False)
        assert source['input_ids']==tok(source['actual_input'],add_special_tokens=False).input_ids
        pos=source['sites'][1];pred=answer['predictions']
        row=dict(id=ids[i],name=source['noun'],expected=source['expected'],stage=source['stage'],frame=source['frame'],prompt=source['prompt'],
            pos=pos,token=source['input_ids'][pos],prediction=pred and pred['name_B20'],output=answer['output'],eos=eos)
        for key in ('before20','write20','after20'):
            col=X[key][i,1];scanmax=max(scanmax,float(abs(col).max()))
            row[key]=base64.b64encode((col.view(np.uint32)>>16).astype('<u2').tobytes()).decode()
        if pred and source['frame']==0:
            tag='correct' if answer['correct'] else 'error'
            if tag not in checks:
                checks[tag]=dict(id=ids[i],token=row['token'],name=row['name'],coordinate=1831,
                    values={k:float(X[k][i,1,1831]) for k in ('after20','write20','before20')})
        items.append(row)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    page=Path(__file__).with_name('unaided_colour_replay.html').read_text('utf8').replace('/*PLOT*/',lib.read_text('utf8'))
    data=json.dumps(dict(items=items,scale=scanmax),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (D/PAGE).write_text(page.replace('__DATA__',data)+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text('utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(D/'view-check.json',dict(items=len(items),checks=checks,page=PAGE))
    save(D/'lookup.json',[dict(id=v['id'],name=v['name'],aliases=[],measured=True) for v in items])
    pad_control=[]
    for f in (0,1):
        groups={}
        for i,row in enumerate(q):
            if row['frame']==f:groups.setdefault(len(row['input_ids']),[]).append(i)
        mx=max(float(np.max(np.ptp(X['after20'][ix,0],axis=0))) for ix in groups.values())
        pad_control.append(dict(frame=f,groups=len(groups),length_counts={k:len(v) for k,v in groups.items()},max_span_same_length=mx))
    save(D/'validation.json',dict(redecoded=len(r),tokenized=len(q),native_residual_values=int(rounded.size),pad_control=pad_control,
        independent_SVD_predictions=verified,gold_reference='CoDa human distribution; its modal colour on qualifying objects',
        note='No following question is visible to the last subject token or period. Membership and colour labels were external.'))
    methods=list(s['heldout'][0]['methods'])
    table='\n'.join('|'+k+'|'+'|'.join(f"{v['methods'][k]['hits']}/{v['eval_n']}（{v['methods'][k]['family_accuracy']:.1%}）" for v in s['heldout'])+'|' for k in methods)
    b=s['heldout']
    text=f"""# 没有档案时，物名刚读完，模型里已经能读出典型色吗？

本地 Qwen3-14B 原生 BF16 实测。参照来自 CoDa 的人类典型色判断。只选单一典型色、众数份额至少一半的无显性色名对象，读的是文字中的概念。单件实物当时的颜色没有输入。排除项记录在 excluded.jsonl。旧研究已有这些物名的其他问法，本次增量是新提示中提问前的原生位置、词嵌入基线以及整家族跨问法检验。两个问题均先提到物名，此时读者和模型尚未看到颜色指令。随后要求模型自行生成一个英语基本色词，完整解码至结束符，最多八步。

共 {s['objects']} 种物品、{s['prompts']} 道题。按共享末词或首个名词义项的直接上位类连成家族，两问总在同一侧。90 种用于训练读出，85 种留出，分别为 {s['fit_families']} 和 {s['eval_families']} 个家族。例如 fit 的问法一只用于预报 eval 的问法二，反向再算一次。固定预报目标为人类众数色。词类和相似词形仅用训练侧的参照。线性读出先减训练均值并归一化，用单位岭惩罚。所有部位用相同拟合方法；物名前、末 token、紧接的句号和答案前位置分别存档。

|留出读出|问法一命中（家族等权）|问法二命中（家族等权）|
|---|---|---|
{table}

name_B20 表示第 21 个块的 MLP 写入后、物名末 token 的完整 5,120 维残差。before_MLP 和 MLP_write 分别为写入之前的残差及本层实际写回向量。following_period 是名字后的同一个句号，asked_B39 是已经看到问题的回答位置。后者属于回答侧读出。mean_embedding 是全物名 token 静态嵌入的均值。last_embedding 只看名字的最后一个 token。

完整自由回答与人类典型色一致为 {b[0]['correct']}/85、{b[1]['correct']}/85；只按是否自然结束且为基本色词，分别为 {b[0]['format']}/85、{b[1]['format']}/85。行为门{'通过' if s['behavior_pass'] else '未通过'}。在两问及五个基线中取家族命中率增益的最小值为 {s['minimum_point_gain']:+.2%}；整家族配对重抽 10,000 次，其同时单侧 95% 下界为 {s['simultaneous_lower']:+.2%}。冻结解码门{'通过' if s['primary_decode_pass'] else '未通过'}。指标以对象家族为单位，仅是此快照和这套未给答案的问法；现有切分不保证模型训练时未见过这些对象，也不保证它们没有更远的亲缘关系。

逐题例子如下。人类参照、提问前 B20 读出和原模型生成分别列出，保留错例。

|物体|问法|人类典型色|B20 解码|模型输出|
|---|---:|---|---|---|
"""
    seen=set()
    for row in sorted((x for x in r if x['stage']=='eval' and x['frame']==0),key=lambda x:x['noun']):
        pattern=(row['correct'],row['predictions']['name_B20']==row['expected'])
        if pattern not in seen:
            seen.add(pattern);text+=f"|{row['noun']}|1|{row['expected']}|{row['predictions']['name_B20']}|{row['output'].strip()}|\n"
    text+="""
从固定权重在物名处得到可读信号，与证明哪个参数存着对应事实之间，还缺原模型的选择性因果检验。物名的首义项、英语词形、词频、大类内部共性和训练文本中的搭配都可能提供颜色信息。静态读出和提示后的完整生成具有不同的监督和难度。单次读取状态不能确定上游是注意力还是 MLP 形成了该信号。当前研究没有新增参数级或神经元因果边；外部人类典型色、模型内部原态、从原态拟合的映射保持各自证据层级。
"""
    neg='、'.join(f"{v['methods']['before_name']['hits']}/{v['eval_n']}" for v in b)
    text+=f"两种问法物名前的 token 前缀逐项相同。混合左侧填充长度时，此处 B20 坐标相对首题的最大绝对差为 {s['technical']['0']['before_name_max_abs']}、{s['technical']['1']['before_name_max_abs']}。按相同输入长度分层，该位置任一坐标在组内的最大范围为 {pad_control[0]['max_span_same_length']}、{pad_control[1]['max_span_same_length']}。物名前的负对照读出分别命中 {neg}。此处变化不能解释为提前获知了物名。\n"
    if s['next_independent_causal_eligible']:
        text+='两项门皆过，下一步在独立近类异色及新问法预报效果，再比较物名末位置的 MLP 写入与后续重读，做实际等幅对照和同题恢复。\n'
    else:
        text+='至少一项冻结门未过，不对筛出的正确个案做确认性干预。下一轮优先分开检验问前是否已经激活具体颜色词、以及颜色关联能否在提出问题后才形成；先比较同一物名的非颜色请求和不同阶段，在新的独立组复验，用等预算读出与词嵌入、类别及随机单元比较。已有选词组的因果作用仍限于原研究。\n'
    text+=f'\n运行 {s["run"]}。独立以奇异值分解复算 {verified} 个冻结预测，复核 {len(q)} 道输入分词、自然生成、结束符和 B20 写入。原生 BF16 四位置数据及锁定色标的回放均按题 ID 对齐。[逐题原值与 3D]({PAGE}) · [全体实际回答与反例](case_results.jsonl) · [CoDa 发布者](https://huggingface.co/datasets/corypaik/coda)\n'
    (D/'研究结果.md').write_text(text,'utf8')

if __name__=='__main__':review()
