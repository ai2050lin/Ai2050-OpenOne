"""Where does the colour margin change between two physically measured test solutions?"""
from pathlib import Path
from urllib.parse import urlencode
import json
import shutil
import sys
import numpy as np
from pigment_ph_qwen import ROOT, OUT as BASE, ACTIVE, PH, TABLE, native, rows, write_lines, save, read, digest, file_sha, checked_dir, validate_plan
from fresh_flower_review import fp
from vaw_state_colour import Client
from fresh_identity_view import render, PAGE

OUT=BASE/'write';ENTRY=Path(__file__).resolve();METHOD='measured-extract-b39-direct-margin.v1'
WHY='复用真实 pH 原题的末层原场，首次逐坐标核对试液变化后对应色词分差已有多少出现在 B39 的 MLP 之前，多少来自末层写入。'
RULE=dict(contrast='One fixed physical colour contrast per material: at Table 3 pH 10.1 minus at 7.0. Score direction of the alkaline reference relative to the neutral reference in each natural answer; use the single, unspaced, capitalized token for each term, independent of actual answer. Preserve outputs with other capitalizations and words. Both phrasings, all six states per material. Six within-ingredient within-frame differences at the preselected two pHs, dependent observations across two wordings. Do not retroactively change the endpoints. Previous behavioural outputs seen; this is an explanatory audit of old cases. No blind generalization, no reference for masked control arms.',
  decomposition='At the final prompt token use d=(unembed_high-unembed_neutral)*RMSNorm_final.weight / rms(y), with physical token contrasts fixed in advance; rms(y) includes configured eps. For input residual post-attention x and last residual y, give d.x, d.(y-x), exact signed sum of all d.W_down[:,i] times actual native A_i and remainder. Freeze the previous green/gray union of 52 for comparison, never select above-ranked units in this phase. Retain scores for ALL 17408 units and all 36 complete queries. Difference the two actual decompositions including each own final RMS factor. Bookkeeping only, not a separate model forward or intervention. No fractions when there is cancellation. Distinguish simple projection from original logsumexp over token variants.',
  checks='Require exactly one token per declared reference title case. Recover all 11 archived colour-group scores for all 54 answers using the actual BF16 final normalization and output rows (maximum absolute error <=0.15 logit). Compare idealized per-unit sum to measured BF16 MLP residual projection on every one of 36 scored cells, max abs residual <=0.20 logit and signed full closure to 1e-4 before treating those cells as decomposed. Report excluded failures without adding new cutoffs. Compare position labels to parent; only final prompt position. Do not claim a comparison of causal contributions. Scientific limit three material identities, source study without independent panel. CPU only, formal archive parent hashes; 1 GiB incremental local disk.')

def register(token):
    checked_dir(OUT,2**30,operation='冻结提取液末层直接分差复算')
    parent=read(BASE/'closeout.json');w=ROOT/parent['work'];cl=Client(token_file=token);hits=[]
    for key,term in [('method',METHOD),('method','qwen-real-extract-numeric-ph-word.v1'),('q','末层写入'),('q','提取液')]:
        h=cl.request('/runs?'+urlencode({key:term,'limit':40}));hits.append(dict(term=term,total=h['total'],ids=[i['id'] for i in h['items']]))
    assert hits[0]['total']==0 and parent['run'] in hits[1]['ids']
    receipt=cl.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and receipt['receipt_sha256']==parent['receipt']
    hashes=read(BASE/'readback.json')
    source={n:file_sha(w/n) for n in ['questions.jsonl','case_results.jsonl','observed-B39.npz','references.json','protocol.json']}
    assert all(hashes[n]==v for n,v in source.items())
    save(OUT/'history.json',dict(hits=hits,parent=parent,new_validation=WHY,hashes=source))
    proto=read(w/'protocol.json')
    plan=proto|dict(title='数值条件改变后，真实物品色词分差在 B39 的写入前后如何变化？',objective=WHY,criteria=RULE['checks'],hypothesis='题面条件改变时，早先残差和末层 MLP 均可能推动色词分差，即使最后选词相同。',principle=RULE['decomposition'],alternatives=RULE['contrast'],entrypoint_sha256=file_sha(ENTRY),
        analysis=dict(method_version=METHOD,code_sha256=file_sha(ENTRY),scoring_sha256=digest(RULE),selection=dict(rules=RULE,history=file_sha(OUT/'history.json')),required_artifact_roles=['questions','case_results','results','evidence']))
    validate_plan(plan);save(OUT/'protocol.json',plan);check=cl.preflight(plan);save(OUT/'preflight.json',check)
    assert not any(x.get('suggestion')=='reuse_results' for x in check['matches'])
    reg=cl.start(check,'extract-ph-write-'+digest(plan)[:18],'analysis_only',WHY,parent['run']);save(OUT/'registration.json',reg);print(reg['id'],flush=True)
    for src,dest in [(w/'questions.jsonl','questions.jsonl'),(ENTRY,'test.py')]:shutil.copyfile(src,OUT/dest)

def compute():
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    h=read(OUT/'history.json');w=ROOT/h['parent']['work'];rid=read(OUT/'registration.json')['id']
    assert file_sha(ENTRY)==read(OUT/'protocol.json')['entrypoint_sha256'] and all(file_sha(w/n)==sha for n,sha in h['hashes'].items())
    native.F.P.checked_model_snapshot();model=Path(native.F.B.MODEL)
    mapping=read(model/'model.safetensors.index.json')['weight_map'];eps=read(model/'config.json')['rms_norm_eps']
    def tensor(key,indices=None):
        with safe_open(model/mapping[key],framework='pt',device='cpu',backend='pread') as f:
            if indices is None:return f.get_tensor(key)
            shard=f.get_slice(key);return torch.cat([shard[i:i+1] for i in indices])
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    choices=read(w/'protocol.json')['analysis']['selection']['choices']
    contrasts={n:[TABLE[n][PH.index(p)] for p in ('7.0','10.1')] for n in ACTIVE}
    token={}
    for c in sorted({color for pair in contrasts.values() for color in pair}):
        ids=tok.encode(c.title(),add_special_tokens=False);assert len(ids)==1,(c,ids)
        token[c]=ids[0]
    vocabulary=sorted(set(token.values()).union(*choices));at={t:i for i,t in enumerate(vocabulary)}
    unembed=tensor('lm_head.weight',vocabulary);gamma=tensor('model.norm.weight')
    down=tensor('model.layers.39.mlp.down_proj.weight').float()
    refs=read(w/'references.json');assert file_sha(ROOT/refs['candidate_group_file'])==refs['candidate_group_sha']
    groups=read(ROOT/refs['candidate_group_file'])['group_ids'];old_units=sorted(set().union(*groups.values()))
    rs=rows(w/'case_results.jsonl')
    with np.load(w/'observed-B39.npz') as z:
        assert z['ids'].tolist()==[r['case_id'] for r in rs]
        x,y,a=[torch.from_numpy(fp(z[k])) for k in ('post','y','a')]
    rms=torch.sqrt(y.square().mean(1,keepdim=True)+eps)
    # Reproduce the casting order of Qwen3RMSNorm and BF16 output logits.
    yn=(gamma*(y/rms).to(torch.bfloat16)).to(torch.bfloat16)
    logits=(yn.float()@unembed.float().T).to(torch.bfloat16).float()
    pool=torch.stack([logits[:,[at[t] for t in ix]].logsumexp(-1) for ix in choices],dim=-1)
    errors=(pool-torch.tensor([r['color_scores'] for r in rs])).abs().amax(1)
    all_units=[];cases=[];ids=[]
    for j,r in enumerate(rs):
        item=dict(case_id=r['case_id'],material=r['noun'],ph=r['ph'],frame=r['frame'],answer=r['output'],arm=r['arm'],pool_error=float(errors[j]))
        if r['arm']!='full':
            cases.append(item|dict(missing='单线索对照不进入双线索位置的分解。'));continue
        low,high=contrasts[r['noun']]
        d=(unembed[at[token[high]]].float()-unembed[at[token[low]]].float())*gamma.float()/rms[j]
        units=a[j]*(d@down)
        before=float(d@x[j]);update=float(d@(y[j]-x[j]));final=float(d@y[j])
        reconstructed=float(units.double().sum());leftover=update-reconstructed
        valid=bool(errors.max()<=.15 and abs(leftover)<=.20 and abs(final-before-update)<=.0001)
        group=float(units[old_units].double().sum())
        cases.append(item|dict(contrast=[high,low],tokens=[token[high],token[low]],before=before,mlp_update=update,projected_final=final,
            actual_token_margin=float(logits[j,at[token[high]]]-logits[j,at[token[low]]]),all_units=reconstructed,old_52=group,rounding=leftover,valid=valid))
        ids.append(r['case_id']);all_units.append(units.numpy())
    np.savez_compressed(OUT/'unit-writes.npz',ids=ids,unit_indices=np.arange(down.shape[1]),projection=np.stack(all_units))
    write_lines(OUT/'case_results.jsonl',cases)
    selected={(v['material'],v['frame'],v['ph']):v for v in cases if 'before' in v}
    pairs=[]
    for n in ACTIVE:
        for fr in (0,1):
            lo,hi=[selected[n,fr,k] for k in ('7.0','10.1')]
            pairs.append(dict(material=n,frame=fr,contrast=hi['contrast'],raw_answers=[lo['answer'],hi['answer']],valid=lo['valid'] and hi['valid'],
                delta={k:hi[k]-lo[k] for k in ['before','mlp_update','all_units','old_52','rounding','projected_final','actual_token_margin']}))
    s=dict(run=rid,pairs=pairs,scored=len(selected),valid=sum(v.get('valid',False) for v in cases),
           max_pool_error=float(errors.max()),max_rounding=max(abs(v['rounding']) for v in selected.values()),parent=h['parent']['run'])
    save(OUT/'conclusion.json',s)
    npz=np.load(OUT/'unit-writes.npz')
    for j,cid in enumerate(npz['ids'].tolist()):
        v=next(v for v in cases if v['case_id']==cid);assert np.isclose(npz['projection'][j].sum(dtype=float),v['all_units'],atol=.0001)
    npz.close()
    print('checked',s['scored'],s['valid'],s['max_pool_error'],s['max_rounding'],flush=True)
    view(cases,s)

def view(cases,s):
    items=[];phases={'before':'进入末层 MLP 前','mlp_update':'末层 MLP 残差更新','projected_final':'最后残差','old_52':'旧绿灰 52 单元'}
    for r in cases:
        ix=PH.index(r['ph']) if r['ph'] in PH else -1
        points=[[ix,j,r[k],f"{name} · {r[k]:+.6f} logit，{r['contrast'][0]} 减 {r['contrast'][1]}"] for j,(k,name) in enumerate(phases.items())] if r.get('valid') else []
        items.append(dict(id=r['case_id'],name=r['material'] or '物名未给出',aliases=[r['case_id']],points=points,
            text=f"pH {r['ph']} · 问法 {r['frame']+1} · 模型回答 {r['answer']}。"+(r.get('missing') or ('分数复算过门。' if points else '复算存在超差。'))))
    if not any(v['points'] for v in items):
        items.append(dict(id='numeric-audit',name='复算超差',aliases=[],points=[[0,0,s['max_pool_error'],'十一色复算最大误差'],[0,1,s['max_rounding'],'末层投影舍入差']],text='数值门未过，此处仅显示误差。'))
    render(OUT,items,'同一物名在不同试液中的末层写入',['条件序号','分解项','带符号色词分差'])
    page=OUT/PAGE;html=page.read_text('utf8')
    limit=max(abs(p[2]) for item in items for p in item['points'])
    page.write_text(html.replace("cmin:0,cmax:r.source?4:10",f"cmin:{-limit},cmax:{limit}").replace('没有较有把握的肯定色标','该题无通过复算的双线索分解'),'utf8')
    lines=['# 给模型改变试液 pH，末层 MLP 怎样改变色词竞争？','',
        '仅复用上一轮的真实原场。在每种材料上固定两个候选词，即原表 pH 10.1 和 7.0 的两种观察色。取不带前导空格、首字母大写的单 token，检查前者相对后者有多大优势。其他拼写及其他颜色仍可能是模型的最终选择。此处将同一颜色的拼写变体另外用于校准。','',
        '记 x 为末层注意力后的残差，y 为末层 MLP 后残差，d 为两行输出权重之差乘末次归一化权重、除以当前 y 的含 ε 均方根。按同一个 d 计算进入末层前的分差 d·x 和写入 d·(y−x)，两者之和为 d·y。单元 i 的分量为 Aᵢ(d·W_down[:,i])。逐题记录其总和与实际 BF16 更新之间的舍入差，以及用合并拼写重算的分差与原生结果的偏差。每个条件使用自己的最终归一化尺度。该投影用于分账，不是提前停止模型时它会给出的预测。','',
        f"54 题十一色分数的最大复算误差 {s['max_pool_error']:.6f} logit。36 道双线索题中 {s['valid']} 道通过预先规定的数值门。全单元和与实测 MLP 写入的最大差 {s['max_rounding']:.6f} logit。表中列出从 pH 7.0 换到 10.1 的分差变化，正值支持高 pH 参照色。",'',
        '|材料与方向|问法|模型原答|MLP 前|MLP 更新|其中旧 52 单元|最后投影|通过|','|---|---:|---|---:|---:|---:|---:|---|']
    for p in s['pairs']:
        d=p['delta'];lines.append('|'+p['material']+' '+ ' − '.join(p['contrast'])+f"|{p['frame']+1}|"+' → '.join(p['raw_answers'])+''.join(f'|{d[k]:+.3f}' for k in ('before','mlp_update','old_52','projected_final'))+'|'+('是' if p['valid'] else '否')+'|')
    lines+=['','这是原答案已经公开后的三材料复算。两个比较词均未获首选时，分差移动也可能与真实选词不同。个别单元对一个词对有贡献不能证明它在保存这种物体的颜色，或把该投影视为阻断的反事实效应。旧 52 单元原来针对绿灰；对这些不同词对不主张选择性。应在独立来源和新实物上先找到可重复的自然换词，再查状态 token 的来源头和单元 G/U。','',
        '[逐题分解 3D]('+PAGE+') · [逐题原值与缺测](case_results.jsonl) · [逐单元投影](unit-writes.npz)']
    (OUT/'研究结果.md').write_text('\n'.join(lines)+'\n','utf8')

if __name__=='__main__':
    if sys.argv[1]=='freeze':register(sys.argv[2])
    else:compute()
