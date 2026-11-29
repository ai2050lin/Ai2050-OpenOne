"""Verify cohort identity, native embeddings, final residuals and every emitted token."""
import json,sys
from pathlib import Path
import numpy as np
from fresh_flower_qwen import ROOT,MATERIAL,F,rows,read,save,file_sha,evaluate,COLORS

PAGE='物种选词-3D.html'
def fp(u):return (u.astype(np.uint32)<<16).view(np.float32)

def assess(w, evaluate_records=evaluate, report_writer=None):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    rr=rows(w/'case_results.jsonl');qs=rows(w/'questions.jsonl');qm={q['case_id']:q for q in qs};rm={r['case_id']:r for r in rr}
    cfg=read(w/'protocol.json')['analysis']['selection'];s=read(w/'conclusion.json');assert s['state']=='completed' and qm.keys()==rm.keys()
    tok=AutoTokenizer.from_pretrained(F.B.MODEL,local_files_only=True);eos=read(Path(F.B.MODEL)/'generation_config.json')['eos_token_id'];eos=set(eos if isinstance(eos,list) else [eos])
    units=cfg['units'];coords=list(range(0,5120,256));caches={};hashes={};steps=0;decoded={};limits={k:1.e-6 for k in ('hs','g','u','a')};verified=0
    embed='model.embed_tokens.weight';model=Path(F.B.MODEL);shard=read(model/'model.safetensors.index.json')['weight_map'][embed]
    with safe_open(model/shard,framework='pt',device='cpu',backend='pread') as weights:
        emb=weights.get_slice(embed)
        for active in ('discovery','confirm'):
            observed=[r for r in rr if 'output' in r and qm[r['case_id']]['stage']==active]
            if not observed:continue
            assert json.loads(json.dumps(evaluate_records(observed)))==s['gates'][active]
            hp=active+'-positions.npz';bp=active+'-B39.npz';hashes[hp]=file_sha(w/hp);hashes[bp]=file_sha(w/bp)
            with np.load(w/hp,allow_pickle=False) as hz,np.load(w/bp,allow_pickle=False) as bz:
                hs=hz['hs'];ids=hz['ids'].tolist();pos=hz['positions'];tis=hz['token_ids']
                assert hs.dtype==np.uint16 and hs.shape==(len(ids),41,3,5120) and ids==bz['ids'].tolist()==[r['case_id'] for r in observed]
                assert np.array_equal(hs[:,40,2],bz['y']);vals={}
                for k in ('g','u','a'):
                    v=bz[k];assert v.shape==(len(ids),17408) and v.dtype==np.uint16
                    limits[k]=max(limits[k],float(abs(fp(v)).max()));vals[k]=fp(v[:,units])
                # Bound peak memory while verifying the locked colour scale.
                for block in hs:limits['hs']=max(limits['hs'],float(abs(fp(block)).max()))
                for j,cid in enumerate(ids):
                    q=qm[cid];r=rm[cid];assert r['input']==q['prompt'] and pos[j].tolist()==q['landmarks'] and tis[j].tolist()==[q['input_ids'][k] for k in q['landmarks']]
                    for k,t in enumerate(tis[j].tolist()):
                        if t not in caches:caches[t]=emb[t:t+1].contiguous().view(torch.uint16).numpy()[0].copy()
                        assert np.array_equal(hs[j,0,k],caches[t]);verified+=1
                    g=r['generated_ids'];assert g and r['eos']==(g[-1] in eos) and not eos.intersection(g[:-1]) and r['first_token_id']==g[0]
                    assert tok.decode(g[:-1] if r['eos'] else g,skip_special_tokens=False)==r['output']
                    steps+=len(g);decoded[cid]=dict(row=j,hp=hp,bp=bp,field={k:vs[j].tolist() for k,vs in vals.items()},hs=fp(hs[j][:,:,coords]).tolist(),pos=pos[j].tolist(),tokens=tis[j].tolist(),token_text=[tok.decode([t]) for t in tis[j].tolist()])
    assert len(decoded)==s['measured'] and len(qs)-len(decoded)==s['unopened']
    lookup=[];items=[]
    for q in qs:
        cid=q['case_id'];r=rm[cid]
        a=dict(id=cid,name=q['noun'],taxon=q['taxon'],refs=q['refs'],expected=q['expected'],prompt=q['prompt'],missing=r.get('missing'),answer=r.get('output'),peer=q['peer'],step_ids=r.get('generated_ids'),stage=q['stage'],family=q['family'],frame=q['frame'],form=q['form'])
        if cid in decoded:a.update(decoded[cid])
        items.append(a);lookup.append(dict(id=cid,name=q['noun'],taxon=q['taxon'],measured=cid in decoded))
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';ff=ROOT/'frontend/node_modules/fflate'
    data=dict(units=units,coords=coords,items=items,limits=limits,hashes=hashes)
    template=Path(__file__).with_name('fresh_flower_review.html').read_text('utf8')
    (w/PAGE).write_text(template.replace('/*PLOT*/',lib.read_text('utf8')).replace('/*FFLATE*/',(ff/'umd/index.js').read_text('utf8')).replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))+'<template>'+(lib.with_suffix('.js.LICENSE.txt').read_text('utf8')+(ff/'LICENSE').read_text('utf8')).replace('<','&lt;')+'</template>',encoding='utf8')
    save(w/'lookup.json',lookup);ex=next(r for r in items if r.get('hs'));missing=next((r['id'] for r in items if r['missing']),None)
    save(w/'view-check.json',dict(page=PAGE,id=ex['id'],n=len(qs),missing=missing,initial=ex['hs'][40][2][0],g=ex['field']['g'][0],unit=units[0],bp=ex['bp'],hp=ex['hp'],attested_embeddings=verified,unique_embedding_ids=len(caches),steps=steps))
    if report_writer:
        return report_writer(w,items,s,verified,steps)
    frs=s['gates']['discovery'];material=read(MATERIAL/'conclusion.json');lines=['# 只给真实植物的英文俗名，Qwen 会选哪种花色？','',
        f"本地 Qwen3-14B 在 {len({q['taxon'] for q in qs if q['stage']=='discovery'})} 个此前未测的物种上完成 {len(decoded)} 道无色名提示的自由作答。发现材料来自 24 个植物科，含 12 对同属异色物种。7 个物种另有词典可追溯的第二个英文名。两种问法使用不同措辞，都只给一个名字，要求模型用一个基本色词作答并自然结束。模型快照为 {read(w/'protocol.json')['acquisition']['model_snapshot']}，BF16。",'',
       '|问法|主俗名完全正确|正常报单色|同属对双方都正确|两名字给相同色／两者均正确|精确对齐三个位置和物名长度的同属对|','|---|---:|---:|---:|---:|---:|']
    for fr,t in frs.items():
        lines.append(f"|{int(fr)+1}|{t['correct']}/{t['primary']}|{t['formatted']}/{t['primary']}|{t['both']}/{t['sibling_pairs']}|{t['alias_same']}/{t['alias_n']} ／ {t['alias_both']}/{t['alias_n']}|{t['both_exact_positions']}/{t['sibling_pairs']}|")
    lines+=['','两种问法在相同 12 对上分别计算。下表为物种本名答对率，减去对照答对率。只替换成配对物名的比较使用真正运行过的另一个物种回答。词形近邻及总体、科、属的预测仅用两个模型面板之外的资料。无同属供体时回退到科或总体。99% 单侧区间按科重采样，仅用于本批发现。','',
       '|问法|对总体众数|对科先验|对属先验或回退|对拼写近邻|对配对物种的回答|','|---|---:|---:|---:|---:|']
    for fr,t in frs.items():
        lines.append('|'+str(int(fr)+1)+'|'+ '|'.join(f"{100*v:+.1f} 点（下界 {100*lo:+.1f}）" for v,lo in zip(t['gain'],t['lower99']))+'|')
    examples=[]
    for a in items:
        if a['stage']!='discovery' or a['form']!='primary' or a['frame'] or not a['peer'] or a['taxon']>=a['peer']:continue
        b=next(b for b in items if b['taxon']==a['peer'] and b['form']=='primary' and not b['frame'])
        examples.append((a,b))
    examples.sort(key=lambda ab:(ab[0]['answer']!=ab[1]['answer'],ab[0]['taxon']))
    lines+=['','## 原题与反例','']
    for a,b in (examples[:2]+examples[-1:]):
        lines.append(f"- {a['name']}（{a['taxon']}）资料 {a['expected']}、答 {a['answer']!r}；同属的 {b['name']}（{b['taxon']}）资料 {b['expected']}、答 {b['answer']!r}。")
    lines+=['',f"正式保留面板只有 {material['groups']['confirm']['pair_families']} 个能构成同属异色对的独立科，预注册最低为 12 科。另 {s['unopened']} 道新题保留，未做前向。第二英文名只覆盖七个发现物种，也低于 12 科的独立别名门。所有错误、语义歧义、缺测和不同写法下的实际输出均可逐题查询。植物资料各库一致也可能沿用同一底本。", '',
       f"总计解码核对 {steps} 个实际输出 token。每道实测题在物名末 token、紧跟的 token 和回答位置保存从输入嵌入到最后残差的 41 个原生状态（每处 5,120 维）；{verified} 处嵌入逐位与模型参数表相同，回答位置最后残差与原生成记录逐位一致。B39 在回答位置保存 17,408 个单元的 G、U 和 SiLU(G)×U。上述原值可用于二次分析。此次没有取得上游因果路径或新增通过神经元干预的物种。", '',
       '当前更有判别力的方向是检查同一个物种换名时答案在哪一步分开，以及只替换同属物种名时是否产生可重复的物种差异。若控制属、词形、答案先验后两名仍不能指向同一已知花色，保留为命名或知识错误。后续只能在独立容量与自然行为均达标的新材料上冻结上游来源和测试剂量。','',
       '[逐题、逐层、三处 token 与 B39 原始值回放]('+PAGE+') · [完整作答、错误和未运行原因](case_results.jsonl)']
    (w/'研究结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('audited',verified,'embedding rows and',steps,'actual generation steps',flush=True)

if __name__=='__main__':assess(Path(sys.argv[1]).resolve(strict=True))
