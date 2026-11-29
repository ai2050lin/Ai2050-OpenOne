"""Package the conditional vocabulary experiment, verify readback and append its one memo."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles,publish,finish
from colour_net_token import OUT,TITLE,WHY,read
from colour_net_token_score import ARMS
from colour_unit_community import lines
from colour_factor_view import PAGE


def report():
    c=read(OUT/'conclusion.json')
    verify=read(OUT/'validation.json')
    edges=lines(OUT/'token-edges.jsonl')
    names=dict(own='同物种对',peer='另一属同种加词',anchor='原样借用左端写入',pre='仅右端写入前状态')
    grid='|写入预测|平均 KL，越小越好|实际首词平均概率|实际首词平均排名|确定性首词命中|计入并列命中|\n|---|---:|---:|---:|---:|---:|'
    for k in ARMS:
        v=c['totals'][k]
        grid+=f"\n|{names[k]}|{v['kl']:.6f}|{v['probability']:.4f}|{v['rank']:.4f}|{c['hits'][k]}/192|{sum(e['scores'][k]['inclusive'] for e in edges)}/192|"
    frames='|问法|同物对 KL|另一属 KL|沿用左端 KL|写前 KL|四种预测的首词命中数（各 48）|\n|---|---:|---:|---:|---:|---|'
    for f,v in c['frames'].items():
        frames+='\n|F'+f+'|'+ '|'.join(f"{v[a]['kl']:.6f}" for a in ARMS)+'|'+ ' / '.join(str(round(v[a]['hit']*48)) for a in ARMS)+'|'
    table='|分组|对比数|独立家族|F3–F6 各问法家族数|同物对 / 另一属 / 沿用左端 / 写前的确定性命中数|\n|---|---:|---:|---|---|'
    for g,label in [('write_changed','右端末层写入前后唯一首词改变'),('pair_changed','左、右物种最终唯一首词不同'),('ties','右端写前或写后出现并列'),('wrong_external','右端原答与登记参照不符'),('strict_match','两属供体与目标的有序首词严格相同')]:
        s=c['subsets'][g]
        table+=f"\n|{label}|{s['n']}|{s['families']}|"+' / '.join(map(str,s['frame_families']))+'|'+' / '.join(str(sum(r[g] and r['scores'][a]['hit'] for r in edges)) for a in ARMS)+'|'
    text=f"""# {TITLE}

**给定右端真实写入前状态和左端当题的真实净写入，同一物种对以前两种问法的变化使预测的全词表分布更接近原模型。首词命中 184/192，与另一属相同，低于直接沿用左端写入的 187/192。** 全词表距离通过冻结门，首词准确率门未过。

## 比较与预测时可用的信息

通过正式中心查询净写入、跨问法、首词和写入前记录并验证六条父档回执。以往测试明确了末层活动、重建写入和竞争词的作用。本轮复用 48 个开放学名四格家族、两属各两种、六问法共 1,152 条真实无档案原题。24 个确认家族中，F3–F6 每个家族、每种问法有两条属内比较，共 192 条；同一家族反复算同一个独立单位。原题已有研究曝光，本次没有调用新锁箱，没有新提示或自由生成。原始题面不含外部色标。本轮只用 CUDA 运算本地 Qwen3-14B 最终 RMSNorm 与词表矩阵。

h 是答前位置经 B39 注意力后的实测残差，y 是同位置的实测块输出，u=y−h 为实际净写入，包含残差相加的 BF16 舍入。在目标问法已给定 h右 与 u左，基线为 h右+u左。预测块输出在此之上分别加上两供体问法 (u右−u左) 的均值乘冻结系数。本物对与另一属使用的系数依次为 0.9528466 和 0.7637327，另一属使用相同种加词、顺序和问法。第四种预测直接用 h右。四套状态写盘后才比较目标的 y右 和原答。四种方法均不使用目标右端真实首词或实物颜色作为预测输入。这里已知同物对其他问法的真实响应，也已知左端本题的写入，对全新身份能否作此预测另需检验。

## 真实端点与数值校准

供体净差用双精度相减，组合后舍入为 BF16。按同快照实际末归一化和 BF16 全词表投影回放，八题一组。历史档案保留了原首 token、全词表归一化常数和 11 组颜色词形得分。{c['eligible']}/1152 道的三项全部过门，192 个右端和 192 个左端全部通过。与档案的归一化常数、候选组最大偏差分别为 {c['max_logz']:.3g}、{c['max_group']:.3g}。历史档案缺逐项词表原向量，本轮保存的是从实测 y 回放的 192 份完整 BF16 词表，分六片。校准验证的是实存标量和胜者，不能据此宣称历史全词表逐坐标相等。上轮高精度权重重建原边界的失败仍然保留。

## 全词表和真正改词

KL(P原模型 || P预测) 在 151,936 词表上按 16,384 词分块用双精度求和，零表示同一分布。确定性命中以最小并列 token ID 为首选，另列包含原词的并列第一。排名为严格高于原首词的个数加一。主表先在每个家族内平均，再让各家族等权。统计分开实物参照和模型自己说出的第一个 token。

{grid}

{frames}

同物对相对另一属、沿用左端和仅右端写前的平均 KL 降幅分别为 60.6%、46.3%、98.3%。三项均超过冻结的 5% 且四问法各自改善。24 个完整家族重抽 10,000 次，经三项比较调整，三项绝对改善的单侧下界分别为 0.001787、0.001404、0.175712。确定性命中与三个对照的改善下界分别为 −0.046875、−0.062500、−0.010417。原首词概率在同物对为 0.8265，沿用左端为 0.8304。一个预测能改善整张词表，同时保持首词或让原首词的概率略低。

{table}

“两个物种说不同词”和“同一个物种的末层写入改变词表第一名”采用不同参照，均要求相关两端原生唯一胜者。两类真分叉分组都缺每种问法至少八个家族的推断依据。右端外部参照来自质量不一的实物资料，原答与登记参照分歧不自动代表经双来源确证的事实错误。严格同词对照仍只有四条一族，双来源确证异色且两端命中的独立家族仍为 0/24。

## 哪些地方预测错了

*Monteverdia guyanensis* / *M. sprucei* 第五问的参照是绿、黄，模型原答黄、绿。右端两种跨问法方法均猜中模型答绿，但另一属的 KL 0.00996 小于同物对 0.02134。这样的反向例共有 {c['subsets']['opposite']['n']}/192 条、涉及 {c['subsets']['opposite']['families']} 个家族。*Gomesa longipes* / *G. radicans* 第三问两端都说白，同物对 KL 0.02457 优于另一属 0.13883，直接沿用左端更优，为 0.00699。保留各方法在同一道题的原始分数。

*Pitcairnia undulata* 第六问，参照红。写入前唯一首词是 red，末层写完唯一首词变成 yellow。同物对预测 red 与 yellow 并列，按原生 ID 顺序选 red；另一属唯一选 yellow。虽然同物对错过首词，整词表 KL 仍比另一属低（0.01707 与 0.03264）。此例将原模型实际改词、实物颜色、并列约定和分布距离分开。

独立从原生前后残差重建 768 个预测向量并逐比特核对，逐一读回六片 192 份参考 logits，复算原首词概率与排名、全词表归一化及颜色组，全部 KL 用归一化 log 概率的另一种表达复核，最大绝对误差 {verify['kl_independent_error']:.2g}。3D 场景按物名和原题联结 1,152 个端点，可切换四种预测，点选 5,120 个坐标的原值并核对答前 token、完整原答、首词与排名。发现或供体题保留原值与缺留出分数的原因。CUDA 峰值 1,528 MiB；Windows 进程共享显存计数在当前权限下不可读，日志保留缺测。[逐题残差与选词 3D](物品原值-3D.html) · [原题与实答](case_results.jsonl)

下一项撤去当前问法左端真实写入这一辅助条件，问只凭同一物种在其他问法中的写入，能否预测这个物种自己的末层更新和词表。保留右端写入前原状态，在同一四格中以同属异种、异属同种加词和仅问法的训练均值作对照，同时评价两种端点但按家族计。先核对来源、曝光和匹配口径，冻结后再评分。若去掉同题辅助条件后优势消失，应把本轮结果限定于已给定邻近实测写入的成对预测。身份记忆、自然首词和完整自由答案继续各自检验。
"""
    (OUT/'研究结果.md').write_text(text,encoding='utf8')


def archive(token):
    assert read(OUT/'browser.json')['cases']==1152 and not read(OUT/'browser.json')['errors']
    report()
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles=common_roles()|{'token-edges.jsonl':'evidence','forecast-identity.json':'reproducibility','forecast-states.npz':'evidence',
        'native-endpoints.npz':'native_field','weight-identity.json':'reproducibility','winning-words.json':'derived',Path(__file__).name:'reproducibility'}
    for n in range(6):
        roles[f'reference-logits-{n:02d}.npz']='evidence'
    publish(OUT,WHY,roles,['colour_net_token.py','colour_net_token_readout.py','colour_net_token_score.py','colour_net_token_review.py',
            'colour_net_token_view.html','test_colour_net_token_view.cjs','build_object_colour_index.py','epithet_pair_view.html',
            'colour_factor_view.py','colour_factor_view.html','colour_community_fields.py','colour_write_gain.py','epithet_wording_repeat.py'],token)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for q in read(OUT/'view-check.json')['probes']:
            buf=StringIO()
            with redirect_stdout(buf):lookup(q['name'])
            hits=[json.loads(l) for l in buf.getvalue().splitlines() if TITLE in l]
            assert len(hits)==6 and any(h['case']==q['case'] and h['model_measured'] for h in hits)
        finish(OUT,OUT,3238,TITLE,PAGE)
