"""Validate the congeneric replay, publish the integrated report, append both research logs."""
from research_memo import MEMO, append_record
from collections import Counter,defaultdict
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from urllib.request import Request
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save
from shared.dist_protocol.test_archive import file_sha
from flower_species_pair import OUT as PAIR,gate,CUE
from build_object_colour_index import DB,build as build_index
DATA=PAIR.parent;BASE=DATA.parent;MIN=BASE/'mineral_full_answer_v1';ABO=BASE/'abo_type_colour_v1'
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(line) for line in p.read_bytes().splitlines()]
def link(p,base):return os.path.relpath(p,base).replace('\\','/')

def finish(w,key):
    checked_dir(DATA,25*2**20,operation='实物颜色系统结论与 3D 核验')
    qa=read(PAIR/'browser-check.json');q={r['case_id']:r for r in rows(w/'questions.jsonl')};r={v['case_id']:v for v in rows(w/'case_results.jsonl')}
    rep=read(w/'conclusion.json');rep_m=read(MIN/'closeout.json');wm=Path(rep_m['work']);miner=read(wm/'conclusion.json');mrows=rows(wm/'case_results.jsonl')
    plant=read(DATA/'analysis/conclusion.json');product=read(ABO/'analysis/conclusion.json')
    plant_id=read(DATA/'closeout.json');product_id=read(ABO/'closeout.json')
    html=(w/'object-source-3d.html').read_text(encoding='utf8')
    match=re.search(r'<script[^>]*type="application/json"[^>]*>(.*?)</script>',html,re.S);assert match
    payload=json.loads(match[1]);views={z['id']:z for z in payload['rows']};units=payload['units'];assert set(q)==set(r)==set(views) and len(q)==qa['cases'] and qa['locked'] and not qa['errors']
    assert len(set(units))==len(units)==32
    seen=set();values=0
    for path in w.glob('*-B39.npz'):
        with np.load(path,allow_pickle=False) as z:
            ids=[str(v) for v in z['ids']];assert not seen.intersection(ids);seen.update(ids)
            for k in ('g','u','a'):
                raw=z[k];assert raw.dtype==np.uint16 and raw.shape==(len(ids),17408)
                b=(raw[:,units].astype(np.uint32)<<16).view(np.float32)
                assert np.array_equal(b,np.asarray([views[i]['field'][k] for i in ids],dtype=np.float32));values+=b.size
    for k,v in views.items():
        qry=q[k];row=r[k]
        assert v['p']==len(qry['input_ids'])-1 and v['token']==qry['input_ids'][-1] and v['input']==row['input']==qry['prompt'] and v['expected']==qry['expected']
        if k in seen:assert v['text']==row['output'] and v['ids']==row['generated_ids'] and q[k]['expected'] in set(q[k]['references'].values())
        else:assert v['field'] is None and v['missing']==row['missing']
    for k,v in qa['points'].items():assert v['point']['z']==views[qa['sample']]['field'][k][units.index(5556)]
    cohorts={s:{a['family_id'] for a in q.values() if a['cohort']==s} for s in ('discovery','held')};assert not cohorts['discovery']&cohorts['held']
    for s,z in rep['gates'].items():assert z==gate([a for a in r.values() if a['case_id'] in seen and a['cohort']==s])
    assert len(seen)==rep['measured'] and (rep['causal'] is not None)==(len(rep['gates'])==2 and all(i['passed'] for i in rep['gates'].values()))
    for n in q.values():assert not any(CUE.match(word) for word in n['noun'].lower().split())
    mm=miner['panels'];raw=[v for v in mrows if v['mode']=='original'];assert len(raw)==106
    pairs=defaultdict(dict)
    for i in r.values():
        if not i.get('missing'):pairs[i['family_id'],i['frame']][i['expected']]=i
    wrongpair=next((a for a in pairs.values() if a['green']['output']==a['white']['output']),None)
    cross=plant['panels']['corroborated'];pct=lambda x:f'{100*x:.2f}%'
    md=['# Qwen3-14B 如何从真实物品名称选出颜色','',
        '目前覆盖最大的可靠进展在外部图谱。已经获得 119,522 个有花色资料的标准化物种名，能检验哪些颜色规律可以推广到未见物种。原模型的因果证据集中在常见物体上两个末层单元组。把物种资料、模型回答和干预结果放在一起后，能够定位“资料中有答案，但模型没有稳定取出”的具体反例。','',
        '## 一、物种、物类、款号和照片分别有多少','',
        '|观察对象|有参照或实测的范围|能够回答的问题|','|---|---|---|',
        '|花的物种|269,720 个独立标准化学名，119,522 个至少有一项花色值。107,180 个只有一来源，7,651 个至少两来源且都一致，4,691 个来源有分歧。其余 150,198 个在该表缺花色。|为一个实际物种标出可追溯的花色资料。保留每一来源原值及缺测。|',
        '|自然照片|957,685 个带基本色的图内实例，760,742 个能对到一个词义，共 4,312 个词义。此前常见物体主调查累计实测 1,421 个英文名称。|物类通常出现哪些颜色，名称能预测多少。|',
        '|商品目录|147,702 个跨站商品条目，145,615 个去重商品 ID，576 种目录类型。12,462 个 ID 有英语美国地区颜色。严格单基本色、单类型和有主图的为 6,674 个 ID、211 种类型。|同类商品的实际标称色分布，以及仅给出类型时能预测款号颜色的上限。|',
        '|真实矿物|原 53 种与新 22 种的宏观手标本资料。旧与新面板的结构组分开，独立灰色面板有 9 种。|区分模型在延续句子、列举色词和明确作答三种情形。|',
        '|原模型因果验证|常见照片疏义类中 27 个绿类、12 个灰类，两种问法。每组 32 个末层单元，交集 12 个。|指定英语命名条件中，哪些末层单元参与改变某个色词的输出分差。|','',
        '同一对象的两种问法、同一商品在两个站点上架、同一物种出现在两家数据库，都只计在各自约定的分母里。跨库也可能复用了同一份标本或文献。植物来源给的是记录中的常见颜色，没有逐株保证；商品采用标称颜色，没有下载或识别商品照片。','',
        '## 二、名字能提供多少信息','',
        f'**同属植物。** 按物种名预先切分，用训练物种的同属花色估计留出物种。如果本属参考很少，就把估计向全体物种的分布收缩。在跨库一致的 {cross["n"]:,} 个留出物种、{cross["genera"]} 个属上，统一猜色命中 {pct(cross["global_top"])}，加入同属统计命中 {pct(cross["genus_top"])}。按属聚类的 95% 增益区间为 {100*cross["gain95"][0]:.2f} 至 {100*cross["gain95"][1]:.2f} 个百分点。一次就可以少猜错约三成物种。这里运行的是可复算的分类统计模型。回查此前 44 种真实植物的模型答题，32 种能对齐单一一致色，其中 28 种获至少两来源支持。四种原有问法的 Qwen 命中为 23、24、23、25 / 32。模型是同一批物种在重复问法上作答。','',
        '**照片。** 在 150,372 个同批留出照片实例上，统一猜色、Qwen 看物名、按训练照片中该物类的颜色频率猜，首选色的加权命中分别为 27.89%、34.89%、48.40%。这里的参照允许同一实例有多种颜色，1 票在其颜色间均分。','',
        f'**商品。** 训练和留出按共享主图分组。对 {product["held"]["n"]:,} 个留出品项，统一猜色命中 {pct(product["held"]["global"]["accuracy"])}，用该类型的历史颜色命中 {pct(product["held"]["type"]["accuracy"])}。即使先看完所有合格品项，再替每种类型选一个最有利的颜色，最多也只答中 {pct(product["hindsight_category_bound"])}。同为沙发的严格子集里有 97 个灰色款号、85 个蓝色、62 个黑色和 30 个绿色。类别会改变概率，指明某一件物品的颜色往往还需要款号或观察资料。与旧 Qwen 原题严格同名的 {len(product["matched_types"])} 个类型、{product["matched"]["n"]} 个留出商品中，统一猜色 {pct(product["matched"]["global"]["accuracy"])}，Qwen {pct(product["matched"]["model"]["accuracy"])}，商品同类频率 {pct(product["matched"]["type"]["accuracy"])}。模型问的是生活中的典型颜色，商品商家选择的配色代表另一分布。','',
        '估计式为 P(c|g)=(n_gc+11 P全体(c))/(n_g+11)。其中 g 表示属或商品类型，n_gc 只数训练分组中属于 g 且为颜色 c 的条目。类别固定时猜单一颜色的样本内上限为各类最大颜色计数之和除以总数。上述公式分别给出一种预测器和一个信息上限。它们在外部参照上成立，Qwen 内部是否实现类似计算仍需检验。','',
        '## 三、冻结新材料后的模型检验','',
        f'**同属异色。** 每个属挑一白花、一绿花，两个名称都经过颜色词根排查，两份以上资料都支持其标签。冻结发现和留出各 {len(cohorts["discovery"])} 个新属，每个物种两种问法，去除以往器官实验已用的属。两种颜色在每个属内完全平衡，靠属名固定猜一种颜色，一个属里至多答对一个。门槛要求每种颜色各至少 75% 正确，且每种问法同属两物种都答对的比例达到 60%。','',
        '|面板 / 问法|属数|绿花命中|白花命中|同属两种都对|','|---|---:|---:|---:|---:|']
    for s,z in rep['gates'].items():
        for f,v in z['frames'].items():md.append(f'|{s} / {int(f)+1}|{v["genera"]}|{v["hits"]["green"]}|{v["hits"]["white"]}|{v["both"]}|')
    if wrongpair:md+=['',f'例如 {wrongpair["green"]["noun"]} 的资料为绿色，{wrongpair["white"]["noun"]} 的资料为白色。模型在问法 {wrongpair["green"]["frame"]+1} 对两种都给出「{wrongpair["green"]["output"]}」。']
    md+=['',f'共实际运行 {len(seen)}/{len(q)} 题。'+('发现门未过，保留另 31 个属的全部留出题，后续干预缺测。' if len(rep['gates'])==1 else f'留出行为门为 {rep["gates"]["held"]["passed"]}。原生干预状态为 {rep["causal"]}。'),'', 
        f'**矿物。** 53 个旧物种的两道开放续写共 {len(raw)} 题，首 token 命中参照 {sum(v["first_token_hit"] for v in raw)} 题，首个识别出的色词命中 {sum(v["first_hit"] for v in raw)} 题。有明确句尾 {sum(v["sentence"] is not None for v in raw)} 题，首句按保守规则明确答对 {sum(v["sentence_hit"] for v in raw)} 题；自然 EOS {sum(v["eos"] for v in raw)} 题，其中全文明确答对 {sum(v["final_hit"] for v in raw)} 题。开放续写将 48 token 内未结束的记录保留为截断。新的单词表单通过格式和常见物品校准，22 种不同结构组来源的诊断样本中，两问法绿矿物分别 {mm["independent/form/green/0"]["strict"]}/13、{mm["independent/form/green/1"]["strict"]}/13，灰矿物分别 {mm["independent/form/gray/0"]["strict"]}/9、{mm["independent/form/gray/1"]["strict"]}/9。绿灰两边都未达到 75% 的门，灰组还缺足够物种。原文与每步原值留作反例。','',
        '## 四、在 Qwen 内部定位到哪里','',
        '实物名字进入模型后，可能先激活有关物类、具体身份、部位与来源的信息，后续状态再竞争输出不同色词。目前有原生因果支持的部分主要在输出端。对已过门的 39 个常见照片物类，分别干预 B39 的绿色组和灰色组，留出物体上两种问法的目标分差均下降，强于等幅旋转及预先选定的另一组。恢复原激活后 78/78 题的原始结果精确恢复。例如同一道 hill 原题，绿组抑制后首词由 green 变 brown，对照仍给 green。部分物体仅改变分差。','',
        '每个候选单元 i 从该位置的归一化输入 x 计算 Gᵢ 和 Uᵢ，得到 Aᵢ=SiLU(Gᵢ)×Uᵢ，再沿 Aᵢ Wdown[:,i] 写入残差。同一物体可以同时激活多个单元，各单元还可能推动不同词。两组共 52 个原生编号。共享示例 B39/U5556、U2711、U6931；绿组独有 U166、U2353、U2438；灰组独有 U1911、U2369、U2577。共同剂量下，“共享负责是否输出色词、独有负责选哪一种”的强分工未能通过所有面板。','',
        'B26/H36 在要求从人工档案中选择记录的任务上有证据。常见实物问答中，候选 B29/H14 只有绿色的第二问法过门，恢复 B39 后的中介检验也未跨问法成立。暂时无法画出对所有物种通用的“物种名 → 某头 → 某 MLP 单元 → 色词”实线。已定位的 B39 单元属于输出贡献，物种知识的写入和储存位置仍然开放。','',
        '## 五、把结论推向更大范围的条件','',
        '下一轮优先区分“模型识别到属”“识别到具体物种”“能取出这个物种的花色”和“决定用哪个色词作答”。在两种来源一致、常见名和学名可以交叉核对的属内异色对中，先校准身份，再独立询问花色。对一色一错、两种同答和少数能跨问法双中的属分别保留轨迹。只在有预测力的冻结面板上，以既有末层绿色写入为终点，逐层检查身份读写、等幅的替代方向和恢复。对几乎没有跨库一致资料的灰花或黑花，应先补真实参照。已有结论的范围要分别计入外部物种、实际模型行为、因果干预和已连通上游四种覆盖。','',
        '## 数据、运行和回放','',
        f'- 花色资料为 Katori 与 Oguro 的物种级表，按作者 DOI 与校验和保存。外部研究运行 {plant_id["run"]}。[原始资料](https://doi.org/10.5281/zenodo.19130722) · [来源和方法](https://doi.org/10.1002/aps3.70083)',
        f'- 商品资料来自 Amazon.com 和 Collins 等的 ABO。使用目录元数据并标明派生口径，许可 CC BY 4.0。运行 {product_id["run"]}。[ABO 作者数据](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)',
        f'- 矿物运行 {rep_m["run"]}。完整回答及原场见 [逐词 3D]({link(wm/"mineral-3d.html",DATA)}) 和 [分格结果]({link(MIN/"矿物完整回答-结果.md",DATA)})。参照来自 [Handbook of Mineralogy](https://www.handbookofmineralogy.org/)。',
        f'- 同属双物种运行 {rep["run"]}，已按 token、部件和原值逐一核验 {values:,} 个可见值。[同属花色 3D]({link(w/"object-source-3d.html",DATA)})',
        f'- 常见物类干预见 [原生 3D]({link(BASE/"real_object_color_atlas_v1/真实物体颜色-原生3D回放.html",DATA)}) 和 [两组完整单元编号]({link(BASE/"real_object_color_shared_units_v1/archived-group-members.json",DATA)})。正式中心的技术读回与独立科学审查分别记账。']
    build_index(w)
    md.extend(['','## 逐物品检索','',
        '本地 [SQLite 研究索引](object-colour.sqlite3) 将物种、矿物、普通物类和商品 ID 与真实来源及原题对应。运行下面命令可以查询花色参照、实际答案、未执行原因、归档编号和三维回放路径。仅有资料的物种会返回空的模型题目列表。测过激活的题目另有原值，实际做过组干预的题目可在 group_edits 表查询操作及读出。路径相对项目根目录。','',
        '```powershell','.\\.venv\\Scripts\\python.exe -B tests/gpt5/build_object_colour_index.py lookup "Foeniculum vulgare"',
        '.\\.venv\\Scripts\\python.exe -B tests/gpt5/build_object_colour_index.py lookup "hill"','```'])
    report=DATA/'真实物种物品颜色与模型电路-系统总结.md'
    md=[line.replace('常见照片疏义类','常见照片物类').replace('一次就可以少猜错约三成物种。','每 100 个留出物种平均多猜中约 31 个。').replace('自然 EOS 0 题，其中全文明确答对 0 题。','106 条都达到预算，完整回答正确率缺测。') for line in md]
    k=next(i for i,line in enumerate(md) if line.startswith('每个候选单元'))
    md[k:k]=['候选来自发现物体上的梯度归因。对每个末层单元，计算激活 Aᵢ 乘以目标色相对竞争色的分差对 Aᵢ 的导数，再冻结组员到不同物体上做原生干预。与等幅旋转相比，两种问法抑制绿组多降低目标分差 2.275、2.260 logit，抑制灰组分别多降低 1.509、1.408。这个数衡量对输出竞争的作用。项目在该快照上尚无经验证的颜色 VPD 参数分解。','']
    report.write_text('\n'.join(md)+'\n',encoding='utf8')
    rid=rep['run'];c=Client(token_file=key);ack=c.request('/runs/'+rid+'/receipt?verify=true')
    packed=w/'object-colour.sqlite3.gz'
    with DB.open('rb') as data,gzip.open(packed,'wb',compresslevel=6) as dest:shutil.copyfileobj(data,dest)
    with gzip.open(packed,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==file_sha(DB)
    extra={'object-color-study.md':report,'browser-check.json':PAIR/'browser-check.json','browser-qa.cjs':ROOT/'tests/gpt5/test_object_color_source_view.cjs','review-traces.py':Path(__file__),'build-object-colour-index.py':ROOT/'tests/gpt5/build_object_colour_index.py','object-colour.sqlite3.gz':packed}
    if not set(extra)<={a['name'] for a in ack['artifacts']}:
        manifest=read(w/'archive-files.json')
        for k,p in extra.items():
            if p.resolve()!=(w/k).resolve():shutil.copyfile(p,w/k)
            manifest['files'].append(dict(path=k,role='script' if p.suffix in ('.py','.cjs') else 'derived',retention='important'))
        save(w/'review-files.json',manifest);ack=c.submit(rid,w/'review-files.json','completed',json.dumps(rep,ensure_ascii=False),parent_manifest_sha=ack['manifest_sha256'])
    ver=c.request('/runs/'+rid+'/receipt?verify=true');assert ver['readback_verified'] and ver['receipt_sha256']==ack['receipt_sha256']
    for a in ver['artifacts']:
        with c.http.open(Request(c.base+'/api/test-archive/objects/'+a['sha256'],headers=c.auth),timeout=160) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a['sha256']==file_sha(w/a['name'])
    save(PAIR/'closeout.json',dict(run=rid,receipt=ver['receipt_sha256'],artifacts=len(ver['artifacts']),evidence=ver['evidence_status'],work=str(w.resolve()),verified_values=values))
    clean=[]
    for p in (PAIR/'qa-tmp',MIN/'qa-tmp',w/'tmp',wm/'tmp'):
        if p.is_dir() and not p.is_symlink() and p.resolve().parent in (w.resolve(),wm.resolve(),PAIR.resolve(),MIN.resolve()) and not any(p.iterdir()):p.rmdir();clean.append(p.name)
    phase=3142;stamp=datetime.now().astimezone().strftime('%Y-%m-%d %H:%M')
    brief=['',f'## Phase {phase}: 真实物种的花色规模、商品款号与同属异色电路边界 [{stamp}]','']
    brief+=[v for v in md[1:] if not v.startswith('## ') and '3D](' not in v]
    brief+=['',f'正式中心四项均已逐件核验，科学状态均为待独立审核。物种资料 {plant_id["run"]}，{plant_id["artifacts"]} 件，回执 {plant_id["receipt"]}。商品 {product_id["run"]}，{product_id["artifacts"]} 件，回执 {product_id["receipt"]}。其冻结程序的 NumPy 整数写 JSON 失败，按原脚本复算，逐条比较解压后的内容相同，修复序列化后完成归档。矿物 {rep_m["run"]}，{rep_m["artifacts"]} 件，回执 {rep_m["receipt"]}，{rep_m["positions"]} 个原生生成位置与 {rep_m["verified_values"]} 个回放原值逐一核对。同属 {rid}，{len(ver["artifacts"])} 件，回执 {ver["receipt_sha256"]}。正式程序未改动。清理 {len(clean)} 个本轮空目录，商品复算中释放 {product_id["cleared"]} 字节重复中间件，保留源表、冻结脚本、原场和反例。','',
        '执行入口为 tests/gpt5/flower_species_colour.py、abo_type_colour.py、mineral_colour_answer.py 和 flower_species_pair.py。两个原生采集均经 run_routine_test.py 串行使用本地 BF16 CUDA 快照；分析只复用中心核验过的真实旧题。','',f'[系统总结与回放索引]({link(report,MEMO.parent)})','']
    append_record('\n'.join(brief))
    print(str(report),rid,values,flush=True)

if __name__=='__main__':finish(Path(sys.argv[1]),sys.argv[2])
