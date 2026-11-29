"""Publish the pre-write donor comparison and its verified per-question replay."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT)]
from build_object_colour_index import lookup
from close_sibling_capacity import common_roles, publish, finish
from colour_factor_view import PAGE
from colour_unit_community import lines
from flower_prewrite_donor import OUT, TITLE, WHY, read


def report():
    c = read(OUT/'conclusion.json')
    validation = read(OUT/'validation.json')
    readout = read(OUT/'readout.json')
    groups = c['groups']
    rows = lines(OUT/'donor-scores.jsonl')
    words = read(OUT/'words.json')
    labels = {'nearest':'写前分布最近','genus':'只取同属','farthest':'写前分布最远',
              'uniform':'三个供体写入等权','same':'可见目标物种旧写入','pre':'只读目标写入前状态'}
    table = ['|规则|写入 RMSE|词表 KL|原首词概率|首词命中|','|---|---:|---:|---:|---:|']
    for a, label in labels.items():
        s = c['totals'][a]
        table.append(f"|{label}|{s['rmse']:.5f}|{s['kl']:.6f}|{s['probability']:.4f}|{groups['all']['hits'][a]} / 384|")
    frames = ['|问法|规则分歧的家族|全部目标最近 / 同属 KL|分歧目标最近 / 同属 KL（家族等权）|',
              '|---|---:|---:|---:|']
    for j, f in enumerate(('3','4','5','6')):
        full, sub = (groups[k]['frames'][f] for k in ('all','discordant'))
        frames.append(f"|F{f}|{groups['discordant']['frame_families'][j]}|{full['nearest']['kl']:.6f} / {full['genus']['kl']:.6f}|{sub['nearest']['kl']:.6f} / {sub['genus']['kl']:.6f}|")
    different = sorted((r for r in rows if r['near']!='genus'),
                       key=lambda r:r['scores']['nearest']['kl']-r['scores']['genus']['kl'])
    examples = []
    for r in (different[0], different[-1], next(r for r in different if r['scores']['genus']['hit'] and not r['scores']['nearest']['hit'])):
        a = r['near']
        sn,sg = (r['scores'][k] for k in ('nearest','genus'))
        def first(s):return '、'.join(words[str(i)].strip() for i in s['top_ids'])
        examples.append(f"*{r['name']}* 的 F{r['frame']+1}，原答 {r['original']}，资料 {r['expected']}（{r['grade']}）。最近的物种 *{r['donors'][a][0].split('/')[-1]}* 距离 {r['dist'][a]:.5f}，同属物种 *{r['donors']['genus'][0].split('/')[-1]}* 为 {r['dist']['genus']:.5f}。两种预测的首位分别为 {first(sn)} 和 {first(sg)}，全词表 KL 为 {sn['kl']:.5f} 和 {sg['kl']:.5f}。")
    paragraphs = [
        '# '+TITLE,
        '在 384 道无颜色提示的学名题上，按写入前的全词表相似度选择另一物种，372 次猜中模型首词；只选同属物种有 374 次。两条规则选择不同的只有 45 题、13 个独立家族。预注册要求至少 48 题、16 家族，每种问法至少 8 族，实得 4、5、5、11 族。选择差异的材料量未过门，全词表、净写入与首词三项也均未显示预定优势。',
        '## 冻结了什么，模型看到了什么',
        '正式中心在新方法、答前词表、供体选择及 Jensen 距离上无同法命中，并查阅了同属、四格和末层写入的既有试验。按技术回执复用 3238、3239、3240 的开放记录。这次新增的是在隐去本物种旧写入和当问各供体写入的条件下，用写入前的状态选择一个供体。24 个发现家族提供问法修正，另 24 个确认家族各有四个实存物种，F3–F6 四问共 384 个目标。复用题曾开放，本次未新增自由生成、物类或原模型干预。',
        '对每个目标，以 B39 注意力后的实测残差 h，经原 Qwen3-14B 的末归一化及词表头得到 151,936 词的分布 P。三个可选物种分别是同属另种、异属同种加词和两者均不同。各供体两种旧问法的写前概率取均值得 Q。距离 d = √[(KL(P‖M)+KL(Q‖M))/2]，M=(P+Q)/2。供体顺序与距离先封存，再取被选供体两道旧题的平均净写入 u=y−h，加发现集的问法均值修正，预测当前块输出。四种预测的 1,536 个 BF16 状态写定后才对照目标结果。距离只用写前状态，目标原答和实物参照仅用于评分。三个供体等权一臂平均的是写入向量。所有比较都使用目标本身实测的 h。',
        '\n'.join(table), '\n'.join(frames),
        '最近的供体有 339 次同属、31 次只同种加词、14 次两项均不同。无精确并列，两次最近和次近距离差 ≤0.001。45 个分歧目标中最近规则的 KL 有 20 次更低、25 次更高；排除近并列后剩 43 题、12 族。以家族等权，分歧组最近和同属的 KL 为 0.020740 和 0.014030，首词原始计数为 42/45 和 44/45。全部端点上最近规则相对同属的 KL 高 9.6%，净写入 RMSE 高 4.1%。以目标物种旧写入作参照，最近规则 KL 比值为 1.584（家族 95% 区间 1.267–2.070），首词差 −1.82 个百分点（−3.91 至 −0.26）。KL、RMSE 和首词的预定等价门均未通过。若事后按真实输出从三供体选 KL 最低者，KL 为 0.008438；该值仅描述知道结果时的上限。',
        '## 反例、真实改变和实物参照',
        *examples,
        '写入前后唯一首词改变的 23 题，最近和同属均猜中 23 次，但各问法仅含 3、6、5、6 个独立家族。原答与资料不同的 238 题，最近规则仍猜中模型 230 次。写前或写后并列 26 题、严格同词八个端点仅一族均保留。按原行为门，双来源证实近类异色且模型两端均答对的家族数仍为 0/24。写前词表能指出一部分可互换的末层状态，这里不足以推出长期参数记忆或停止研究所有可能的上游机制。',
        f"用 SciPy 独立重算 {validation['js_distances']} 个距离，最大绝对差 {validation['max_js_error']:.2g}；{validation['verified_vectors']} 个预测状态逐位一致，净写入 RMSE 最大误差 {validation['max_rmse_error']:.2g}。四种预测的 KL 以第二种公式核对，最大差 {readout['kl_error']:.2g}，384 个目标通过读出校准。历史原生成缺逐词表逐项真值，评分参照为经原首词、归一化常数、颜色组分数核对的既有末残差回放。GPU 只重放词表头，峰值分配 1,519 MiB，共享显存计数缺失。3D 可按物名定位六道原题，查看末位置 token、5,120 个写前和写后坐标、三个供体两问的实际写入、全词表距离及各预测。浏览器验证了坐标、供体、预测、物名筛选和无结果状态。离线回放依赖同目录两份 prediction-fields 脚本。[逐题原值与 3D](物品原值-3D.html) · [原题与完整原答](case_results.jsonl)",
        '下一阶段转向独立可核验的物体身份。先查中心是否已有具名俱乐部常规主场上衣的同联赛、同赛季配对，复用已有球衣、物名与别名材料。优先选赛季、部位可核实、跨赛季稳定的主色，以及不含颜色提示的正式名和真实简称。记录双色、版本歧义和共用来源。材料达原独立门后才做无提示自由回答，对照只给类别或联赛的先验。维持身份、状态、答案与模型参数记忆的证据边界。'
    ]
    (OUT/'研究结果.md').write_text('\n\n'.join(paragraphs)+'\n', encoding='utf8')


def archive(token):
    browser = read(OUT/'browser.json')
    assert (browser['cases'],browser['arms'],browser['errors']) == (1152,4,[])
    report()
    shutil.copyfile(__file__,OUT/Path(__file__).name)
    roles = common_roles() | {'native-endpoints.npz':'native_field', 'predictions.npz':'evidence',
          'donor-scores.jsonl':'evidence', 'words.json':'derived', 'forecast-identity.json':'reproducibility',
          'selections.json':'evidence', 'readout.json':'reproducibility', Path(__file__).name:'reproducibility'}
    for i in range(2):roles[f'prediction-fields-{i}.js']='derived'
    for i in range(18):roles[f'pre-logits-{i:02d}.npz']='evidence'
    publish(OUT,WHY,roles,['flower_prewrite_donor.py','flower_donor_measure.py','flower_donor_score.py','flower_donor_review.py',
        'flower_donor_view.html','test_flower_donor.cjs','build_object_colour_index.py','flower_corner_measure.py',
        'flower_missing_corner.py','colour_net_token_score.py','species_write_transfer.py','colour_net_token.py',
        'colour_community_fields.py','colour_factor_view.py','colour_factor_view.html','epithet_pair_view.html'],token)


if __name__=='__main__':
    if sys.argv[1]=='archive':
        archive(sys.argv[2])
    elif sys.argv[1]=='complete':
        for q in read(OUT/'view-check.json')['probes']:
            buf=StringIO()
            with redirect_stdout(buf):lookup(q['name'])
            hits=[json.loads(l) for l in buf.getvalue().splitlines() if TITLE in l]
            assert len(hits)==6 and any(h['case']==q['case'] and h['model_measured'] for h in hits)
        finish(OUT,OUT,3241,TITLE,PAGE)
