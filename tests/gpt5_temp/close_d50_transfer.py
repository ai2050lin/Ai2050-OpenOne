"""Complete the registered transfer study and document the status of extra archived trials."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
import json
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/gpt5'))
from chip_d50_transfer import D,P,ENTRY,METHOD,CIE,Client,read,save,file_sha
from chip_d50_review import VIEW
from close_flower_name_path import memo
from readback_produce_state import verify
R='另一批色样的测量、感知坐标和英语答词.md'
def report():
    s=read(D/'conclusion.json');aud=read(D/'secondary-trial-audit.json')
    geom=read(D/'geometry.json');cases=[json.loads(x) for x in (D/'case_results.jsonl').read_text(encoding='utf8').splitlines()]
    assert not set(geom['train'])&set(geom['test']) and aud['same_subject_and_trial_order_collisions']==0
    lines=['# 把实测光谱转换成人眼感知坐标，能否预料另一批色卡的英文名称？','',
        f'用上一轮两份来源都能确认的 {s["training"]} 张色卡提供词频，预测上一轮没有评分的 {s["test"]} 张，涉及 {s["hues"]} 个色相、{s["trials"]:,} 条归档自由命名。对每张目标卡，再排除全部同色相训练卡与目标说话者。两组说话者为 {s["speakers"][0]} 与 {s["speakers"][1]} 人，均来自同一英语人群。这次检验新实物规格和同一研究内被留出的答词。','',
        '依据人类实验使用的 D50 看样灯箱，采用国际照明委员会的标称 D50 光谱和 1931 年 2° 标准观察者。把每个波长的表面反射率乘以光源强度，再按三个配色函数分别累加；以相同光源下单位反射体为白点，对三个积分值作标准分段变换得到 L*、a*、b*。积分限于仪器有原值的 380 至 780 nm。按三个感知坐标的欧氏距离取三个训练邻卡，平均其作答分布；只用 L*、沿用上轮原始谱距离、总体词频和印刷规格均在同批目标上比较。没有估算实验中每一张卡的入眼光量，也没有拟合 Qwen 参数。','',
        '|用于寻找相似色卡的信息|对留出说话者的色词命中|多类别 Brier 误差，越低越好|','|---|---:|---:|']
    for k,label in [('global','整体词频'),('brightness','感知明度 L*'),('raw','原始谱形和平均反射率'),('lab','D50 和标准观察者的 L*a*b*'),('printed','设计时的色相、明度、彩度编号')]:
        lines.append(f'|{label}|{s["individual_top1"][k]:.2%}|{s["mean_brier"][k]:.4f}|')
    for k,label in [('raw','原始谱形'),('brightness','感知明度'),('global','整体词频'),('printed','印刷规格')]:
        e=s['comparisons'][k];lines+=['',f'与{label}相比，标准观察者方法使 Brier 误差降低 {e["delta"]:+.4f}，按完整色相重采样的 99% 区间 [{e["ci99"][0]:+.4f}, {e["ci99"][1]:+.4f}]，正向 {e["positive"]}/{s["hues"]} 个色相。']
    lines+=['',f'三项预注册对照均达到平均改善 0.05 以上、99% 区间下限大于零和多数色相同向的要求。与印刷规格在 Brier 上的差值接近零，此次未检出可靠差异，也未规定等效界值。{s["folds_scored"]} 个色卡×人群组合中，有 {s["comparisons"]["raw"]["worse"]} 次感知坐标比直接谱形误差高。区间主要描述这 20 个相邻色相，同一批说话者和部分训练卡在各折重复。']
    for chip,j in [('C9',0),('D2',1)]:
        c=next(x for x in cases if x['chip']==chip and x['train_half']==j)
        lines+=['',f'{chip}（{c["munsell"]}）的感知坐标法预测 {c["top"]["lab"]}，直接光谱法预测 {c["top"]["raw"]}。留出人群中 '+'、'.join(f'{k} {v} 人' for k,v in c['observed'].items())+'。']
    lines+=['','## 档案和发表范围','',
        f'论文表 S2 将 80 张主色卡列为命名实验材料。作者程序实际使用的资料另含互补位置的 {aud["complement_observations"]:,} 条 English/Open 原始记录。逐行核对早期输入与实际采用的修订表，全部 {aud["identical_trial_rows"]:,} 条英语自由作答的参与者、试次序号、位置、回答相符；试次序号在参与者内没有重复，原始全表中有一个人对一个位置作答两次，预测时在该人内平均。作者文中没有完整说明为何归档比主面板多出这些试次。它们是同来源的次级记录，需另一个研究组的公开标本或人群进一步验证。','',
        '下一项回到原模型。用这批已实测材料校准色词竞争的读出，再和可核验真实物体名称产生同一目标色时的内部写入作对照。精确印刷编号和无色词的数值描述应分开，前者含颜色字母；只有模型在相同含义的独立问法生成正确色、胜过交换身份与单靠明度等对照后，才追踪真实头的写入、末层原生 G/U 单元和残差旁路。单独的颜色感知检验不能确认物品名称检索。','',
        '[人类研究材料与表 S2](https://tedlab.mit.edu/tedlab_website/researchpapers/gibson2017color.pdf) · [作者原始资料](https://github.com/languageMIT/color/tree/1b132a4945b3dac49fe6951d4c9ce85752a70fb9) · [CIE D50](https://cie.co.at/datatable/cie-standard-illuminant-d50) · [CIE 2° 配色函数](https://cie.co.at/datatable/cie-1931-colour-matching-functions-2-degree-observer) · [UEF 原始光谱](https://sites.uef.fi/spectral/databases-software/munsell-colors-glossy-all-spectrofotometer-measured/)']
    (D/R).write_text('\n'.join(lines)+'\n',encoding='utf8')

def archive(token):
    c=Client(token_file=token);s=read(D/'conclusion.json');assert not read(D/'browser-check.json')['errors']
    report();shutil.copyfile(ENTRY,D/'test.py');shutil.copyfile(P/'questions.jsonl',D/'questions.jsonl')
    save(D/'output.log',dict(original_data_address='initial guessed short address returned HTTP 404; published CIE links under Publications-datasets succeeded, both frozen checksums verified',scored=s['folds_scored'],audit=read(D/'secondary-trial-audit.json'),replay=read(D/'browser-check.json')))
    with ZipFile(D/'reproduce.zip','w',compression=ZIP_DEFLATED) as z:
        for n in ('chip_d50_transfer.py','chip_cie_tables.py','chip_d50_review.py','chip_d50_view.html','test_chip_d50.cjs'):
            z.write(ROOT/'tests/gpt5'/n,n)
        z.write(Path(__file__),Path(__file__).name)
    items={'test.py':'script','questions.jsonl':'questions','actual-questions.jsonl':'questions','case_results.jsonl':'case_results','conclusion.json':'results','protocol.json':'protocol','output.log':'log','history.json':'reproducibility','preflight.json':'reproducibility','parents.json':'evidence','resolved-source.json':'evidence','geometry.json':'evidence','secondary-trial-audit.json':'evidence','reproduce.zip':'reproducibility','replay-index.json':'derived','validation.json':'reproducibility','browser-check.json':'reproducibility',R:'derived',VIEW:'derived',**{n:'evidence' for n in CIE}}
    save(D/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in items.items()]))
    c.submit(s['run'],D/'archive-files.json','completed','76 个附加真实规格的留出作答中，标准观察者优于原谱、L* 和整体频率。保留同一人群和作者发表子集限制、反例及与印刷规格的比较。')
    a=c.request('/runs/'+s['run']+'/receipt?verify=true');want={n:file_sha(D/n) for n in items}
    assert a['readback_verified'] and not a['missing_core_roles'] and {x['name']:x['sha256'] for x in a['artifacts']}==want
    with ThreadPoolExecutor(max_workers=4) as ex:
        fs={ex.submit(verify,c,D,x):x for x in a['artifacts']};done={}
        for f in as_completed(fs):done[fs[f]['name']]=f.result()
    assert done==want;save(D/'readback.json',done)
    dup=next(x for x in c.preflight(read(D/'protocol.json'))['matches'] if x['run_id']==s['run'])
    assert any(x['id']==s['run'] for x in c.request('/runs?'+urlencode(dict(method=METHOD,limit=8)))['items'])
    save(D/'closeout.json',dict(run=s['run'],receipt=a['receipt_sha256'],artifacts=len(done),missing=a['missing_core_roles'],review=a['evidence_status'],duplicate=dup))
def finish():
    ack=read(D/'closeout.json');assert all(file_sha(D/n)==h for n,h in read(D/'readback.json').items())
    tmp=D/'browser-tmp'
    if tmp.is_dir() and tmp.resolve().parent==D.resolve() and not any(tmp.iterdir()):tmp.rmdir()
    body=(D/R).read_text(encoding='utf8').split('\n',1)[1].replace('\n## ','\n### ')
    memo(3160,'以标准观察者和实际观看光源的标称光谱预测互补色卡上的英语命名',body+'\n运行 chip_d50_transfer.py prepare / score、chip_cie_tables.py、chip_d50_review.py 和 test_chip_d50.cjs。实测源文件仍按作者条件留在本机，中心逐件读回派生几何、试次核对、色词及反例。'+f'\n\n[完整结果](../../../{(D/R).relative_to(ROOT).as_posix()}) · [本机三维](../../../{(D/("本机-"+VIEW)).relative_to(ROOT).as_posix()})',ack)
if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='finish':finish()
