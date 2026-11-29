"""Publish anonymous chip-level results and maintain local-only native source access."""
from research_memo import MEMO, marker
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile, ZIP_DEFLATED
import json
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/gpt5'))
from chip_naming_view import VIEW
from chip_spectrum_prereg import D,ENTRY,METHOD,read,save,file_sha,Client
from readback_produce_state import verify
from close_flower_name_path import memo
REPORT='同一规格色样的光谱能预测人说什么颜色吗.md'

def report():
    orig=read(D/'conclusion.json');strict=read(D/'source-consensus/conclusion.json');published=read(D/'paper-table/conclusion.json');ids=read(D/'specification-audit.json')
    assert all(x['passed'] for x in (orig,strict,published)) and strict['hues']==20
    cases=[json.loads(l) for l in (D/'source-consensus/case_results.jsonl').read_text(encoding='utf8').splitlines()]
    ex=next(c for c in cases if c['chip']=='B9' and c['train_half']==0)
    lines=['# 同一规格色样的光谱，能预测另一些人会说什么颜色吗？','',
        '把东芬兰大学测量的 Munsell 光面色卡与 Gibson 等人在 D50 标准光源下采集的英语命名记录，按实际印刷规格逐项对齐。两项研究使用同系列的不同实物副本。作者后续论文材料部分确认光面版本。测量仪是 Perkin-Elmer Lambda 18，排除镜面反射。人类语料是自由命名，作者将部分多词修饰语收为中心词。保留资料中仍然存在的其他词、变体和不同意见。','',
        f'31 位参与者分为 15 与 16 人两组。预测一种色卡时，剔除同一色相编号下的所有卡，且只用另一组人的作答拟合。两个方向对调。论文 80 张卡共 {published["used_observations"]:,} 次命名、20 个色相；其中作者表与仓库对照一致的 {strict["matched"]} 张卡有 {strict["used_observations"]:,} 次命名、{strict["observed_names"]} 个词或原始编码。人数、色样数和重复分组各自计数。','',
        '用 400 至 700 nm 的 301 个测量点得到谱形和平均反射量。设 R 为反射率，m 为波长平均，特征为 x=(√(R/m)/√301, log m)。取训练中欧氏距离最近的三张不同色样，平均这三张卡的英语作答分布。以 p 表示预测分布，q 表示留出者实际分布。对单个真实回答的平均多类别 Brier 误差为 1 + Σp² − 2Σpq，越低越好。主要结果先在每个色相内平均，再把各色相等权平均。','',
        '|对 71 张两份来源一致的色卡如何预测|命中留出者答词|词汇分布误差|','|---|---:|---:|']
    for k,d in [('global','只按其他卡的总体词频'),('brightness','只按平均反射量挑三张邻卡'),('spectrum','按反射光谱形状和平均反射量'),('printed','按色卡规格的色相、明度、彩度')]:
        lines.append(f'|{d}|{strict["top1"][k]:.2%}|{strict["loss"][k]:.4f}|')
    for k,lab in [('global','总体词频'),('brightness','平均反射量'),('printed','印刷规格')]:
        e=strict['comparisons'][k]
        lines.append(f'\n相对{lab}，谱预测的误差改善 {e["delta"]:+.3f}，按 20 个完整色相重采样的 99% 区间 [{e["ci99"][0]:+.3f}, {e["ci99"][1]:+.3f}]，其中 {e["positive"]}/20 个色相方向为正。')
    lines+=['',f'两个预注册对照和最小效应门均通过。印刷规格本身代表人类设计的颜色顺序，在这一设计中表现最好。在 {strict["scored"]} 个色卡×说话者组中，光谱有 {strict["comparisons"]["global"]["worse_chip_folds"]} 次比总体猜词误差更高。例 B9（{ex["munsell"]}）中，实测谱的三近邻预测 {ex["top"]["spectrum"]}，按规格预测 {ex["top"]["printed"]}；{ex["held_people"]} 位留出者里 {ex["observed"].get("green")} 位说 green，{ex["observed"].get("blue")} 位说 blue。','',
        f'逐项核对论文表 S2 的全部 {ids["all_designations"]} 行，发现仓库和发表表有 {len(ids["differences"])} 项规格不同，命名实验涉及 {sum(r["in_experiment"] for r in ids["differences"].values())} 项。原登记的仓库版本实际匹配 {orig["matched"]} 张；完全使用论文版本可匹配 {published["matched"]} 张、{published["observed_names"]} 个词，光谱相对两对照分别改善 {published["comparisons"]["global"]["delta"]:.3f} 和 {published["comparisons"]["brightness"]["delta"]:.3f}。这个版本和只取一致条目的复核均保留，不把不同版本看成独立的人群复现。作者代码还指出早期输入有重复参与者，因此在分析前改用作者脚本固定的修订输入。','',
        '这些结果把物理参照接到了真实的人类答词分布。固定三近邻会丢失部分感知差别，平均反射量也不等于标准观察者的明度。色相间彼此邻近，交叉验证各折训练资料重叠，区间主要描述这套色卡。没有逐片证明受试者所看的卡与仪器中的卡属于同一批生产。未测物体名称检索、眼睛的生理机制或 Qwen 内部的任何新因果边。','',
        '下一项优先冻结采用实测光源与标准观察者的三刺激值／CIELAB 对照，并在此前未进入分析的独立观察者资料或独立实物上检查迁移。以同词竞争的独立真实物品验证 Qwen 时，另行比较无提示名称、近亲或同类先验、资料来源和末层选词；先查重且自然行为过门，再进行原生阻断与恢复。','',
        '[原始光谱及使用条件](https://sites.uef.fi/spectral/databases-software/munsell-colors-glossy-all-spectrofotometer-measured/) · [人类作答与作者程序](https://github.com/languageMIT/color/tree/1b132a4945b3dac49fe6951d4c9ce85752a70fb9) · [原始论文与表 S2](https://tedlab.mit.edu/tedlab_website/researchpapers/gibson2017color.pdf) · [作者说明色卡表面及实验条件](https://pmc.ncbi.nlm.nih.gov/articles/PMC6939132/)']
    (D/REPORT).write_text('\n'.join(lines)+'\n',encoding='utf8')
def archive(token):
    c=Client(token_file=token);s=read(D/'conclusion.json');b=read(D/'browser-check.json');assert not b['errors'];report()
    shutil.copyfile(ENTRY,D/'test.py')
    with ZipFile(D/'reproduce.zip','w',compression=ZIP_DEFLATED) as z:
        for n in ('chip_spectrum_prereg.py','chip_spectrum_author_files.py','chip_spectrum_predict.py','chip_publication_specs.py','chip_naming_view.py','chip_naming_view.html','test_chip_spectrum_view.cjs'):
            z.write(ROOT/'tests/gpt5'/n,n)
        z.write(__file__,Path(__file__).name)
    save(D/'output.log',dict(source_versions=['repository','source-consensus','paper-table'],readable_cases=[read((D/v if v else D)/'conclusion.json')['scored'] for v in ('','source-consensus','paper-table')],browser=b))
    items={'test.py':'script','questions.jsonl':'questions','protocol.json':'protocol','output.log':'log','source-selection.json':'reproducibility','source-hashes.json':'evidence','corrected-source-hashes.json':'evidence','specification-audit.json':'evidence','validation.json':'reproducibility','browser-check.json':'reproducibility','sources.json':'evidence','history.json':'reproducibility','preflight.json':'reproducibility','reproduce.zip':'reproducibility',VIEW:'derived',REPORT:'derived','replay-index.json':'derived'}
    for sub in ('','source-consensus/','paper-table/'):
        for n,role in [('case_results.jsonl','case_results'),('missing.json','results'),('conclusion.json','results'),('split-and-source.json','reproducibility')]:items[sub+n]=role
    save(D/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in items.items()]))
    c.submit(s['run'],D/'archive-files.json','completed','在来源一致的 71 张标准色样上，反射光谱对另一组人、另一色相的答词分布优于亮度和总体频率；印刷规格更好。作者勘误、限定和反例均保留。')
    a=c.request('/runs/'+s['run']+'/receipt?verify=true');want={n:file_sha(D/n) for n in items}
    assert a['readback_verified'] and not a['missing_core_roles'] and {x['name']:x['sha256'] for x in a['artifacts']}==want
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures={ex.submit(verify,c,D,x):x for x in a['artifacts']};done={}
        for f in as_completed(futures):done[futures[f]['name']]=f.result()
    assert done==want;save(D/'readback.json',done)
    dup=next(x for x in c.preflight(read(D/'protocol.json'))['matches'] if x['run_id']==s['run'])
    assert any(x['id']==s['run'] for x in c.request('/runs?'+urlencode(dict(method=METHOD,limit=8)))['items'])
    save(D/'closeout.json',dict(run=s['run'],receipt=a['receipt_sha256'],artifacts=len(done),missing=a['missing_core_roles'],review=a['evidence_status'],duplicate=dup))
def finish():
    ack=read(D/'closeout.json');rb=read(D/'readback.json');assert all(file_sha(D/n)==h for n,h in rb.items())
    assert marker(3158) in MEMO.read_text('utf8')
    tmp=D/'browser-tmp'
    if tmp.is_dir() and tmp.resolve().parent==D.resolve() and not any(tmp.iterdir()):tmp.rmdir()
    body=(D/REPORT).read_text(encoding='utf8').split('\n',1)[1]
    memo(3159,'以真实色卡反射光谱预测未见色相和另一组英语说话者',body+'\n运行 chip_spectrum_prereg.py、chip_spectrum_author_files.py、chip_spectrum_predict.py（三套规格）、chip_publication_specs.py、chip_naming_view.py、test_chip_spectrum_view.cjs。完整波谱和说话者原表保留本地科研使用；中心保留逐卡统计、原始来源哈希、复算脚本与支持本地加载的回放。只清理本轮空浏览器临时目录。'+f'\n\n[研究报告](../../../{(D/REPORT).relative_to(ROOT).as_posix()}) · [本机原值和反例](../../../{(D/("本机-"+VIEW)).relative_to(ROOT).as_posix()})',ack)
if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='finish':finish()
