"""Write the CUB evidence summary, verify the submitted files, and release the image archive."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
import sys
import shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from bird_part_material import OUT,ENTRY,Client,read,save,file_sha
from bird_part_sources import RAW
from readback_produce_state import verify
from close_flower_name_path import memo
REPORT='同一只鸟不同部位的颜色-研究总结.md'
VIEW='鸟种与部位-逐图3D.html'
def report():
    r=read(OUT/'conclusion.json');v=read(OUT/'validation.json');au=read(OUT/'identity-audit.json')
    lines=['# 同一只鸟，背部和腹部会是什么颜色？','',
        f"逐图核对了 CUB-200-2011 的 {r['images']:,} 张照片、{r['species']} 个物种类别和七个部位。用官方的 {r['training']:,} 张训练照片选出对照，先保存名单与预测，再用另 {r['held']:,} 张照片验证。资料中同一只鸟的背、腹、胸、头顶、前额、后颈和喉可以分别查询。照片里的个体、拍摄者、性别和换羽阶段缺少统一可用标识。统计单位为照片 ID，跨照片预测条件依赖拍摄分布。",
        '', '## 鸟种、部位与真实照片之间的关系','',
        '每个可见部位仅接受把握度为“较有把握”或“确定”的肯定标注。多种基本色并存时，估计单一部位的颜色频率用 1/k 分摊。一旦有无法对应基本色的肯定标注，该部位退出严格评分；两部位同图比对还要求各自恰有一个基本色。低把握度、不可见、虹彩、棕黄与多色记录都能回查。可见部位中有 '+f"{r['multicolour']:,} 个观察含至少两个基本色，有 {r['unmapped']:,} 个含未映射色，两个计数可重叠。",
        '', '用训练照片估计 P(色词 | 鸟种, 部位)，取最高频颜色到留出图片检验。每个可用照片部位计一次命中，先平均一只鸟所问的两个部位，再平均冻结的独立组。整鸟先验汇总同种训练照片上七个部位；通用部位先验汇总其他物种在该部位的训练照片。下表包含全部可评分的冻结组，严格清理只去掉名称存在泄漏的原组，不补进其他物种。',
        '', '|留出预测条件|同鸟两部位，审计后 20 组|两鸟两部位，审计后 7 组|','|---|---:|---:|']
    for k,label in [('global_','只猜其他鸟整体最常见色'),('species','只知道鸟种'),('part','只知道部位'),('both','同时知道鸟种与部位')]:
        a=au['report'];lines.append(f"|{label}|{a['singles']['baselines'][k]:.2%}|{a['rectangles']['baselines'][k]:.2%}|")
    lines+=['','这些百分数是照片统计对独立照片的逐部位命中率。样本按最有希望产生明确对照的训练照片选取，不代表野外全部鸟种。训练题目没有交给 Qwen。','',
        '## 能否支持独立的模型电路研究','',
        f"在 200 个旧版类别名中，{r['exact_taxa']} 个与 USGS 名录唯一精确对上学名。初筛得到 {r['cue_and_exposure_free']} 个可用物种。复核发现英文名称中的复合色词会躲过整词筛查，包括 Common Yellowthroat 和 American Goldfinch。保留原始开封前名单和全部输出，额外检查颜色构词与 WordNet 已见同义词，清理后剩 {au['remaining_species']} 个可用物种。",
        '', '|相互独立的材料单位|训练照片上冻结|原名单留出过门|排除遗漏的名称后|清理后留出过门|','|---|---:|---:|---:|---:|']
    for k,label in [('singles','同鸟种的两个异色部位，每属一组'),('rectangles','两鸟种×两部位，配对间无重复属')]:
        a=au['report'][k];c=r['capacity'][k];lines.append(f"|{label}|{c['frozen']}|{c['confirmed']}|{a['audited']}|{a['held_ok']}|")
    lines+=['','每个冻结部位对需要在至少 8 张留出照片中两个部位都满足判读条件，同时猜对两处的比例至少为 60%。独立发现与确认分别需要 24 组。在真实方向成功率为 0.80 的设计假设下，24 组至少 18 个方向正确的一侧符号检验功效为 0.811。两个面板均未达到 48 组，未启动模型、生成或神经元干预。两次材料核查的阈值、剔除原因和完整样本都已保留。',
        '', '## 可以逐题回查的反例','',
        '角海鹦（Horned Puffin）的训练照片里，12 张可判读的照片中有 10 张同时标了黑背、白腹。留出只得到 6 张可判读照片，5 张同时符合；即使比例较高，也没有达到 8 张照片的门。照片 6159 的背和腹均被标为黑色。树燕（Tree Swallow）腹白、后颈蓝的训练记录为 10/12，留出为 7/14。这里同时出现了“照片不足”和“有足够照片，但规律变弱”两种失败。',
        '',f"三维回放可按物种、学名和照片选择。对七个部位的 {v['raw_votes']:,} 条属性记录逐项复核了属性 ID、肯定或否定、原始把握度和部位可见性。已在浏览器复核照片 {v['counter']} 的具体属性及切换。用户可在本地研究索引按名字或照片 ID 检索。Qwen 的 Head、MLP 与 token 均缺测，原因是本次只完成外部材料研究。此前 B39 的绿灰组仍限于原来验证过的照片物类。",
        '', '下一阶段采用独立物理观察检验“同一鸟种及性别的不同部位，跨标本能否复现”。优先检查 BirdColorBase 的作者原始反射光谱、标本与来源标识、对应部位和测试集重叠。先预测另一件标本的可见光谱，再独立核对它能否支持人类使用的基本色词。保持独立个体与研究来源的统计层级。不能从光谱方向或标注频率推定模型神经元编码。 [BirdColorBase 作者资料](https://github.com/BirdColorBase/home)',
        '', '依据 Catherine Wah、Steve Branson、Peter Welinder、Pietro Perona 与 Serge Belongie 发表的数据；仅保存科研所需标注、派生统计与来源标识。 [Caltech 数据集](https://data.caltech.edu/records/65de6-vp158) · [USGS 鸟名对照](https://www.pwrc.usgs.gov/BBL/Bander_Portal/login/speclist.php)',
        '',f'[照片 6159 原始标注三维回放]({VIEW}#6159) · [逐组留出与反例](held-check.json) · [名称审计](identity-audit.json)']
    (OUT/REPORT).write_text('\n'.join(lines)+'\n',encoding='utf8')

def archive(token):
    report();browser=read(OUT/'browser-check.json');assert not browser['errors'] and browser['raw']==read(OUT/'validation.json')['code']
    c=Client(token_file=token);rid=read(OUT/'conclusion.json')['run'];shutil.copyfile(ENTRY,OUT/'test.py')
    files=['bird_part_sources.py','bird_part_measure.py','bird_part_audit.py','bird_part_replay.py','bird_part_replay.html','test_bird_part_replay.cjs','build_object_colour_index.py','within_class_colour.py']
    with ZipFile(OUT/'reproduce.zip','w',ZIP_DEFLATED) as z:
        for f in files:z.write(ROOT/'tests/gpt5'/f,'tests/gpt5/'+f)
        z.write(Path(__file__),'tests/gpt5_temp/'+Path(__file__).name)
    items={'test.py':'script','protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl.gz':'case_results','conclusion.json':'results','download.log':'log','history.json':'reproducibility','preflight.json':'reproducibility','source-release.json':'reproducibility','taxonomy-source.json':'reproducibility','annotation-hashes.json':'reproducibility','measurement-version.json':'reproducibility','source-annotations.zip':'evidence','birds.json':'evidence','train-selected.json':'evidence','held-check.json':'evidence','identity-audit.json':'evidence','browser-check.json':'reproducibility','validation.json':'reproducibility','reproduce.zip':'reproducibility','lookup.sqlite3':'derived',VIEW:'derived',REPORT:'derived'}
    spec=dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='core' if role in ('script','protocol','questions','case_results','results','log') else 'important') for n,role in items.items()]);save(OUT/'archive-files.json',spec)
    c.submit(rid,OUT/'archive-files.json','completed','真实物种、部位与跨照片检验。名称复合词漏查经复核已限定范围，模型原场因外部容量不足而缺测。')
    a=c.request('/runs/'+rid+'/receipt?verify=true');want={n:file_sha(OUT/n) for n in items}
    assert a['readback_verified'] and not a['missing_core_roles'] and {it['name']:it['sha256'] for it in a['artifacts']}==want
    prog=OUT/'readback.json';done=read(prog) if prog.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        fs={ex.submit(verify,c,OUT,it):it for it in a['artifacts'] if done.get(it['name'])!=it['sha256']}
        for f in as_completed(fs):
            q=fs[f];done[q['name']]=f.result();save(prog,done);print('readback',len(done),'/',len(want),q['name'],flush=True)
    assert done==want
    plan=read(OUT/'protocol.json');dupe=next(m for m in c.preflight(plan)['matches'] if m['run_id']==rid)
    assert any(i['id']==rid for i in c.request('/runs?'+urlencode(dict(method=plan['analysis']['method_version'],limit=12)))['items'])
    save(OUT/'closeout.json',dict(run=rid,receipt=a['receipt_sha256'],review=a['evidence_status'],missing=a['missing_core_roles'],artifacts=len(done),duplicate=dupe))

def finish():
    a=read(OUT/'closeout.json');h=read(OUT/'readback.json');assert not a['missing'] and all(file_sha(OUT/f)==sha for f,sha in h.items())
    if RAW.exists():
        assert RAW.resolve().parent==OUT.resolve() and RAW.name=='author-release.tgz.partial' and file_sha(RAW)==read(OUT/'source-release.json')['sha256']
        size=RAW.stat().st_size;RAW.unlink()
        save(OUT/'cleanup.json',dict(bytes=size,names=[RAW.name]))
    tmp=OUT/'browser-tmp'
    if tmp.is_dir() and tmp.resolve().parent==OUT.resolve() and not any(tmp.iterdir()):tmp.rmdir()
    body=(OUT/REPORT).read_text(encoding='utf8').split('\n',1)[1].split('[照片 6159 原始标注三维回放]')[0].replace('\n## ','\n### ')
    body+=f"\n执行 bird_part_material.py、bird_part_sources.py、bird_part_measure.py、bird_part_audit.py、bird_part_replay.py、test_bird_part_replay.cjs 和 close_bird_parts.py。正式逐件读回后删除已验证且可重建的原始压缩包，释放 {read(OUT/'cleanup.json')['bytes']:,} 字节。逐图标注与复算依据继续保留。\n\n[研究总结](../../../{(OUT/REPORT).relative_to(ROOT).as_posix()}) · [逐图三维回放](../../../{(OUT/VIEW).relative_to(ROOT).as_posix()}#6159)"
    memo(3155,'鸟种与可见部位对真实羽色的联合预测',body,a)
if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='finish':finish()
