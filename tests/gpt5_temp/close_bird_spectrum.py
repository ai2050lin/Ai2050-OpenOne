"""Close the physical reflectance study with explicit units, identity checks and all exceptions."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
from collections import Counter
import sys
import gzip
import json
import shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from bird_spectrum_review import D,VIEW
from bird_spectra_pilot import ENTRY
from bird_part_material import Client,file_sha,read,save
from close_flower_name_path import memo
from readback_produce_state import verify
REPORT='怎样从鸟种和羽区预测另一标本的颜色-研究总结.md'

def report():
    a=read(D/'conclusion.json');v=read(D/'validation.json');unit=read(D/'scale-audit/conclusion.json');ident=read(D/'identity-audit/conclusion.json');s=read(D/'voucher-audit/conclusion.json')
    with gzip.open(D/'voucher-audit/case_results.jsonl.gz','rt',encoding='utf8') as f:scored=[r for line in f if 'mse' in (r:=json.loads(line))]
    bad=[r for r in scored if r['mse'][3]<r['mse'][2]];tied=sum(r['mse'][3]==r['mse'][2] for r in scored);assert v['wrong_wins']==len(bad)+tied and len(scored)==s['scored_patches']
    misses=read(D/'voucher-audit/duplicate-specimens.json')
    save(D/'reviewed-results.json',dict(run=s['run'],reviewed_panel='unique explicit MNHN catalog ID, species and sex, upper-bound and duplicate exclusion',primary=s['primary'],cases=s['scored_patches'],specimens=s['scored_individuals'],species=s['scored_species'],genera=s['scored_genera'],mse=s['loss'],contrasts=s['comparisons'],wrong_better=len(bad),ties=tied,units='Shape MSE uses each 151-point spectrum divided by its own sum; exploratory amplitude RMSE is in stored workbook units. Historical fields ending in pct are not calibrated percentage points.',status='physical reference only; categorical human colour and Qwen circuit untested'))
    lines=['# 同一鸟种的同一羽区，能预测另一件标本的颜色吗？','',
        f"能预测可见波段反射曲线的形状。严格复核后，共有 {s['scored_individuals']:,} 件表内馆藏编号可区分的标本、{s['scored_species']} 种鸟、{s['scored_genera']} 个属和 {s['scored_patches']:,} 次标本×羽区留出预测。比较采用同一组的实际测量，所有训练均值均排除了正在预测的整件标本。现有结论适用于这份研究资料和符合准入条件的标本，性别作为分组条件，未检验性别自身是否有因果作用。",
        '', '## 已经找到的外部规律','',
        '取 400 至 700 纳米，每隔 2 纳米一个读数。一个标本的同一羽区如果有重复扫描，先求平均。对其 151 个数值除以总和，得到曲线形状 q(λ)。测试误差为所有波长上的平均 (q预测−q实测)²。按标本、物种、属依次平均，避免测了很多羽区的鸟支配结果。比较三种预测：其他鸟种的同一羽区、同一鸟种各羽区汇总、同一鸟种的另一个实际测过的羽区。每种比较都使用相同性别组。',
        '', '|预测新标本时使用的资料|平均形状误差（×10⁻⁶）|使用正确羽区后误差下降|方向符合的属|','|---|---:|---:|---:|']
    loss=s['loss'];good=loss['same_patch']['mean_normalized_mse']
    for k,label in [('other_species_patch','其他物种、同羽区'),('same_species_pooled','同物种、合并所有羽区'),('wrong_patch','同物种、换成另一羽区'),('same_patch','同物种、正确羽区')]:
        x=loss[k]['mean_normalized_mse'];lines.append(f"|{label}|{x*1e6:.3f}|"+(f"{1-good/x:.1%}|{s['comparisons'][k]['positive']}/{s['scored_genera']}|" if k!='same_patch' else '参照|参照|'))
    lines+=['','三次比较均通过预设的属数、正方向比例及 99% 整属重采样区间要求。依上表次序，以 ×10⁻⁶ 表示对照减正确羽区的误差及 99% 区间：']
    for k in ('other_species_patch','same_species_pooled','wrong_patch'):
        q=s['comparisons'][k];lines.append(f"- {k}　{q['diff']*1e6:.3f} [{q['ci99'][0]*1e6:.3f}, {q['ci99'][1]*1e6:.3f}]。")
    lines+=['','## 为什么需要复核单位、馆藏号和反例','',
        f"作者修订工作表共有 {a['worksheet_rows']:,} 行测量、{a['total_named_species']} 个有名物种。最初登记统计了 {a['scored_patches']:,} 个可比较羽区。原表数值范围包含 0 至 {a['valid_range'][1]:.5f}，Excel 使用通用数值格式，原仓库说明以反射百分比描述。按原数值和按比例上限 1.05 两种解释分别计算；后者排除 {unit['exclusions'].get('invalid reflectance',0)} 个扫描。用总和归一后的主指标对统一的尺度换算不敏感。绝对误差字段以工作簿原数单位报告，现阶段不作百分点或色名解释。",
        '', f"复核时发现 noneassignedin2002 等占位字符串，以及跨编号完全相同的扫描。严格面板只保留能定位到一个 MNHN 编号、含数字且物种与性别记录相容的标本；对具有与其他个体完全重复的扫描或记录冲突的标本整件剔除，供体与目标两侧同时剔除。保留 {len(misses)} 个被剔除的物种/性别/标本组合及行号。配对缺件原因包括缺少两件同种、同性别、同羽区的其他标本，或缺少同一只鸟上有足够来源的竞争羽区。",
        '',f"严格面板有 {len(bad):,} 个目标由错羽区预测反而更接近，两个预测误差相等的有 {tied} 个。逐属平均成立的规律仍允许单个标本例外。"]
    for rec in [scored[0],bad[0]]:
        lines.append(f"- {rec['species']}，{rec['sex']}，馆藏号 {rec['individual']}。目标 {rec['patch']}，对照 {rec['wrong']}。其余 {rec['support']} 件同种同性别同部位标本可用；正确／错配羽区误差 ×10⁻⁶ 分别为 {1e6*rec['mse'][2]:.3f}、{1e6*rec['mse'][3]:.3f}。[该标本原值]({VIEW}#{rec['row']})")
    lines+=['','## 与外部颜色图谱及模型内部电路的关系','',
        '现实物品的颜色图谱可以先预测连续测量，再检验这些数值在什么观察条件下支持一个或多个色词。标准化实测曲线比给每个鸟种贴一个颜色标签多保留了部位、个体差异和波长信息。照片资料则单独提供人类标注。博物馆保存、光照角度、羽毛方向、年龄、换羽阶段及测量者均可能限制推广；本次来源为一个作者文件，同一工作簿中的复测不能证明跨实验室迁移。',
        '', '下一项先验证具体桥梁：仅在训练属上从实测光谱预测独立照片的颜色分布，在未参与拟合的属与物种上检验；用只知道部位、只知道物种分类和简单光度的对照，报告色名不唯一及材料身份不匹配。光谱可复现、人类色名可预测、Qwen 自由问答正确、原模型干预可恢复，各自独立计数。只有人类色名与模型行为都达到预设门槛，才检验已知 B39 选词组是否接收了物种和部位信息。本轮模型前向为零。',
        '', '来源为 BirdColorBase 的 Gomez 原始工作表（修订日期 2025-04-09），固定作者仓库提交 '+read(D/'parents.json')['commit']+'。原始贡献者与博物馆的完整名单随 README 和许可证保存。 [BirdColorBase 作者资料](https://github.com/BirdColorBase/home) · [三维曲线与逐点原值]('+VIEW+')',
        '', '运行 '+s['run']+'。正式研究表保留全部阈值、反例、来源行号及名称与单位审计。']
    (D/REPORT).write_text('\n'.join(lines)+'\n',encoding='utf8')

def archive(token):
    report();v=read(D/'validation.json');b=read(D/'browser-check.json');assert not b['errors'] and b['last_value']==v['last']
    c=Client(token_file=token);rid=read(D/'conclusion.json')['run'];shutil.copyfile(ENTRY,D/'test.py')
    tools=['bird_spectra_source.py','bird_spectra_pilot.py','bird_spectrum_transfer.py','bird_spectrum_rows.py','bird_spectrum_review.py','bird_spectrum_replay.html','test_bird_spectrum_replay.cjs','bird_part_material.py','build_object_colour_index.py']
    with ZipFile(D/'reproduce.zip','w',ZIP_DEFLATED) as z:
        for name in tools:z.write(ROOT/'tests/gpt5'/name,'tests/gpt5/'+name)
        z.write(Path(__file__),'tests/gpt5_temp/'+Path(__file__).name)
        z.write(D/'measurement-original.py','original/bird_spectrum_transfer.py')
        for name in ('search.json','source-tree.json'):z.write(D.parent/name,name)
    items={'test.py':'script','protocol.json':'protocol','questions.jsonl':'questions','case_results.jsonl.gz':'case_results','conclusion.json':'results','output.log':'log','preflight.json':'reproducibility','parents.json':'reproducibility','source.json':'reproducibility','README.md':'evidence','LICENSE':'evidence','measurement-version.json':'reproducibility','reviewed-results.json':'results','reproduce.zip':'reproducibility','voucher-lookup.sqlite3':'derived','browser-check.json':'reproducibility','validation.json':'reproducibility',VIEW:'derived',REPORT:'derived'}
    items[next(D.glob('*.xlsx')).name]='evidence'
    for sub in ('scale-audit','identity-audit','voucher-audit'):
        for name,role in [('conclusion.json','results'),('measurement-version.json','reproducibility'),('case_results.jsonl.gz','case_results')]:items[sub+'/'+name]=role
        if (D/sub/'duplicate-specimens.json').exists():items[sub+'/duplicate-specimens.json']='evidence'
    for name in ('specimen-index.json','specimen-curves.npz'):items['voucher-audit/'+name]='evidence'
    save(D/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='core' if role in ('script','protocol','questions','case_results','results','log') else 'important') for n,role in items.items()]))
    c.submit(rid,D/'archive-files.json','completed','以严格馆藏标本面板为准，身份加羽区支持预测实测光谱。排除占位编号、重复扫描和单位上界问题。模型未运行。')
    a=c.request('/runs/'+rid+'/receipt?verify=true');want={n:file_sha(D/n) for n in items}
    assert a['readback_verified'] and not a['missing_core_roles'] and {i['name']:i['sha256'] for i in a['artifacts']}==want
    prog=D/'readback.json';done=read(prog) if prog.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        fs={ex.submit(verify,c,D,i):i for i in a['artifacts'] if done.get(i['name'])!=i['sha256']}
        for f in as_completed(fs):
            item=fs[f];done[item['name']]=f.result();save(prog,done);print('readback',len(done),'/',len(want),item['name'],flush=True)
    assert done==want
    plan=read(D/'protocol.json');dupe=next(x for x in c.preflight(plan)['matches'] if x['run_id']==rid);assert any(x['id']==rid for x in c.request('/runs?'+urlencode(dict(method=plan['analysis']['method_version'],limit=6)))['items'])
    save(D/'closeout.json',dict(run=rid,receipt=a['receipt_sha256'],artifacts=len(done),missing=a['missing_core_roles'],review=a['evidence_status'],duplicate=dupe))

def finish():
    a=read(D/'closeout.json');done=read(D/'readback.json');assert not a['missing'] and all(file_sha(D/n)==h for n,h in done.items())
    clean=[];size=0
    # These three interim native mean arrays and indices are reproducible from the retained author workbook.
    for sub in ('','scale-audit','identity-audit'):
        for name in ('specimen-index.json','specimen-curves.npz'):
            p=D/sub/name
            if p.exists():
                assert p.resolve().is_relative_to(D.resolve()) and p.relative_to(D).as_posix() not in done
                size+=p.stat().st_size;clean.append(p.relative_to(D).as_posix());p.unlink()
    old=D/'lookup.sqlite3'
    if old.is_file() and old.resolve().parent==D.resolve() and (D/'voucher-lookup.sqlite3').is_file():
        size+=old.stat().st_size;clean.append(old.name);old.unlink()
    tmp=D/'browser-tmp'
    if tmp.is_dir() and tmp.resolve().parent==D.resolve() and not any(tmp.iterdir()):tmp.rmdir()
    if clean:save(D/'cleanup.json',dict(files=clean,bytes=size))
    assert (D/'cleanup.json').is_file()
    text=(D/REPORT).read_text(encoding='utf8').split('\n',1)[1].replace('\n## ','\n### ').replace(']('+VIEW,'](../../../'+(D/VIEW).relative_to(ROOT).as_posix())
    text+=f"\n采用 bird_spectra_source.py、bird_spectra_pilot.py、bird_spectrum_transfer.py 及单位/编号敏感性复算、bird_spectrum_review.py、test_bird_spectrum_replay.cjs、close_bird_spectrum.py。原表及严格面板原值已归档。逐件核验后清理可重算的临时面板和旧索引，释放 {read(D/'cleanup.json')['bytes']:,} 字节。\n\n[完整研究总结](../../../{(D/REPORT).relative_to(ROOT).as_posix()})"
    memo(3156,'用身份、性别和羽区预测新标本的可见光谱',text,a)
if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='finish':finish()
