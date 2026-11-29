"""Archive the negative material gate with original measurements and return a verified receipt."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile, ZIP_DEFLATED
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/gpt5'))
from bird_multisource_inventory import D,ENTRY,METHOD,OUT,Client,local,read,save,file_sha
from bird_multisource_view import VIEW
from close_flower_name_path import memo
from readback_produce_state import verify
REPORT='十四份标本资料能否支持鸟类色名电路测试.md'
def report():
    s=read(D/'conclusion.json');v=read(D/'validation.json')
    levels=s['levels'];lines=['# 十四份标本资料能否支持鸟类色名电路测试？','',
        f'在此前 Gomez 单来源只有 2 属、5 个物种与羽区组合的基础上，实际核查 BirdColorBase 固定版本的全部 {s["files"]} 份原始文件，共 {s["original_rows"]:,} 行。原表中可定位的馆藏号有 {s["identified_vouchers"]:,} 个；不同研究来源共用了 {s["multi_source"]} 个馆藏号。排除异种或性别记录冲突、不同编号共享同一可见光谱或与未编号原样重复等情形后，在已有人类照片色词的物种上复核供体数。','',
        '|加入条件|仅逐字学名：物种／属／羽区格|加入有依据的改名：物种／属／羽区格|','|---|---:|---:|']
    for k,desc in [('photo','照片中有稳定主色和已对照学名'),('matched','至少一个独立标本有相同羽区'),('paired_sex','雌雄各至少两件'),('name_clean','再排除名字透露色词和已见物名')]:
        def stats(m):
            q=levels[m][k];return f'{q["species"]}／{q["genera"]}／{q["cells"]}'
        lines.append(f'|{desc}|{stats("literal")}|{stats("authority")}|')
    q=levels['authority']['paired_sex'];c=levels['authority']['name_clean']
    lines+=['',f'严格面板支持的色词及各自属数为 '+ '、'.join(f'{h} {n}' for h,n in sorted(q['hues'].items()))+f'。{q["different_parts_species"]} 种鸟有至少两个参照色相异的部位；排除名称线索与已测名称后为 {c["different_parts_species"]} 种。预定门槛为 48 属，且至少四种色各覆盖四属。结果为未过，Qwen 本轮前向为零。','',
        f'审查中有 {s["conflicting"]} 个号出现物种或性别冲突、{s["duplicate_signatures"]} 条不同馆藏号共享的完整可见光谱指纹。不同原因可重叠，合并排除 {s["excluded"]} 个标本号。Dunn/Armenta 的四文件来自同一合作组，同一个体的扫描重复不增加独立数。未写馆名的数字或局部实验编号单列。一个未编号样本若与有编号标本完全同谱，相关有号标本也排除。多个机构的量纲、照明角度和绝对反射校准并不完全相同；本轮未合并其绝对数值。照片与标本为不同个体。','',
        '沿用先前冻结的照片标准。训练图像一个部位至少 10 个合格观察、第一色比例至少 0.65、与第二色相差至少 0.25；在至少 8 个原划分测试观察上判断该色的比例是否达到 0.60。照片两个划分在父研究已打开。严格材料按同一物种、同一字面羽区、可唯一核查馆藏号的不同个体数计算。复用照片记录不增加独立照片数。','',
        '独立名称复核限于鸟类学会第 52 次名录订正中明确列出的部分属迁移；其它改名未作推断。依第 67 次订正排除了已发生物种拆分的黄林莺旧条目。这个容量适用于当前对照规则，放宽标本数或换数据源是另一个问题。',
        '',f'本机 3D 可查询 {v["case_count"]} 个照片类别×部位，显示经原行 151 个波长逐个核验的 {v["verified_original_curves"]} 条扫描。面板标明照片参照与原样编号。缺测的案例显示无。谱轴保留工作簿数值，不能据此自行解释为统一反射百分比。',
        '', '下一阶段转向标准色样，以准确的色相、明度、彩度和表面版本对接仪器测量及独立人类作答。先检验波谱能否预测未用于学习的色样词分布，并与亮度和先验比较。样卡的物理光谱与人类命名成立后，才能进一步检验自然物体上的迁移和 Qwen 的内部机制。','',
        '[原作者资料](https://github.com/BirdColorBase/home/tree/b655031d9e770ee2bf5a301730c837cba966c44e) · [原始照片资料](https://www.vision.caltech.edu/datasets/cub_200_2011/) · [2011 名录订正](https://academic.oup.com/auk/article/128/3/600/5148618) · [2026 名录订正](https://doi.org/10.1093/ornithology/ukag037)']
    (D/REPORT).write_text('\n'.join(lines)+'\n',encoding='utf8')
def archive(token):
    c=Client(token_file=token);s=read(D/'conclusion.json');v=read(D/'browser-check.json');assert not v['errors']
    report();shutil.copyfile(ENTRY,D/'test.py')
    names=['bird_multisource_inventory.py','bird_multisource_scans.py','bird_workbook_schema.py','bird_multisource_capacity.py','bird_multisource_view.py','bird_multisource_view.html','test_bird_multisource.cjs','bird_spectrum_rows.py']
    with ZipFile(D/'reproduce.zip','w',compression=ZIP_DEFLATED) as z:
        for n in names:z.write(ROOT/'tests/gpt5'/n,n)
        z.write(Path(__file__),Path(__file__).name)
    items={'test.py':'script','questions.jsonl':'questions','case_results.jsonl.gz':'case_results','protocol.json':'protocol','scans.log':'log','conclusion.json':'results','browser-check.json':'reproducibility','validation.json':'reproducibility','reproduce.zip':'reproducibility','measurement.json':'evidence','source-files.json':'evidence','schemas.json':'evidence','contributors.json':'results','identity-exclusions.json':'evidence','matched-native-rows.jsonl.gz':'evidence','taxonomy.json':'evidence','replay-index.json':'derived',REPORT:'derived',VIEW:'derived','historical-query.json':'reproducibility','download.log':'log','preflight.json':'reproducibility','parents.json':'evidence'}
    for f in read(D/'source-files.json'):
        if local(f).is_relative_to(D):items[local(f).relative_to(D).as_posix()]='evidence'
        items['shards/'+local(f).stem+'.jsonl.gz']='evidence'
    for n in ('README.md','LICENSE'):
        shutil.copyfile(OUT/'gomez'/n,D/n);items[n]='evidence'
    save(D/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in items.items()]))
    c.submit(s['run'],D/'archive-files.json','completed','加入十三份原始测量后，经过审计的色名与标本严格交集为 8 属，未达到 48 属。附保留的实测原件、逐案原值、缺测和名称复核依据。')
    a=c.request('/runs/'+s['run']+'/receipt?verify=true');want={n:file_sha(D/n) for n in items}
    assert a['readback_verified'] and not a['missing_core_roles'] and {x['name']:x['sha256'] for x in a['artifacts']}==want
    readback=D/'readback.json';done=read(readback) if readback.exists() else {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks={pool.submit(verify,c,D,x):x for x in a['artifacts'] if done.get(x['name'])!=x['sha256']}
        for task in as_completed(tasks):
            x=tasks[task];done[x['name']]=task.result();save(readback,done);print('verified',len(done),'/',len(items),flush=True)
    assert done==want
    dupe=next(x for x in c.preflight(read(D/'protocol.json'))['matches'] if x['run_id']==s['run'])
    assert any(x['id']==s['run'] for x in c.request('/runs?'+urlencode(dict(method=METHOD,limit=8)))['items'])
    save(D/'closeout.json',dict(run=s['run'],receipt=a['receipt_sha256'],review=a['evidence_status'],missing=a['missing_core_roles'],artifacts=len(done),duplicate=dupe))
def finish():
    a=read(D/'closeout.json');b=read(D/'readback.json');assert not a['missing'] and all(file_sha(D/n)==h for n,h in b.items())
    msg=(D/REPORT).read_text(encoding='utf8').split('\n',1)[1]
    tmp=D/'browser-tmp'
    if tmp.is_dir() and tmp.resolve().parent==D.resolve() and not any(tmp.iterdir()):tmp.rmdir()
    memo(3158,'跨贡献者三十六万行羽色测量中的独立标本和色名交集',msg+f'\n运行 bird_multisource_inventory.py、bird_multisource_scans.py、bird_multisource_capacity.py、bird_multisource_view.py、test_bird_multisource.cjs；正式对象逐件下载重验。原表和逐行索引作为复算依据保留。\n\n[研究报告](../../../{(D/REPORT).relative_to(ROOT).as_posix()}) · [逐项回放](../../../{(D/VIEW).relative_to(ROOT).as_posix()})',a)
if __name__=='__main__':
    if sys.argv[1]=='archive':archive(sys.argv[2])
    elif sys.argv[1]=='finish':finish()
