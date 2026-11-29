from research_memo import append_note
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from flower_native_choice_endpoint import OUT,WHY,Client,save,read,file_sha
from close_dual_name_colour import finish
from fresh_identity_view import PAGE
from readback_produce_state import verify


def archive(token):
    b=read(OUT/'browser.json');assert b['empty'] and not b['errors'] and b['unitCount']==17408 and b['scaleLocked']
    s=read(OUT/'conclusion.json');cl=Client(token_file=token);rid=s['run']
    roles={'test.py':'script','questions.jsonl':'questions','protocol.json':'protocol','case_results.jsonl':'case_results',
        'conclusion.json':'results','output.log':'log','all-unit-writes.npz':'evidence','validation.json':'evidence',
        'preflight.json':'reproducibility','registration.json':'reproducibility','reproducibility.json':'reproducibility',
        'history.json':'reproducibility',PAGE:'derived','研究结果.md':'derived','browser.json':'reproducibility','lookup.json':'derived','view-check.json':'reproducibility'}
    roles.update(dict.fromkeys(s['files'],'native_field'))
    for n in ['flower_native_choice_endpoint.py','flower_native_choice_view.py','name_choice_crossfit.py','fresh_suffix_pairs.py','fresh_identity_view.py',
              'fresh_identity_view.html','test_flower_endpoint.cjs','build_object_colour_index.py']:
        shutil.copyfile(ROOT/'tests/gpt5'/n,OUT/n);roles[n]='reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in roles.items()]))
    expected={n:file_sha(OUT/n) for n in roles}
    ack=cl.submit(rid,OUT/'archive-files.json','completed',WHY)
    assert ack['readback_verified'] and not ack['missing_core_roles'] and expected=={a['name']:a['sha256'] for a in ack['artifacts']}
    cp=OUT/'readback.json';done=read(cp) if cp.exists() else {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(verify,cl,OUT,a):a for a in ack['artifacts'] if done.get(a['name'])!=a['sha256']}
        for job in as_completed(jobs):
            obj=jobs[job];done[obj['name']]=job.result();save(cp,done)
            if len(done)%5==0 or len(done)==len(expected):print('Downloaded and verified',len(done),'/',len(expected),flush=True)
    assert done==expected
    match=next(m for m in cl.preflight(read(OUT/'protocol.json'))['matches'] if m['run_id']==rid)
    assert match['suggestion']=='reuse_results' and match['new_validation']==WHY
    save(OUT/'server-receipt.json',ack)
    save(OUT/'closeout.json',dict(run=rid,work=OUT.relative_to(ROOT).as_posix(),receipt=ack['receipt_sha256'],missing=ack['missing_core_roles'],artifacts=len(done),review=ack['evidence_status'],duplicate=match))


if sys.argv[1]=='archive':archive(sys.argv[2])
elif sys.argv[1]=='memo':
    finish(OUT,OUT,3186,'末层前后原生全词表改选：真实学名颜色词与逐单元写入',PAGE)
    stamp=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
    tag='### Phase 3186 重放核验与后续定位'
    append_note(f"""

{tag} [{stamp}]

flower_native_choice_endpoint.py freeze 通过 8 项中心查重并核对两个运行回执。analyse 单卡串行调用原模型末层下投影、归一化和全词表输出，复用原始材料与激活，没有重新生成答案。flower_native_choice_view.py 在 CPU 独立核对 196 道首题位置前后全词表值中的第一名、第二名及平分数，重算 11 个色词组与 3,411,968 个单元投影求和、正写入集中度。test_flower_endpoint.cjs 验收同题末层前后读出、全部单元、首尾索引、跨题固定色标、无数据提示。close_flower_endpoint.py archive 将结果和原值逐件上传并下载回验。查重回执保留本次相对旧 pH 色词和新属名试验的新增验证，中心科学审核待完成。仅清理本次使用后为空的浏览器临时目录。完整词表分数和各单元投影保留作后续复算。

下一阶段优先查重和复用可对齐的跨层原场，比较相同真实竞争词的原生领先何时出现、何时在后续层保持，区分错误默认色、正确色与最终翻转。先验证现有原场是否含同一原题、同一边界及其完整向量；不同题或已有结果不能替代这批原题的缺失层。若需要补采，明确新增覆盖、冻结候选层位和独立家族，待真实自由行为有功效再进行因果检验。
""", tag)
