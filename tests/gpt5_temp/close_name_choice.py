from research_memo import append_note
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from name_choice_crossfit import OUT,WHY,Client,read,save,file_sha
from fresh_identity_view import PAGE
from close_dual_name_colour import finish
from readback_produce_state import verify


def archive(token):
    b=read(OUT/'browser.json');assert b['empty'] and not b['errors'] and b['n']==196
    roles={'test.py':'script','questions.jsonl':'questions','protocol.json':'protocol','case_results.jsonl':'case_results',
        'conclusion.json':'results','output.log':'log','candidate.json':'evidence','validation.json':'evidence',
        'preflight.json':'reproducibility','registration.json':'reproducibility','reproducibility.json':'reproducibility',
        'history.json':'reproducibility',PAGE:'derived','研究结果.md':'derived','browser.json':'reproducibility','lookup.json':'derived','view-check.json':'reproducibility'}
    for n in ['fresh_suffix_pairs.py','name_choice_crossfit.py','name_choice_review.py','fresh_identity_view.py','fresh_identity_view.html','test_fresh_identity.cjs','build_object_colour_index.py']:
        shutil.copyfile(ROOT/'tests/gpt5'/n,OUT/n);roles[n]='reproducibility'
    save(OUT/'archive-files.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=role,retention='important') for n,role in roles.items()]))
    cl=Client(token_file=token);rid=read(OUT/'conclusion.json')['run']
    ack=cl.submit(rid,OUT/'archive-files.json','completed',WHY)
    assert ack['readback_verified'] and not ack['missing_core_roles']
    expected={n:file_sha(OUT/n) for n in roles}
    with ThreadPoolExecutor(max_workers=3) as pool:
        observed=dict(zip([a['name'] for a in ack['artifacts']],pool.map(lambda a:verify(cl,OUT,a),ack['artifacts']),strict=True))
    assert observed==expected
    save(OUT/'readback.json',observed);save(OUT/'server-receipt.json',ack)
    m=next(r for r in cl.preflight(read(OUT/'protocol.json'))['matches'] if r['run_id']==rid)
    assert m['suggestion']=='reuse_results' and m['new_validation']==WHY
    save(OUT/'closeout.json',dict(run=rid,receipt=ack['receipt_sha256'],artifacts=len(observed),missing=ack['missing_core_roles'],review=ack['evidence_status'],duplicate=m,work=OUT.relative_to(ROOT).as_posix()))
    print('Read back',len(observed),'files, exact repeat points to reusable run',rid)


if sys.argv[1]=='archive':archive(sys.argv[2])
elif sys.argv[1]=='memo':
    finish(OUT,OUT,3185,'从物名及末层原值预报模型实际答词：跨属对跨问法的读出',PAGE)
    note='### Phase 3185 复核与执行'
    stamp=datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
    append_note(f"""

{note} [{stamp}]

name_choice_crossfit.py freeze 完成 9 项服务器检索、核对来源哈希及专用分析登记；analyse 复用原场和快照内原生参数，无新增前向或 GPU 干预。name_choice_review.py 在同一切分上以另一种岭回归实现逐项复验 1,176 个预报，并按原回答重新核对全部方法的准确数与异答双中。test_fresh_identity.cjs 验收逐题 3D、点击原值和无匹配状态。close_name_choice.py archive 通过服务器协议提交并逐件下载比对，精确重复检索给出新增验证内容及复用建议。只清理验证后本次产生的空目录，未删除原场。下一阶段优先在末层前 11 色分差不足 1 的题上分开分析真实写入、读出精度以及其他词表选项造成的不同，沿错误已形成的题向前找首个稳定读出位置，为新物类预测冻结候选。
""", note)
