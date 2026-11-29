"""Verify the source-decomposition replay, register it and append the research memo."""
from research_memo import append_note
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'tests/gpt5'),str(ROOT/'tests/gpt5_temp'),str(ROOT)]
from close_dual_name_colour import finish
from colour_name_suffix_value import OUT, Client, file_sha, read, save
from fresh_identity_view import PAGE
from readback_produce_state import verify

command,work = sys.argv[1],Path(sys.argv[2]).resolve(strict=True)
if command == 'archive':
    assert work==OUT
    check = read(work/'browser.json')
    assert check['empty'] and not check['errors'] and check['n']==read(work/'conclusion.json')['pairs']
    products = {'test.py':'script','questions.jsonl':'questions','protocol.json':'protocol','output.log':'log',
                'conclusion.json':'results','case_results.jsonl':'case_results','candidate.json':'evidence',
                'source-component-norms.npz':'evidence','history.json':'reproducibility',
                'reproducibility.json':'reproducibility',
                'preflight.json':'reproducibility','registration.json':'reproducibility',
                PAGE:'derived','研究结果.md':'derived','browser.json':'reproducibility',
                'view-check.json':'reproducibility','lookup.json':'derived',
                'review-counts.json':'reproducibility','selected-original-values.npz':'evidence'}
    import shutil
    import subprocess
    from deploy.test_archive_client import runtime_identity
    git = ['git','-c','safe.directory='+ROOT.as_posix()]
    protocol = read(work/'protocol.json')
    acq = protocol['acquisition']
    save(work/'reproducibility.json',dict(
        provenance=dict(git_sha=subprocess.check_output(git+['rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            git_dirty=bool(subprocess.check_output(git+['status','--porcelain','-uno'],cwd=ROOT)),
            model_path=(ROOT/'models/hf/Qwen3-14B').as_posix(),model_revision=acq['model_snapshot'],seed=acq['seed']),
        runtime=runtime_identity(),protocol_sha=file_sha(work/'protocol.json'),entrypoint_sha=file_sha(work/'test.py'),
        model_forward=False,tokenizer_sha=acq['tokenizer_sha256']))
    for name in ['colour_name_suffix_review.py','fresh_identity_view.py','fresh_identity_view.html','test_fresh_identity.cjs']:
        shutil.copyfile(ROOT/'tests/gpt5'/name,work/name)
        products[name] = 'reproducibility'
    save(work/'archive-files.json',dict(schema='research_test_files.v1',
        files=[dict(path=n,role=r,retention='important') for n,r in products.items()]))
    expected = {name:file_sha(work/name) for name in products}
    client = Client(token_file=sys.argv[3])
    rid = read(work/'registration.json')['id']
    ack = client.submit(rid,work/'archive-files.json','completed','复用同题源值，按同一后继词元分开计算注意力质量和条件值，保留等长对照和范围限制。')
    assert ack['readback_verified'] and not ack['missing_core_roles']
    assert expected=={a['name']:a['sha256'] for a in ack['artifacts']}
    with ThreadPoolExecutor(max_workers=3) as pool:
        observed = dict(zip([a['name'] for a in ack['artifacts']],pool.map(lambda a:verify(client,work,a),ack['artifacts']),strict=True))
    assert observed==expected
    duplicate = next(m for m in client.preflight(read(work/'protocol.json'))['matches'] if m['run_id']==rid)
    save(work/'readback.json',observed)
    save(work/'server-receipt.json',ack)
    save(work/'closeout.json',dict(run=rid,receipt=ack['receipt_sha256'],artifacts=len(observed),
         review=ack['evidence_status'],missing=ack['missing_core_roles'],duplicate=duplicate,work=work.relative_to(ROOT).as_posix()))
elif command == 'memo':
    finish(OUT,work,3183,'同一物名后继 token 的注意力概率与值变化',PAGE)
    from datetime import datetime
    from zoneinfo import ZoneInfo
    stamp = datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d %H:%M')
    tag = '### Phase 3183 复核入口与阶段决定'
    notes = f"""

{tag} [{stamp}]

用 colour_name_suffix_value.py freeze 与 analyse 完成分析专用登记和 CPU 复算。常规模型运行器在登记前拒绝 analysis_only，后续沿用中心分析入口并保留原采集身份。colour_name_suffix_review.py 对选出两头的 768 个源向量及逐对概率独立复算。test_fresh_identity.cjs 验收 192 个条目、点击原值和空状态。按 Jacksonia vernicosa 查回两问的原对和旧研究。close_colour_name_suffix.py 逐件下载复核 23 个产物，科学审核待完成。本轮不含新模型推理或干预。

在三图谱上新增一条可指向原题的计算来源：在 B37/H26，用一个表面相同的后继词参与答案处写入，其条件值已依赖前面的学名。这给“重读该位置会改变哪个颜色”的预测提供了具体候选。B0 的 V 近乎不变，说明位置和词元恒等的对照成立。较晚层的值变化与原始字词数值差异在此可区分，尚未定位最先写入后继位置的头，也未得到颜色语义的最小单元。24 组内分别按排名和复核统计，题目曝光历史不支持新的盲测结论。颜色图谱的原模型干预范围维持已记录的 39 个常见物类。

下一阶段通过两步压缩候选。先在未见独立物品上冻结两个位置、投影后的实际剂量区间和竞争色词，预报随物名变化的方向，并通过真实自由作答校准。然后在两条路径分别进行 V 交换、保留 V 只改注意力以及原位置的等幅对照。只有输出效应有凭据，再问 B39 的 G 或 U 能救回多少并测残差旁路，保留联合路径受扰与原生恢复。对同时使用两个站点的候选，分别登记观察、计算来源和通过留出的因果边，不能从较大的写入直接推断较大的行为贡献。
"""
    append_note(notes, tag)
