"""Attach a native-CUDA numerical clarification and corrected status view to Phase 3752."""
import json
from pathlib import Path
import sys

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import yellow_layer_account as source
from yellow_layer_account import Center,Client,CENTER,TOKEN_FILE,assert_closed,read,save,file_sha

HERE=ROOT/'tests/gpt5';SRC=HERE/'result/yellow_layer_account_v1'
CUDA=HERE/'result/yellow_o_projection_native_cuda_v1'
OUT=HERE/'result/yellow_layer_gate_correction_v1'

def jsonl(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    old=read(SRC/'audited-server-receipt.json');old_live=cli.request('/runs/'+old['run_id']+'/receipt?verify=true')
    assert old_live['receipt_sha256']==old['receipt_sha256'] and old_live['readback_verified']
    loc=read(CUDA/'run-location.json');record=Path(loc['record']);cuda_receipt=read(record/'server-receipt.json')
    live_cuda=cli.request('/runs/'+loc['run_id']+'/receipt?verify=true')
    assert live_cuda['receipt_sha256']==cuda_receipt['receipt_sha256'] and live_cuda['readback_verified']
    cuda_work=Path(read(record/'review.json')['scratch']);result=read(cuda_work/'conclusion.json')
    assert result['frozen_original_geometry_exact_gate'] and result['methods']['batched_linear']['exact_bf16_coordinates']==51200
    assert result['methods']['batched_linear']['out_of_original_tolerance']==0
    assert result['model_forward'] is False and result['new_prompts']==0
    source_record=Path(read(SRC/'run-location.json')['record'])
    source_work=Path(read(source_record/'review.json')['scratch'])
    ident=read(SRC/'identity.json');rows=jsonl(source_work/'case_results.jsonl')
    assert ident['passed'] and len(rows)==12
    primary=[r for r in rows if r['primary']]
    objects={r['noun'] for r in primary}
    early={n:all(r['early_majority'] for r in primary if r['noun']==n) for n in objects}
    heads={n:all(r['head_majority'] for r in primary if r['noun']==n) for n in objects}
    directional_rounding=all(r['account_error']<1e-5 and abs(r['projection_round']+r['addition_round'])<=.25 for r in rows)
    technical=bool(ident['passed'] and result['frozen_original_geometry_exact_gate'] and directional_rounding)
    assert len(primary)==10 and len(objects)==5
    old_cpu=read(HERE/'result/routine-work/run-c407dd7m/conclusion.json')
    correction=dict(schema='yellow_layer_gate_correction.v1',source_run=old['run_id'],source_receipt=old['receipt_sha256'],
        cuda_run=live_cuda['run_id'],cuda_receipt=live_cuda['receipt_sha256'],
        numerical_gate=dict(native_cuda_projection_exact=True,coordinates=51200,coordinates_exact=51200,
            within_original_tolerance=51200,torch=result['torch'],cuda_runtime=result['cuda_runtime'],gpu=result['gpu']),
        prior_cpu_diagnostic=dict(fp64_tolerance_failures=old_cpu['paths']['numpy_fp64']['coordinates_over_original_tolerance'],
            fp32_tolerance_failures=old_cpu['paths']['numpy_fp32']['coordinates_over_original_tolerance'],
            cpu_bf16_tolerance_failures=old_cpu['paths']['torch_cpu_bf16']['coordinates_over_original_tolerance']),
        frozen_technical_gate=dict(passed=technical,identity_prompts=10,directional_rounding_passed=directional_rounding,
            max_account_error=max(r['account_error'] for r in rows),max_abs_combined_rounding=max(abs(r['projection_round']+r['addition_round']) for r in rows)),
        per_object=dict(early_input_margin_over_half={n:early[n] for n in sorted(early)},
            head_net_write_over_half={n:heads[n] for n in sorted(heads)},
            early_input_objects_over_both_frames=sum(early.values()),head_objects_over_both_frames=sum(heads.values())),
        interpretation='Under the frozen Phase 3752 thresholds, the numerical gate now passes when the original native CUDA BF16 projection is reproduced with its matching CUDA operator and geometry. For these five already-seen objects, the B39-input residual carries over half of the final target-rival margin on both wordings (5/5); net B39 head writes exceed half for 0/5. This is a bounded descriptive path result, not a held-out-family, intervention, or complete color-memory mechanism result.',
        scope='No lockbox access, no external participation, no new model prompt and no transformer forward.')
    save(OUT/'native-cuda-gate-correction.json',correction)
    html=(SRC/'heads-audited-3d.html').read_text(encoding='utf-8')
    old_banner='<aside role="status"><strong>技术门未通过</strong>　原题与归档逐位吻合。注意力输出的 51,200 个坐标中有 22 个超出冻结容差。逐头贡献供复核；本轮两项机制判断均未过门。</aside>'
    new_banner='<aside role="status"><strong>原生 CUDA 数值门通过，结论范围有限</strong>　同一批 10 道原题的 B39 O 投影逐位复现 51,200/51,200。冻结读出显示：B39 入层残差在 5/5 个已见物体的两种问法中均承载超过一半分差；B39 四十头净写入超过一半为 0/5。此为已见样本的描述性路径证据，尚无留出家族或原生干预结论。</aside>'
    assert html.count(old_banner)==1
    page=html.replace(old_banner,new_banner)
    assert page.count(new_banner)==1
    (OUT/'heads-native-cuda-verified-3d.html').write_text(page,encoding='utf-8')
    # Extend the current private run without replacing any prior artifact.
    current=cli.request('/runs/'+old['run_id']+'/receipt?verify=true')
    work=source_work
    manifest={'schema':'research_test_files.v1','files':[]}
    for a in current['artifacts']:
        p=work/a['name'];assert p.is_file() and file_sha(p)==a['sha256']
        staged=OUT/a['name']
        if not staged.exists():
            import os;os.link(p,staged)
        assert file_sha(staged)==a['sha256']
        manifest['files'].append({'path':a['name'],'role':a['role'],'retention':'core'})
    for name,role in [('native-cuda-gate-correction.json','results'),('heads-native-cuda-verified-3d.html','derived'),('yellow_layer_gate_correction.py','reproducibility')]:
        p=OUT/name if name!='yellow_layer_gate_correction.py' else Path(__file__)
        if name.endswith('.py'):
            import shutil;shutil.copyfile(p,OUT/name);p=OUT/name
        manifest['files'].append({'path':name,'role':role,'retention':'core'})
    save(OUT/'correction-manifest.json',manifest)
    receipt=cli.submit(old['run_id'],OUT/'correction-manifest.json','completed',
        '原生 CUDA O 投影与捕获值逐位一致，按原冻结门复核 B39 入层分差与逐头净写入；五个已见物体的入层门通过，逐头多数门未通过。',
        current['manifest_sha256'])
    assert receipt['readback_verified'] and receipt['archive_state']=='server_verified'
    center.request('/api/test-archive/runs/'+old['run_id'],public=True,expected=401)
    for name in ('native-cuda-gate-correction.json','heads-native-cuda-verified-3d.html','yellow_layer_gate_correction.py'):
        a=next(x for x in receipt['artifacts'] if x['name']==name)
        center.request('/api/test-archive/objects/'+a['sha256'],public=True,expected=401)
    save(OUT/'readback.json',dict(run_id=old['run_id'],receipt_sha256=receipt['receipt_sha256'],
        readback_verified=receipt['readback_verified'],archive_state=receipt['archive_state'],
        anonymous_run_status=401,anonymous_added_objects_status=401,previous_artifacts_preserved=True,
        new_artifacts=['native-cuda-gate-correction.json','heads-native-cuda-verified-3d.html','yellow_layer_gate_correction.py']))
    save(OUT/'server-receipt.json',receipt)
    print(json.dumps(correction,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
