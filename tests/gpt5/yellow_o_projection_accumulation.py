"""CPU-only accumulation diagnostics for the archived B39 attention O projection."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import yellow_layer_account as parent
from yellow_layer_account import Center,Client,CENTER,TOKEN_FILE,assert_closed,read,save,file_sha,digest,write_questions,checked_dir
from yellow_output_account import decode,weights
from tests.glm5.run_routine_test import run as routine
from shared.dist_protocol.test_archive import validate_plan

HERE=ROOT/'tests/gpt5';OUT=HERE/'result/yellow_o_projection_accumulation_v2'
SCRIPT=HERE/'yellow_o_projection_accumulation.py';METHOD='yellow-o-projection-accumulation.v2'
SOURCE=HERE/'result/yellow_layer_account_v1';BASE=HERE/'result/yellow_output_account_v1'

def search():
    checked_dir(OUT,2<<30,operation='黄色 B39 投影 CPU 数值路径诊断')
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    matches=cli.request('/runs?method='+METHOD+'&limit=100')
    parent_rows=cli.request('/runs?method=yellow-layer-account.v1&limit=100')
    assert matches['total']==0, 'CPU diagnostic is already registered; inspect it instead of repeating.'
    assert parent_rows['total']==1, 'Expected exactly one archived B39 source run.'
    receipt=read(SOURCE/'audited-server-receipt.json')
    assert receipt['run_id']==parent_rows['items'][0]['id']
    assert cli.request('/runs/'+receipt['run_id']+'/receipt?verify=true')['receipt_sha256']==receipt['receipt_sha256']
    prompts=read_jsonl(BASE/'questions.jsonl')
    qsha=file_sha(BASE/'questions.jsonl');code=file_sha(SCRIPT)
    source_protocol=read(BASE/'protocol.json')
    runtime=parent.parent.runtime_identity()
    plan=source_protocol|dict(
        title='B39 O 投影的 CPU 累积精度诊断',objective='Determine whether CPU FP64, CPU FP32, or CPU BF16 linear accumulation reproduces the archived native CUDA BF16 O projection on the same rows.',
        principle='For each archived head-channel row x and O weight matrix W, compare BF16-rounded CPU candidates with the stored native result: y=BF16(x W^T). Keep the original per-coordinate tolerance unchanged and report exact-match counts separately.',
        hypothesis='At least one CPU accumulation path will reproduce all archived native BF16 coordinates exactly.',
        alternatives='The original native result depends on CUDA kernel accumulation order or backend behavior not reproduced by CPU paths.',
        criteria='Diagnostic only. Report exact BF16 bit matches and the unchanged old tolerance (one local BF16 ULP + 1e-6) for FP64, FP32 and CPU BF16. Never revise the original Phase 3752 technical gate. A candidate that fails is evidence only that this CPU path is not an exact reproduction.',
        dataset=dict(id='archived-yellow-ten-prompts-b39-o-projection',revision='same-ten-rows',case_count=len(prompts),
                     content_sha256=qsha,questions_file_sha256=qsha,split_manifest_sha256=digest([q['case_id'] for q in prompts]),
                     exposure='Previously exposed ten prompts from the Phase 3752 archive. No new model prompts or lockbox data.'),
        acquisition=source_protocol['acquisition']|dict(entrypoint_sha256=code,code_sha256=code,questions_file_sha256=qsha,
                     environment_sha256=digest(runtime),generation=dict(script_args=['worker'],steps=0,seed=source_protocol['acquisition']['seed'],
                     description='CPU-only recomputation from archived native BF16 head channels; no model forward.'),
                     compute=dict(device='CPU',gpu_seconds=0,model_forward=False)),
        analysis=source_protocol['analysis']|dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest('exact BF16 bits plus the unchanged Phase 3752 coordinate tolerance'),
                     selection=dict(paths=['numpy-fp64','numpy-fp32-rounded-bf16','torch-cpu-bf16-linear'],target='archived native CUDA BF16 O output',controls='same rows, same frozen weights, same target coordinates')),
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan);write_questions(OUT/'questions.jsonl',prompts);save(OUT/'protocol.json',plan)
    save(OUT/'centre-search.json',dict(method_matches=matches['total'],source_matches=parent_rows['total'],source_receipt=receipt['receipt_sha256'],
         source_run=receipt['run_id'],question_sha256=qsha,materials='same ten archived prompts',gpu_required=False))
    return cli,plan

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def launch():
    cli,plan=search();q=OUT/'questions.jsonl';code=file_sha(SCRIPT)
    def registered(reg,folder):save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=q,peak_gib=1.0,
        archive_decision='new_acquisition',archive_reason='CPU numerical diagnosis reuses the archived B39 native channels and weights to explain the frozen coordinate-gate failure; it does not repeat inference.',
        archive_source_run_id=read(SOURCE/'audited-server-receipt.json')['run_id'],center=CENTER,token_file=TOKEN_FILE,
        model_snapshot=plan['acquisition']['model_snapshot'],tokenizer_sha256=plan['acquisition']['tokenizer_sha256'],
        seed=plan['acquisition']['seed'],script_args=['worker'])
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)

def worker():
    import torch
    torch.set_num_threads(2)
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);inp=np.load(SOURCE/'incoming-heads.npz')
    with inp as z:
        ids=z['ids'].tolist();heads=decode(z['head_channels']).astype(np.float32).reshape(len(z['ids']),-1);native=decode(z['attention_output']).astype(np.float32)
    O=weights('model.layers.39.self_attn.o_proj.weight').astype(np.float32)
    # Fixed comparison paths and frozen native outputs. Run in rows with bounded CPU memory.
    paths={};metrics={}
    with threadpool_limits(limits=2):
        fp64=np.asarray(heads.astype(np.float64)@O.astype(np.float64).T,dtype=np.float64).astype(np.float32)
        fp32=np.asarray(heads@O.T,dtype=np.float32)
    xbf=torch.from_numpy(heads).to(torch.bfloat16);wbf=torch.from_numpy(O).to(torch.bfloat16)
    with torch.inference_mode(): cpu_bf=torch.nn.functional.linear(xbf,wbf).float().numpy()
    ulp=np.exp2(np.maximum(-126,np.floor(np.log2(np.maximum(np.abs(native),2.**-126)))-7))
    tol=ulp+1e-6
    for name,values in [('numpy_fp64',fp64),('numpy_fp32',fp32),('torch_cpu_bf16',cpu_bf)]:
        rounded=torch.from_numpy(values).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        native_bits=torch.from_numpy(native).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        delta=np.abs(values-native)
        paths[name]=dict(exact_bf16_coordinates=int(np.count_nonzero(rounded==native_bits)),
            total_coordinates=int(native.size),coordinates_over_original_tolerance=int(np.count_nonzero(delta>tol)),
            max_abs_error=float(delta.max()),max_error_over_original_tolerance=float((delta/tol).max()),
            max_relative_l2=float(max(np.linalg.norm(delta[i])/max(np.linalg.norm(native[i]),1e-30) for i in range(len(ids)))))
        metrics[name]=[(int(np.count_nonzero(rounded[i]==native_bits[i])),float(np.max(delta[i])),
                        int(np.count_nonzero(delta[i]>tol[i]))) for i in range(len(ids))]
    result=dict(schema='yellow_o_projection_accumulation.v1',source_run=read(SOURCE/'audited-server-receipt.json')['run_id'],
        source_native_values='archived pre-residual-add O outputs, BF16',source_weights='Qwen3-14B pinned snapshot model.layers.39.self_attn.o_proj.weight',
        same_prompts=len(ids),gpu_seconds=0,model_forward=False,original_gate_changed=False,paths=paths,
        interpretation='Diagnostic comparison only. CPU agreement or disagreement cannot identify the exact CUDA kernel cause; original Phase 3752 coordinate gate remains failed.')
    save(work/'conclusion.json',result)
    write_questions(work/'case_results.jsonl',[dict(case_id=c,**{name:dict(exact_bf16_coordinates=metrics[name][i][0],
        max_abs_error=metrics[name][i][1],coordinates_over_original_tolerance=metrics[name][i][2]) for name in paths}) for i,c in enumerate(ids)])
    np.savez_compressed(work/'cpu_candidates.npz',ids=np.array(ids),fp64=fp64.astype('<f4'),fp32=fp32.astype('<f4'),cpu_bf16=cpu_bf.astype('<f4'))
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path='cpu_candidates.npz',role='derived',retention='core')]))
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker()
    elif len(sys.argv)>1 and sys.argv[1]=='launch':sys.exit(launch())
    elif len(sys.argv)>1 and sys.argv[1]=='search':search()
