"""Reproduce the archived B39 O projection on CUDA without a model forward."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import yellow_layer_account as source
from yellow_layer_account import (Center,Client,CENTER,TOKEN_FILE,assert_closed,read,save,file_sha,digest,
                                  write_questions,checked_dir)
from yellow_output_account import decode,weights
from tests.glm5.run_routine_test import run as routine
from shared.dist_protocol.test_archive import validate_plan

HERE=ROOT/'tests/gpt5';OUT=HERE/'result/yellow_o_projection_native_cuda_v1'
SCRIPT=HERE/'yellow_o_projection_native_cuda.py';METHOD='yellow-o-projection-native-cuda.v1'
SOURCE=HERE/'result/yellow_layer_account_v1';BASE=HERE/'result/yellow_output_account_v1'
CAP_SECONDS=60

def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def search_and_freeze():
    checked_dir(OUT,3<<30,operation='B39 O 投影原生 CUDA 数值复核')
    cli=Client(CENTER,token_file=TOKEN_FILE);center=Center(CENTER,TOKEN_FILE);assert_closed(center)
    hit=cli.request('/runs?method='+METHOD+'&limit=100')
    assert hit['total']==0,'This diagnostic is already registered; inspect it instead of rerunning.'
    receipt=read(SOURCE/'audited-server-receipt.json')
    live=cli.request('/runs/'+receipt['run_id']+'/receipt?verify=true')
    assert live['receipt_sha256']==receipt['receipt_sha256'] and live['readback_verified']
    qpath=BASE/'questions.jsonl';questions=jsonl(qpath);qsha=file_sha(qpath)
    source_plan=read(BASE/'protocol.json');script_sha=file_sha(SCRIPT)
    packet_ids=source_plan['analysis']['selection']['packets']
    assert len(packet_ids)==3 and all(len(p)==12 for p in packet_ids)
    assert {q['case_id'] for q in questions}==set(read(SOURCE/'identity.json')['rows'])
    runtime=source.parent.runtime_identity()
    plan=source_plan|dict(
        title='B39 O 投影的原生 CUDA 局部复算',
        objective='Determine whether the captured native BF16 O projection is reproducible from its archived inputs and frozen weights when the original PyTorch CUDA operator and batch geometry are restored.',
        principle='Use only archived B39 head channels and O weights. Recreate the original [12,64,5120] projection geometry with each observed row at the final token position, and compare F.linear / matmul output bits with the captured BF16 O result. Include a compact-row kernel as a shape control.',
        hypothesis='The same CUDA BF16 linear projection, model weights, and batch geometry will reproduce the archived O output bit-for-bit on every frozen coordinate.',
        alternatives='The original output depends on a distinct hidden tensor layout, attention output packing, CUDA kernel choice, runtime version, or another numerical detail not reproduced by this local projection.',
        criteria=f'Frozen technical diagnostic gate: all 51,200 coordinates from the original-geometry CUDA F.linear must match the archived BF16 output bits exactly. Also report the unchanged Phase 3752 tolerance (one local BF16 ULP + 1e-6), matrix-multiply alternative, and compact-row control. Hard stop after {CAP_SECONDS} seconds of GPU work. A failure does not relax the Phase 3752 gate.',
        dataset=source_plan['dataset']|dict(id='archived-yellow-ten-prompts-native-cuda-projection',revision='v1',case_count=len(questions),
            content_sha256=qsha,questions_file_sha256=qsha,split_manifest_sha256=digest([q['case_id'] for q in questions]),
            exposure='Same ten previously opened prompts and archived pre-O head channels. No new samples, no lockbox and no model forward.'),
        acquisition=source_plan['acquisition']|dict(entrypoint_sha256=script_sha,code_sha256=script_sha,
            questions_file_sha256=qsha,environment_sha256=digest(runtime),
            generation=dict(script_args=['worker'],steps=0,seed=source_plan['acquisition']['seed'],
                description='Three batched local O projections from archived head channels; no token generation or transformer forward.'),
            compute=dict(device='NVIDIA CUDA',gpu_seconds_cap=CAP_SECONDS,model_forward=False),
            capture=dict(layers=[39],readouts=['last input token'],boundary='Three 12×64×5120 BF16 channel tensors at B39; CUDA O-projection outputs only.')),
        analysis=source_plan['analysis']|dict(method_version=METHOD,code_sha256=script_sha,
            scoring_sha256=digest('Exact BF16 bitwise equality, all 51,200 coordinates; unchanged local BF16 ULP+1e-6 diagnostic.'),
            selection=dict(operator='torch.nn.functional.linear',alternatives=['torch.matmul','compact-row F.linear'],
                geometry='Three original 12×64 packets; observed rows placed at sequence index 63; remaining rows zeroed.',
                target='Archived native CUDA BF16 O output before residual addition',coordinates=5120)),
        entrypoint_sha256=script_sha,execution_args=['worker'])
    validate_plan(plan);write_questions(OUT/'questions.jsonl',questions);save(OUT/'protocol.json',plan)
    save(OUT/'centre-search.json',dict(method_matches=hit['total'],source_run=receipt['run_id'],
        source_receipt_sha256=receipt['receipt_sha256'],source_readback_verified=True,questions_sha256=qsha,
        original_torch=read(HERE/'result/routine/run-m8i1bwjx/review.json')['runtime']['packages']['torch'],
        original_cuda='13.0 (torch build cu130)',geometry=[12,64,5120],gpu_seconds_cap=CAP_SECONDS))
    return cli,plan

def launch():
    cli,plan=search_and_freeze();
    def registered(reg,folder):save(OUT/'run-location.json',dict(run_id=reg['id'],record=str(folder)))
    args=argparse.Namespace(archive_plan=OUT/'protocol.json',script=SCRIPT,questions=OUT/'questions.jsonl',peak_gib=2.0,
        archive_decision='analysis_only',archive_reason='Exact local CUDA numerical replay of previously archived B39 channels and O weights; no transformer forward and no new prompts.',
        archive_source_run_id=read(SOURCE/'audited-server-receipt.json')['run_id'],center=CENTER,token_file=TOKEN_FILE,
        model_snapshot=plan['acquisition']['model_snapshot'],tokenizer_sha256=plan['acquisition']['tokenizer_sha256'],
        seed=plan['acquisition']['seed'],script_args=['worker'])
    # This registered worker executes only the explicitly frozen projection diagnostic.
    args.archive_decision='new_acquisition'
    return routine(args,suite='gpt5',archive_client=cli,on_registered=registered)

def worker():
    import torch
    import torch.nn.functional as F
    from threadpoolctl import threadpool_limits
    from shared.dist_protocol.mechanism_trace import GpuLease
    work=Path(os.environ['AI2050_TEST_WORK_DIR']);start=monotonic();torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    device=torch.device('cuda:0');gpu=torch.cuda.get_device_name(device)
    with np.load(SOURCE/'incoming-heads.npz',allow_pickle=False) as f:
        ids=f['ids'].tolist();head_raw=f['head_channels'];heads=decode(head_raw).astype(np.float32).reshape(len(ids),-1)
    with np.load(SOURCE/'incoming-heads.npz',allow_pickle=False) as f:native=decode(f['attention_output']).astype(np.float32)
    spec=read(BASE/'protocol.json');packets=spec['analysis']['selection']['packets'];lookup={c:i for i,c in enumerate(ids)}
    raw_weight=weights('model.layers.39.self_attn.o_proj.weight')
    W=torch.from_numpy(raw_weight.astype(np.float32)).to(torch.bfloat16).to(device)
    # Casting from the stored BF16 values must preserve every weight bit.
    disk=np.asarray(raw_weight,dtype=np.float32)
    assert torch.equal(torch.from_numpy(disk).to(torch.bfloat16).cpu(),W.cpu())
    expected=torch.from_numpy(native).to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
    tensor_outputs={name:np.empty((len(ids),5120),dtype=np.float32) for name in ('batched_linear','batched_matmul','compact_linear')}
    position={}
    for p,group in enumerate(packets):
        for row,c in enumerate(group):
            if c in lookup:position[c]=(p,row)
    assert set(position)==set(ids)
    with GpuLease():
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for p,group in enumerate(packets):
                if monotonic()-start>CAP_SECONDS:raise TimeoutError('60-second GPU hard stop')
                x=torch.zeros((12,64,5120),dtype=torch.bfloat16,device=device)
                for row,c in enumerate(group):
                    if c in lookup:x[row,63]=torch.from_numpy(heads[lookup[c]]).to(torch.bfloat16).to(device)
                y=F.linear(x,W)
                ym=torch.matmul(x,W.T)
                for row,c in enumerate(group):
                    if c not in lookup:continue
                    i=lookup[c];tensor_outputs['batched_linear'][i]=y[row,63].float().cpu().numpy()
                    tensor_outputs['batched_matmul'][i]=ym[row,63].float().cpu().numpy()
                print(json.dumps(dict(stage='original 12x64 packet',done=p+1,total=3,elapsed=round(monotonic()-start,3),
                    gpu=gpu,allocated=torch.cuda.memory_allocated(device),peak=torch.cuda.max_memory_allocated(device)),ensure_ascii=False),flush=True)
            flat=torch.from_numpy(heads).to(torch.bfloat16).to(device)
            yc=F.linear(flat,W)
            tensor_outputs['compact_linear']=yc.float().cpu().numpy()
    elapsed=monotonic()-start
    if elapsed>CAP_SECONDS:raise TimeoutError('60-second GPU hard stop')
    tol=np.exp2(np.maximum(-126,np.floor(np.log2(np.maximum(np.abs(native),2.**-126)))-7))+1e-6
    details=[];summary={}
    native_bits=expected
    for method,arr in tensor_outputs.items():
        cand=torch.from_numpy(arr).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        err=np.abs(arr-native)
        exact=(cand==native_bits)
        summary[method]=dict(exact_bf16_coordinates=int(exact.sum()),total=int(exact.size),
            out_of_original_tolerance=int((err>tol).sum()),max_abs_error=float(err.max()),
            max_error_over_tolerance=float((err/tol).max()),
            original_geometry=method.startswith('batched_'))
        for i,c in enumerate(ids):details.append(dict(case_id=c,method=method,exact_bf16=int(exact[i].sum()),
            total=5120,out_of_tolerance=int((err[i]>tol[i]).sum()),max_abs_error=float(err[i].max())))
    passed=summary['batched_linear']['exact_bf16_coordinates']==native.size
    result=dict(schema='yellow_o_projection_native_cuda.v1',source_run=read(SOURCE/'audited-server-receipt.json')['run_id'],
        gpu=gpu,torch=torch.__version__,cuda_runtime=torch.version.cuda,allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        elapsed_gpu_seconds=round(elapsed,4),peak_cuda_bytes=int(torch.cuda.max_memory_allocated(device)),
        model_forward=False,new_prompts=0,case_count=len(ids),coordinate_count=int(native.size),
        frozen_original_geometry_exact_gate=bool(passed),methods=summary,
        interpretation='A pass establishes exact reproduction for the archived O projection on this runtime/shape. It does not alone establish color semantics or causal necessity/sufficiency; the original Phase 3752 threshold is unchanged.')
    save(work/'conclusion.json',result);write_questions(work/'case_results.jsonl',details)
    np.savez_compressed(work/'cuda_projection_candidates.npz',ids=np.array(ids),native=native.astype('<f4'),
        **{k:v.astype('<f4') for k,v in tensor_outputs.items()})
    save(work/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path='cuda_projection_candidates.npz',role='derived',retention='core')]))
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker()
    elif len(sys.argv)>1 and sys.argv[1]=='search':search_and_freeze()
    elif len(sys.argv)>1 and sys.argv[1]=='launch':sys.exit(launch())
