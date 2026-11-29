"""Project the measured and forecast BF16 endpoints through the snapshot's output layers."""
import hashlib
import os
import shutil
import subprocess
import time
import numpy as np
import torch
from safetensors import safe_open
from colour_net_token import OUT, PARENT, RAW, WORK, file_sha, read, save
from colour_net_token_score import ARMS, describe, evaluate
from colour_community_fields import MODEL, bits
from colour_unit_community import lines, write_lines
from epithet_wording_repeat import allowed_rows
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.natural_register_runner import snapshot


def as_bf16_bits(values):
    return torch.as_tensor(values).to(torch.bfloat16).view(torch.uint16).numpy()


def freeze_vectors(ids, post, y):
    ix = {k:i for i,k in enumerate(ids)}
    # Use only open pair design keys until the forecasts are on disk.
    pairs = [{k:r[k] for k in ('id','ids','family','genus_index','frame','is_held')} for r in lines(RAW/'pairs.jsonl')]
    by = {(r['family'],r['genus_index'],r['frame']):r for r in pairs}
    fit = read(RAW/'fit.json')
    records, states = [], []
    p = bits(post).astype('f8')
    def update(cid):
        j = ix[cid]
        return bits(y[j]).astype('f8') - p[j]
    for row in pairs:
        if not row['is_held']:
            continue
        left,right = row['ids']
        anchor = p[ix[right]] + update(left)
        predictions, donors = [], {}
        for method, genus in [('own',row['genus_index']),('peer',1-row['genus_index'])]:
            d = [by[row['family'],genus,f] for f in (0,1)]
            change = sum(update(e['ids'][1]) - update(e['ids'][0]) for e in d) / 2
            predictions.append(anchor + fit[method]['coefficient'] * change)
            donors[method] = [e['ids'] for e in d]
        states.append(as_bf16_bits(np.stack([*predictions, anchor, p[ix[right]]])))
        records.append(row | dict(donors=donors))
    assert len(records)==192 and all(r['frame']>=2 for r in records)
    states = np.stack(states)
    np.savez_compressed(OUT/'forecast-states.npz', ids=[r['id'] for r in records], arms=ARMS, states=states)
    save(OUT/'forecast-identity.json',dict(states_sha256=file_sha(OUT/'forecast-states.npz'), coefficients=fit, records=records))
    return records, states


def shared_memory():
    if os.name != 'nt':
        return None
    try:
        query = '(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object Name -Like "pid_'+str(os.getpid())+'_*" | Measure-Object SharedUsage -Sum).Sum'
        value = subprocess.check_output(['powershell','-NoProfile','-Command',query],timeout=9, text=True).strip()
        return float(value)/(1024**2) if value else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def run(plan):
    start = time.monotonic()
    print('Freezing four forecasts before consulting target scores; 0/1152.',flush=True)
    torch.set_num_threads(4)
    with np.load(PARENT/'native-endpoints.npz', allow_pickle=False) as z:
        ids, post, y = z['ids'].tolist(), z['post'], z['y']
    ix = {k:i for i,k in enumerate(ids)}
    records, states = freeze_vectors(ids,post,y)
    print('Saved forecast vectors',file_sha(OUT/'forecast-states.npz'),flush=True)
    shutil.copyfile(PARENT/'native-endpoints.npz',OUT/'native-endpoints.npz')
    shutil.copyfile(PARENT/'lookup.json',OUT/'lookup.json')
    cases=lines(PARENT/'case_results.jsonl')
    src={r['case_id']:r for r in allowed_rows(WORK/'case_results.jsonl',{r['family_id'] for r in cases})}
    assert set(src)==set(ids) and len(ids)==len(cases)==1152
    idx_by_target={r['ids'][1]:i for i,r in enumerate(records)}
    design={e['id']:e for e in lines(RAW/'pairs.jsonl')}
    choices=read(WORK/'protocol.json')['analysis']['selection']['choices']
    with GpuLease(), torch.inference_mode():
        assert torch.cuda.is_available() and snapshot(MODEL)==plan['acquisition']['model_snapshot']
        conf=read(MODEL/'config.json')
        weights=read(MODEL/'model.safetensors.index.json')['weight_map']
        hashes={}
        def tensor(name):
            with safe_open(MODEL/weights[name],framework='pt',device='cpu') as f:
                t=f.get_tensor(name)
            assert t.dtype==torch.bfloat16
            hashes[name]=dict(shard=weights[name],tensor_sha256=hashlib.sha256(memoryview(t.view(torch.uint16).numpy()).cast('B')).hexdigest(),shape=list(t.shape))
            return t.cuda()
        w=tensor('lm_head.weight')
        gamma=tensor('model.norm.weight')
        save(OUT/'weight-identity.json',dict(snapshot=plan['acquisition']['model_snapshot'],tensors=hashes,epsilon=conf['rms_norm_eps'],torch=torch.__version__,device=torch.cuda.get_device_name()))
        def project(raw):
            assert raw.shape==(8,5120)
            a=torch.from_numpy(np.ascontiguousarray(raw)).view(torch.bfloat16).cuda().float()
            norm=(a*torch.rsqrt(a.square().mean(-1,keepdim=True)+conf['rms_norm_eps'])).bfloat16()
            return torch.nn.functional.linear(norm*gamma,w)
        def progress(done,total,step):
            elapsed=time.monotonic()-start
            print(f'{step} {done}/{total}; elapsed {elapsed:.1f}s; ETA {elapsed*(total-done)/max(done,1):.1f}s; CUDA peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB; process shared {shared_memory()} MiB',flush=True)
        vocab=conf['vocab_size']
        reference=np.empty((len(records),vocab),np.uint16)
        calibration={}
        for n in range(0,len(ids),8):
            logits=project(y[n:n+8])
            winners=logits.argmax(-1).cpu().tolist()
            z=logits.float().logsumexp(-1).cpu().numpy()
            groups=torch.stack([logits[:,c].float().logsumexp(-1) for c in choices],dim=1).cpu().numpy()
            buf=logits.view(torch.uint16).cpu().numpy()
            for j,k in enumerate(ids[n:n+8]):
                t=src[k]['first_token_id']
                ez=abs(float(z[j])-src[k]['log_z'])
                eg=float(max(abs(groups[j]-np.array(src[k]['color_scores']))))
                eligible=bool(winners[j]==t and ez<=1e-4 and eg<=1e-4)
                v=bits(buf[j])
                calibration[k]=dict(top=winners[j],ties=int((v==v.max()).sum()),native_token=t,eligible=eligible,
                                    log_z_error=ez,group_max_error=eg,original_z=src[k]['log_z'],original_groups=src[k]['color_scores'])
                if k in idx_by_target:
                    reference[idx_by_target[k]]=buf[j]
            if n in (0,376,760) or n+8==len(ids):progress(n+8,len(ids),'original')
        for n in range(0,len(records),32):
            np.savez_compressed(OUT/f'reference-logits-{n//32:02d}.npz',ids=[r['ids'][1] for r in records[n:n+32]],logits=reference[n:n+32])
        results=[]
        other_kl_error=0.
        for n in range(0,len(records),8):
            preds=[bits(project(states[n:n+8,a]).view(torch.uint16).cpu().numpy()) for a in range(len(ARMS))]
            for j,r in enumerate(records[n:n+8]):
                l,k=r['ids']
                obs=bits(reference[n+j])
                t=src[k]['first_token_id']
                scores={a:describe(obs,preds[i][j],t) for i,a in enumerate(ARMS)}
                truth=describe(obs,obs,t)
                # Independent normalized-probability calculation for every stored score.
                from scipy.special import log_softmax
                logp=log_softmax(obs.astype('f8'))
                for i,a in enumerate(ARMS):
                    other=float(np.sum(np.exp(logp)*(logp-log_softmax(preds[i][j].astype('f8')))))
                    other_kl_error=max(other_kl_error,abs(other-scores[a]['kl']))
                old=design[r['id']]
                pair_changed=calibration[l]['ties']==calibration[k]['ties']==1 and src[l]['first_token_id']!=t
                write_changed=len(scores['pre']['top_ids'])==calibration[k]['ties']==1 and scores['pre']['top']!=t
                results.append(r | {k:old[k] for k in ('names','outputs','first_ids','references','correct','strict_match')} |
                               dict(scores=scores,reference_readout=truth,pair_changed=pair_changed,write_changed=write_changed,
                                    ties=calibration[k]['ties']>1 or len(scores['pre']['top_ids'])>1,
                                    opposite=scores['own']['kl']>scores['peer']['kl'],wrong_external=not old['correct'][1]))
            if n in (0,88) or n+8==len(records):progress(n+8,len(records),'forecast')
        peak=torch.cuda.max_memory_allocated()
        assert peak<3*1024**3
    assert other_kl_error<1e-9
    write_lines(OUT/'token-edges.jsonl',results)
    write_lines(OUT/'case_results.jsonl',[r | dict(calibration=calibration[r['case_id']]) for r in cases])
    out=evaluate(results,calibration)
    oracle=max(np.max(np.abs(bits(as_bf16_bits(bits(post[ix[k]]).astype('f8')+(bits(y[ix[k]]).astype('f8')-bits(post[ix[k]]).astype('f8'))))-bits(y[ix[k]]))) for k in idx_by_target)
    assert oracle==0
    out.update(oracle_error=float(oracle),independent_kl_error=other_kl_error,max_logz=max(r['log_z_error'] for r in calibration.values()),
               max_group=max(r['group_max_error'] for r in calibration.values()),cuda_peak=peak)
    save(OUT/'conclusion.json',out)
    print('Gate and score summary:',out['eligible'],out['target_eligible'],out['kl_gate'],out['top_gate'],out['totals'],flush=True)
