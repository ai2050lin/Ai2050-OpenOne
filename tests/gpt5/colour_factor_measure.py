"""Analytic output sensitivity for every unit, including inactive units."""
import time
import numpy as np
import torch
from colour_activation_readout import OUT, PARENT, lines, save, write_lines
from colour_community_fields import bits


@torch.no_grad()
def measure(inputs,split):
    if split=='holdout':
        assert (OUT/'frozen-factors.npz').is_file()
    _,_,results,_,dirs,W,down,gamma,eps=inputs
    rows=lines(PARENT/f'{split}-rows.jsonl')
    direct=np.asarray([r['assignment']=='name' for r in rows])
    tick=time.monotonic()
    print(f'{split}: reconstructing gradients at {int(direct.sum())} direct-name endpoints',flush=True)
    with np.load(PARENT/f'{split}-fields.npz',allow_pickle=False) as z:
        assert z['ids'].tolist()==[r['case_id'] for r in rows]
        a=z['a'][direct]; y=torch.from_numpy(bits(z['y'])); target=z['attr'][direct]
    rho=(y.square().mean(1,keepdim=True)+eps).sqrt()
    norm=((y/rho).bfloat16()*gamma.bfloat16()).bfloat16().float()
    z=torch.empty((len(rows),len(W)),dtype=torch.bfloat16)
    for i in range(0,len(W),4096):
        w=W[i:i+4096].float();z[:,i:i+len(w)]=(norm@w.T).bfloat16()
    flowers={}
    for i,r in enumerate(rows):
        if r['source']=='flowers':
            old=results['flowers'][r['source_case']];name=old['source_batch']
            if name not in flowers:
                with np.load(dirs['flowers']/name,allow_pickle=False) as f:
                    flowers[name]=f['ids'].tolist(),f['after']
            ids,raw=flowers[name];j=old['row'];assert ids[j]==r['source_case']
            z[i]=torch.from_numpy(bits(raw[j])).bfloat16()
    ids=torch.tensor([r['top_id'] for r in rows]); zz=z.float()
    assert torch.equal(zz.argmax(1),ids)
    p=zz.softmax(1);prob=p[torch.arange(len(rows)),ids]
    meanw=torch.zeros_like(y)
    for i in range(0,len(W),4096):
        w=W[i:i+4096].float();meanw.add_(p[:,i:i+len(w)]@w)
    l=(W[ids].float()-meanw)*gamma
    dy=l/rho-y*(y*l).mean(1,keepdim=True)/rho.pow(3)
    g=(dy@down).numpy()[direct];probs=prob.numpy()[direct];rr=rho.numpy()[direct,0]
    act=bits(a);diff=act*g-target
    assert np.isfinite(g).all()
    cases=[r for i,r in enumerate(rows) if direct[i]]
    events=[]
    for i,r in enumerate(cases):
        maxerr=float(np.abs(diff[i]).max());rmse=float(np.sqrt(np.mean(np.square(diff[i],dtype=np.float64))))
        if r['native_valid']:
            assert maxerr<=1.e-5 and rmse<=1.e-6,(r['case_id'],maxerr,rmse)
        ev={k:r[k] for k in ('case_id','source_case','source_run','source','family','name','domain','word','first','top_id','expected','frame','split','span','prompt','input_ids','position','input_token','representative','colour','native_valid','pool_error','complete_answer','missing_full_reason','eos')}
        ev.update(row=i,p=float(probs[i]),rho=float(rr[i]),q=float((1.-float(probs[i]))/rr[i]),
            activity_rms=float(np.sqrt(np.mean(act[i].astype(float)**2))),
            zero_A=int((act[i]==0).sum()),zero_A_nonzero_g=int(((act[i]==0)&(g[i]!=0)).sum()),
            max_product_error=maxerr,rms_product_error=rmse,correct_first=r['word']==r['expected'])
        events.append(ev)
    np.savez_compressed(OUT/f'{split}-sensitivity.npz',ids=[r['case_id'] for r in events],g=g)
    write_lines(OUT/f'{split}-events.jsonl',events)
    print(f'{split}: {len(cases)}/{len(cases)}, max product discrepancy {np.max(np.abs(diff)):.3g}; {time.monotonic()-tick:.1f}s',flush=True)
