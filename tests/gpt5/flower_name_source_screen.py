"""Screen original heads and MLP units for the replicated *answer preference* under genus changes."""
from collections import defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode
from zipfile import ZipFile, ZIP_DEFLATED
import os
import shutil
import sys
import time
import numpy as np
from flower_rectangle_qwen import ROOT,OUT as BASE,P,versions as parent_versions
from flower_rectangle_material import read,rows,save,file_sha,digest,checked_dir,validate_plan,Client,runtime_identity,write_lines,COLORS
from fruit_history_path import unit_attribution
from long_color_binding import progress

D=BASE/'source-screen';ENTRY=Path(__file__).resolve();METHOD='botanical-genus-choice-native-source-screen.v1'
RULE=dict(endpoint='Replicated input manipulation: what pushes Qwen towards its own chosen colour versus the colour chosen for a genuine different genus with the very same epithet? Training exposure and correct reference colour are unknown to the selector. Strictly discovery input only. Confirm behaviour data were already observed and the 24 distinct reserve quartets remain unmeasured.',
    source='At final prompt position reconstruct sum_j softmax(QK)[j] V[j] for each query head over all genus tokens, all epithet tokens, and first shared post-name token. Native 128 channels plus O slice give per-head residual vector; use float32 projected L2 distances of those natural writes for changing only genus and only epithet. For each head in each wording take the two genus-swap edges and two epithet-swap edges, averaged within family and then across families. Specificity score = genus-origin distance under genus swap minus max(genus-origin under epithet swap, epithet-origin under genus swap, epithet-origin under epithet swap). Rank by smaller of the two wording scores. Single highest head passes observational nomination only if both wording scores >.02 residual L2 and both >10% of own genus distance. Report the post-name source and all ranks, including failures. It can carry information via residual bypass. Position and source-length effects require independent perturbations.',
    units='For discovery prompts where full natural basic colours differ after genus swap, define margin logsumexp(own first-token colour variants) minus logsumexp(donor variants). Rank all 17408 final MLP units by A times analytic gradient through down projection and final RMSNorm in float32. Equalize family weights for families with eligible contrasts in each wording; freeze top eight by smaller of two means. Require >=12 independently informative quartets in each wording, each selected minimum positive. This approximation estimates local sensitivity, not necessity. Same outputs and incomplete answers recorded as missing contrast. Cross-check all original BF16 G/U/A, post and final residual and unrestricted first-token argmax against parent, 192/192 exact or no promotion.',
    future='Freeze this selection before all reserve behaviour. Next: test on untouched 24 quartets and two fresh wordings. Reapply frozen genus-vs-epithet behaviour gate. Predict larger genus-origin head write change and reduced own-vs-donor preference after redirecting that head source to the counterfactual genus (vs real residual L2-matched rotations and matched alternative source), monitor predicted direction even when first word unchanged. Separately substitute B39 group gate only, up only, product and reinstate recipient through native model, quantify remaining bypass; select controls without outcome, require realized L2 ratio .95..1.05, exact restoration, family intervals. Natural colour truth is an independent gate. No reserve forward in this discovery.')

def versions():
    return parent_versions()|{n:file_sha(ROOT/n) for n in ('tests/gpt5/fruit_history_path.py','tests/gpt5/flower_name_source_screen.py')}

def freeze(parent,token):
    checked_dir(D,2*2**30,operation='登记真实学名选词的来源与末层发现')
    summary=read(parent/'conclusion.json');p=read(parent/'protocol.json')
    assert 'genus' in summary['confirmed'] and summary['unopened']==192
    client=Client(token_file=token);rid=summary['run'];ack=client.request('/runs/'+rid+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles']
    queries=[]
    for k,term in [('method',METHOD),('q','属名'),('q','来源头'),('q','末层单元')]:
        a=client.request('/runs?'+urlencode({k:term,'limit':30}));queries.append(dict(term=term,n=a['total'],runs=[q['id'] for q in a['items']]))
    if queries[0]['n']:raise RuntimeError('Method already registered; inspect and reuse exact match')
    files={r['name']:r['sha256'] for r in ack['artifacts'] if r['name'] in ('protocol.json','questions.jsonl','case_results.jsonl','conclusion.json') or r['name'].startswith('discovery-') and r['name'].endswith('-B39.npz')}
    for n,h in files.items():assert file_sha(parent/n)==h
    save(D/'history.json',dict(parent=rid,work=parent.name,receipt=ack['receipt_sha256'],files=files,queries=queries))
    qs=[q for q in rows(parent/'questions.jsonl') if q['stage']=='discovery']
    assert len(qs)==192 and len({q['family_id'] for q in qs})==24
    write_lines(D/'questions.jsonl',qs);h=file_sha(D/'questions.jsonl');version=versions();src=p['analysis']['selection']
    s=dict(rules=RULE,versions=version,history=file_sha(D/'history.json'),width=src['width'],batch=8,choices=src['choices'])
    study=p|dict(title='只换植物属名引起的颜色选词：四十层来源写入与末层梯度候选',objective='在无资料植物问答中找出偏向属名的来源头与对本题色词有贡献的末层组，区分种加词和后缀写入。',principle=RULE['source'],criteria=RULE['units']+RULE['source'],hypothesis='固定种加词换属时，至少一个头输送的属名来源写入在两种问法中更易改变。',alternatives='多个来源分散作用，后缀旁路，通用选词或局部线性近似。',entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
        dataset=p['dataset']|dict(id='botanical-genus-native-discovery',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([q['case_id'] for q in qs]),exposure=RULE['endpoint']),
        acquisition=p['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,entrypoint_sha256=file_sha(ENTRY),code_sha256=digest(version),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy_steps=1,batch=8,width=s['width']),capture=dict(layers=list(range(40)),readouts=['final prompt'],boundary='QK mass, source-specific 128-channel values, projected natural single-factor differences; B39 attribution and exact BF16 identity check.')),
        analysis=dict(method_version=METHOD,selection=s,code_sha256=digest(version),scoring_sha256=digest(RULE),required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(study);save(D/'plan.json',study);print('Frozen',len(qs),digest(study),flush=True)

def collect():
    import torch as t
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='全头原生来源写入与 B39 梯度筛选')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);width=s['width'];rid=read(qp.parent/'review.json')['server_run_id']
    assert digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256'] and s['versions']==versions()
    P.checked_model_snapshot();h=read(D/'history.json');assert file_sha(D/'history.json')==s['history']
    parent=BASE.parent/'routine-work'/h['work'];assert all(file_sha(parent/n)==v for n,v in h['files'].items())
    answers={r['case_id']:r for r in rows(parent/'case_results.jsonl') if r['stage']=='discovery'}
    original={};cases=[];shape=(len(qs),40,40,3);mass=np.zeros(shape,np.float32);distance=np.zeros(shape+(2,),np.float32);attrs=[];fieldfiles=[];native=[]
    for n in h['files']:
        if n.endswith('.npz'):
            with np.load(parent/n) as z:
                arrays={k:z[k] for k in ('g','u','a','post','y')}
                for i,key in enumerate(z['ids'].tolist()):original[key]={k:a[i] for k,a in arrays.items()}
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
        m=Engine();start=time.monotonic()
        try:
            chunks=[]
            for i in range(0,len(qs),8):
                group=qs[i:i+8];ids=t.full((8,width),m.tok.pad_token_id,device='cuda',dtype=t.long)
                valid=t.zeros_like(ids,dtype=t.bool);mask=t.zeros((8,3,width),device='cuda')
                for j,q in enumerate(group):
                    partner=group[j^2];assert partner['family_id']==q['family_id'] and partner['frame']==q['frame'] and partner['j']==q['j'] and partner['i']!=q['i'] and group[j^1]['i']==q['i']
                    q['own']=answers[q['case_id']]['word'];q['other']=answers[partner['case_id']]['word']
                    length=len(q['input_ids']);pad=width-length;ids[j,pad:]=t.tensor(q['input_ids'],device='cuda');valid[j,pad:]=True
                    for k,loc in enumerate([q['g_positions'],q['e_positions'],[q['e_positions'][-1]+1]]):mask[j,k,[pad+j0 for j0 in loc]]=1
                chunks.append(dict(qs=group,x=m.decoder.embed_tokens(ids).cpu(),v=valid,regions=mask))
            triangle=t.ones(width,width,device='cuda',dtype=t.bool).tril();ig=t.arange(8,device='cuda')^2;ie=t.arange(8,device='cuda')^1
            zgroup=[]
            for b in range(40):
                with m.block(b) as layer:
                    ow=layer.self_attn.o_proj.weight.float().reshape(5120,40,128).permute(1,2,0).contiguous()
                    gram=ow@ow.transpose(1,2);state=[]
                    for ix,c in enumerate(chunks):
                        x=c['x'].cuda();valid=c['v'];q,k,v=m.qkv(layer,x,m.rope(x,(valid.cumsum(-1)-1).masked_fill(~valid,0)))
                        prob=m.read(q[:,:,-1:],k,valid[:,None,None,:]);weights=prob[:,:,None,:]*c['regions'][:,None,:,:]
                        z=t.einsum('bhrt,bhtd->bhrd',weights,v.float().repeat_interleave(m.groups,dim=1));state.append(z.cpu().numpy())
                        ids=slice(ix*8,ix*8+8);mass[ids,b]=weights.sum(-1).cpu().numpy()
                        for d,jj in enumerate((ig,ie)):
                            diff=z-z[jj];sq=(t.einsum('bhrk,hkd->bhrd',diff,gram)*diff).sum(-1)
                            distance[ids,b,:,:,d]=sq.clamp_min(0).sqrt().cpu().numpy()
                        att=m.attention(layer,q,k,v,triangle&valid[:,None,None,:]).reshape_as(x);post=x+layer.self_attn.o_proj(att);hn=layer.post_attention_layernorm(post)
                        g=layer.mlp.gate_proj(hn);u=layer.mlp.up_proj(hn);a=layer.mlp.act_fn(g)*u;y=post+layer.mlp.down_proj(a);c['x']=y.cpu()
                        if b==39:
                            mask=[q['own'] in COLORS and q['other'] in COLORS and q['own']!=q['other'] for q in c['qs']]
                            ins=np.full((8,17408),np.nan,dtype=np.float32)
                            if any(mask):ins[mask]=unit_attribution(m,layer,a[:,-1][mask],y[:,-1][mask],[q for q,use in zip(c['qs'],mask) if use],s['choices']).cpu().numpy()
                            attrs.append(ins);top=m.logits(y[:,-1]).argmax(-1).tolist()
                            vals={key:tensor[:,-1].contiguous().view(t.uint16).cpu().numpy() for key,tensor in [('g',g),('u',u),('a',a),('post',post),('y',y)]}
                            for j,question in enumerate(c['qs']):
                                key=question['case_id'];record=answers[key];same={k:np.array_equal(ar[j],original[key][k]) for k,ar in vals.items()};native.append(all(same.values()) and top[j]==record['first_token_id'])
                                cases.append(dict(case_id=key,output=record['output'],expected=question['expected'],donor=question['other'],contrast=mask[j],original_bits=same,top=top[j],expected_top=record['first_token_id']))
                    zgroup.append(np.concatenate(state))
                    if (b+1)%5==0:
                        name=f'source-values-B{b-4:02d}-{b:02d}.npz';np.savez_compressed(w/name,bits=np.stack(zgroup),layers=np.arange(b-4,b+1),roles=['genus','epithet','next'],ids=[q['case_id'] for q in qs]);fieldfiles.append(name);zgroup=[]
                        progress('实存属名：全部查询头 3 个来源的写入与配对距离',b+1,40,start,m)
        finally:m.close()
    attr=np.concatenate(attrs);ids=[q['case_id'] for q in qs];scores=[];own=[];means=[];counts=[]
    for fr in (0,1):
        ix=[i for i,q in enumerate(qs) if q['frame']==fr];avg=distance[ix].mean(0)
        scores.append(avg[:,:,0,0]-np.maximum.reduce([avg[:,:,0,1],avg[:,:,1,0],avg[:,:,1,1]]));own.append(avg[:,:,0,0])
        fam=defaultdict(list)
        for i in ix:
            if cases[i]['contrast']:fam[qs[i]['family_id']].append(attr[i])
        counts.append(len(fam));means.append(np.mean([np.mean(v,axis=0) for v in fam.values()],axis=0))
    score=np.min(scores,axis=0);b,head=map(int,np.unravel_index(np.argmax(score),score.shape));us=np.min(means,axis=0);units=np.argsort(-us,kind='stable')[:8].tolist()
    valid=all(native);hc=bool(valid and all(a[b,head]>.02 and a[b,head]>.1*f[b,head] for a,f in zip(scores,own)));uc=bool(valid and min(counts)>=12 and us[units[-1]]>0)
    candidate=dict(block=b,head=head,source='genus',score=[float(a[b,head]) for a in scores],base=[float(a[b,head]) for a in own],head_gate=hc,units=units,gradient_min=us[units].tolist(),contrast_families=counts,unit_gate=uc)
    for i,r in enumerate(cases):
        r.update(mass=mass[i,b,head].tolist(),distance=distance[i,b,head].tolist(),unit_attribution=attr[i,units].tolist() if r['contrast'] else None)
    np.savez_compressed(w/'discovery-summary.npz',ids=ids,mass=mass,distance=distance,attr=attr)
    write_lines(w/'case_results.jsonl',cases);save(w/'conclusion.json',dict(run=rid,parent=h['parent'],state='completed',n=len(qs),exact=sum(native),candidate=candidate))
    shutil.copyfile(D/'history.json',w/'history.json')
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
    roles={n:'native_field' for n in fieldfiles+['discovery-summary.npz']};roles.update({'sources.zip':'reproducibility','history.json':'reproducibility'})
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in roles.items()]))
    print('Frozen candidates',candidate,'exact',sum(native),'/',len(qs),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(Path(sys.argv[2]).resolve(strict=True),sys.argv[3])
    else:collect()
