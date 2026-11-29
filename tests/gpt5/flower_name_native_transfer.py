"""Prospective third-panel native intervention on the frozen botanical genus source."""
from collections import defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlencode
from zipfile import ZipFile,ZIP_DEFLATED
import os
import sys
import time
import numpy as np
from flower_name_source_screen import ROOT,D as SCREEN,BASE,P,versions as screen_versions,read,rows,save,file_sha,digest,checked_dir,validate_plan,Client,runtime_identity,write_lines,COLORS,progress
from flower_rectangle_qwen import B,S,evaluate
from fruit_competition_ops import bf,norm

D=BASE/'reserve-transfer';ENTRY=Path(__file__).resolve();METHOD='botanical-genus-native-reserve-transfer.v1'
RULE=dict(behavior='Previously unopened 24 real binomial quartets, two entirely new frames (192 prompts). Run greedy complete answers. Require the identical parent genus preference gate across both frames. If failed retain actual answers/fields and no causal edits. True-colour claim requires separate parent factual gate. Clinical or species-level correctness is never inferred from an answer preference.',
    source='Use the previously frozen head, own genus/epithet / first post-name location, same epithet counterpart from different genus. In native final-position head channels replace its genus-origin sum pV with its paired counterpart. Also delete that contribution, restore native channels and re-propagate, replace epithet-origin sum with donor as an alternative direction scaled to the authentic genus swap dose, and rotate genus direction (roll by 37, alternating sign, normalized in W_O residual space). Score own minus donor word-group logit margin, conditional on both original complete words being basic and different; all same-word pairs retained separately. Record matched realized post-attention residual dose ratios [.95,1.05] and min .01, exact restoration across downstream blocks/full vocabulary and baseline match to free generation. Require >=12 informative families and >=80% retained among informative families, all admissible opposite directed contrasts in each retained family valid. For both wordings the lower 99% family bootstrap >0 and mean benefit >.25 logit over each prespecified control. Test natural genus swap against endogenous model colour words, not against external true colour. Alternative-source scale >2 flagged as extrapolation, exclude from matched primary. Also report swap vs native irrespective of dose, flips and full-vocab KL.',
    downstream='At B39 in the perturbed background replace the discovered eight gates only, up values only, native products, pre-MLP residual alone, or all other products with their clean recipient values. Recompute actual BF16 outputs. For each route compare rescue to signed permutation (roll 137, alternate sign) of its own terminal residual difference matched to realized .95..1.05. Require each frame >.10 logit net increase and lower 99% >0 with >=12 and >=80% informative families as above. Independent validation of specific head->group mediation requires both head and product gates. Report G and U separately; overlapping effects are nonadditive. Do not ascribe a percentage purely from a ranking.',
    power='24 family units per frame; count discordant natural pairs, actual matched family count and uncertainty. For n=12,16,24 sign-test power at direction rate .8, alpha .025, is .558,.598,.811 respectively. Three analyses separate: natural behaviour, source transfer beyond matched controls, downstream rescue. All arms and genuine failures retained; no threshold, candidate, or alternate source chosen after opening.')
RULE['source']+=' For the primary source comparison, set the common projected dose to min(norm(WO genus direction),norm(WO epithet direction)), no amplification, fit the matched_genus, rotate and epithet_control channels to this common dose before BF16 rounding. The full natural genus swap and its full-dose rotation are reported separately and drive the downstream rescue. The primary paired test compares matched_genus to each of its two controls.'
ARMS=('native','genus','delete','matched_genus','rotate','rotate_full','epithet_control','restore')
RESCUE=('G','U','A','bypass','other')
def versions():
    return screen_versions()|{n:file_sha(ROOT/n) for n in ('tests/gpt5/fruit_competition_ops.py','tests/gpt5/flower_name_native_transfer.py')}
def freeze(parent,token):
    checked_dir(D,2*2**30,operation='首次开封前冻结属名干预的独立验证')
    r=read(parent/'conclusion.json');c=r['candidate'];assert c['head_gate'] and c['unit_gate'] and r['exact']==192
    client=Client(token_file=token);ack=client.request('/runs/'+r['run']+'/receipt?verify=true')
    assert ack['readback_verified'] and not ack['missing_core_roles'] and next(x['sha256'] for x in ack['artifacts'] if x['name']=='conclusion.json')==file_sha(parent/'conclusion.json')
    history=[]
    for k,v in [('method',METHOD),('q','属名'),('q','竞争行')]:
        hit=client.request('/runs?'+urlencode({k:v,'limit':30}));history.append(dict(term=v,n=hit['total'],runs=[x['id'] for x in hit['items']]))
    if history[0]['n']:raise RuntimeError('Registered equivalent run exists; inspect before repeating')
    p=read(BASE/'plan.json');qs=[q for q in rows(BASE/'questions.jsonl') if q['stage']=='reserve'];assert len(qs)==192
    behavior=read(ROOT/read(BASE/'work.json')['path']/'conclusion.json')
    assert 'genus' in behavior['confirmed'] and behavior['unopened']==len(qs)
    save(D/'freeze.json',dict(candidate=c,parent=r['run'],receipt=ack['receipt_sha256'],behavior=behavior['run'],lookups=history))
    write_lines(D/'questions.jsonl',qs);h=file_sha(D/'questions.jsonl');vv=versions();s=p['analysis']['selection']
    cfg=dict(versions=vv,rules=RULE,candidate=c,freeze=file_sha(D/'freeze.json'),width=s['width'],choices=s['choices'],batch=8)
    plan=p|dict(title='无资料新属的颜色偏好：分源头交换与末层门、值和残差恢复',objective='在预留独立植物四格中直接检验改变属名来源写入能否改变 Qwen 的原生选词，并区分末层中介。',hypothesis='换属来源后原属选词优势比两种等剂量控制更低，恢复八单元乘积会部分挽回。',principle=RULE['source'],criteria=RULE['behavior']+RULE['source']+RULE['downstream'],alternatives='属名效应由其他头和后缀转送，或末层其他单元与已有残差承担。',entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
       dataset=p['dataset']|dict(id='botanical-genus-reserve-causal',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest([q['case_id'] for q in qs]),exposure=RULE['behavior']),
       acquisition=p['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,entrypoint_sha256=file_sha(ENTRY),code_sha256=digest(vv),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],width=s['width'],batch=8,max_new_tokens=S.CAP,greedy=True),capture=dict(layers=[c['block'],39],readouts=['name positions','final prompt'],boundary=RULE['source']+RULE['downstream'])),
       analysis=dict(method_version=METHOD,selection=cfg,code_sha256=digest(vv),scoring_sha256=digest(RULE),required_artifact_roles=['questions','results','native_field','case_results']))
    validate_plan(plan);save(D/'plan.json',plan);print('Frozen reserve native validation',digest(plan),flush=True)

def rotate(x,k):
    y=x.roll(k,-1).clone();y[:,::2]*=-1;return y

def intervene(m,group,s,w,label):
    t=m.t;block=s['candidate']['block'];head=s['candidate']['head'];ui=s['candidate']['units'];width=s['width'];sl=slice(head*128,(head+1)*128)
    start=time.monotonic();chunks=[];ix=t.arange(8,device='cuda')^2;triangle=t.ones(width,width,device='cuda',dtype=t.bool).tril()
    for i in range(0,len(group),8):
        batch=group[i:i+8];ids=t.full((8,width),m.tok.pad_token_id,device='cuda',dtype=t.long);valid=t.zeros_like(ids,dtype=t.bool);regions=t.zeros((8,3,width),device='cuda')
        for j,q in enumerate(batch):
            assert batch[j^2]['family_id']==q['family_id'] and batch[j^2]['frame']==q['frame'] and batch[j^2]['j']==q['j'] and batch[j^2]['i']!=q['i']
            n=len(q['input_ids']);pad=width-n;ids[j,pad:]=t.tensor(q['input_ids'],device='cuda');valid[j,pad:]=True
            for k,loc in enumerate([q['g_positions'],q['e_positions'],[q['e_positions'][-1]+1]]):regions[j,k,[pad+v for v in loc]]=1
        chunks.append(dict(rows=batch,states={'native':m.decoder.embed_tokens(ids).cpu()},v=valid,pos=(valid.cumsum(-1)-1).masked_fill(~valid,0),reg=regions,field={},scores={},tops={},kl={},dose={},exact=t.ones(8,dtype=t.bool,device='cuda')))
    for b in range(40):
        with m.block(b) as l:
            for c in chunks:
                nextx={};ends={};basevals={};directions={}
                for arm in (ARMS if b>=block else ('native',)):
                    if b!=block or arm=='native':
                        x=c['states'][arm].cuda();q,k,v=m.qkv(l,x,m.rope(x,c['pos']))
                        z=m.attention(l,q,k,v,triangle&c['v'][:,None,None,:]).reshape_as(x)
                    zz=z
                    if b==block:
                        if arm=='native':
                            p=m.read(q[:,:,-1:],k,c['v'][:,None,None,:])[:,head];vv=v[:,head//m.groups].float();src=t.einsum('bt,brt,btd->brd',p,c['reg'],vv)
                            dg=src[ix,0]-src[:,0];de=src[ix,1]-src[:,1];ow=l.self_attn.o_proj.weight[:,sl].float();r=rotate(dg,37)
                            if not (w/'head-WO.npy').exists():np.save(w/'head-WO.npy',ow.cpu().numpy())
                            length=lambda a:norm(a@ow.T);n=length(dg);ne=length(de);common=t.minimum(n,ne);scale=common/ne.clamp_min(1e-12);c['scale']=scale.tolist()
                            directions={'genus':dg,'delete':-src[:,0],'matched_genus':dg*(common/n.clamp_min(1e-12))[:,None],'rotate':r*(common/length(r).clamp_min(1e-12))[:,None],'rotate_full':r*(n/length(r).clamp_min(1e-12))[:,None],'epithet_control':de*scale[:,None],'restore':dg}
                            c['field'].update(prob=p.cpu().numpy(),q=bf(q[:,head,-1]),k=bf(k[:,head//m.groups]),v=bf(v[:,head//m.groups]),source=src.cpu().numpy(),full_head=bf(z[:,-1,sl]),region=c['reg'].bool().cpu().numpy())
                        else:
                            zz=z.clone();zz[:,-1,sl]=(z[:,-1,sl].float()+directions[arm]).to(z.dtype)
                            if arm=='restore':zz[:,-1,sl]=z[:,-1,sl]
                    post=x+l.self_attn.o_proj(zz)
                    if b==block:
                        if arm=='native':p0=post[:,-1].float().clone()
                        c['dose'][arm]=norm(post[:,-1].float()-p0).tolist()
                    hn=l.post_attention_layernorm(post);g=l.mlp.gate_proj(hn);u=l.mlp.up_proj(hn);a=l.mlp.act_fn(g)*u;y=post+l.mlp.down_proj(a)
                    if arm=='native':baseline=y
                    if arm=='restore':c['exact']&=(y==baseline).flatten(1).all(-1)
                    if b<39:nextx[arm]=y.cpu();continue
                    ends[arm]=y[:,-1].clone()
                    if arm in ('native','genus'):
                        for key,val in [('g',g[:,-1,ui]),('u',u[:,-1,ui]),('a',a[:,-1]),('post',post[:,-1]),('end',y[:,-1])]:
                            c['field'][arm+'_'+key]=bf(val)
                    if arm=='native':basevals=dict(g=g[:,-1,ui].clone(),u=u[:,-1,ui].clone(),a=a[:,-1].clone(),post=post[:,-1].clone())
                    if arm=='genus':
                        for name in RESCUE:
                            za=a.clone();po=post
                            if name=='G':za[:,-1,ui]=l.mlp.act_fn(basevals['g'])*u[:,-1,ui]
                            if name=='U':za[:,-1,ui]=l.mlp.act_fn(g[:,-1,ui])*basevals['u']
                            if name=='A':za[:,-1,ui]=basevals['a'][:,ui]
                            if name=='bypass':po=post.clone();po[:,-1]=basevals['post']
                            if name=='other':za[:,-1]=basevals['a'];za[:,-1,ui]=a[:,-1,ui]
                            dest=(po+l.mlp.down_proj(za))[:,-1];ends[name]=dest
                            delta=dest.float()-ends['genus'].float();ctrl=(ends['genus'].float()+rotate(delta,137)).to(y.dtype)
                            ends[name+'_rot']=ctrl;c['dose'][name]=norm(delta).tolist();c['dose'][name+'_rot']=norm(ctrl.float()-ends['genus'].float()).tolist()
                c['states']=nextx
                if b==39:
                    for name,end in ends.items():
                        logits=m.logits(end);lp=logits.float().log_softmax(-1)
                        if name=='native':base_lp=lp;base_logits=logits
                        if name=='restore':c['exact']&=(logits==base_logits).all(-1)
                        c['scores'][name]=B.logits_info(logits,s['choices']).tolist();c['tops'][name]=logits.argmax(-1).tolist();c['kl'][name]=(base_lp.exp()*(base_lp-lp)).sum(-1).tolist()
        if b==0 or (b+1)%5==0:progress('全新植物属的原生交换与末层恢复 '+label,b+1,40,start,m)
    name='native-path-'+label+'.npz';np.savez_compressed(w/name,ids=[q['case_id'] for q in group],**{k:np.concatenate([c['field'][k] for c in chunks]) for k in chunks[0]['field']})
    edits=[]
    for c in chunks:
        for i,q in enumerate(c['rows']):
            pick=lambda key:{k:v[i] for k,v in c[key].items()}
            scores=pick('scores');tops=pick('tops');own=q['word'];other=c['rows'][i^2]['word'];ok=own in COLORS and other in COLORS and own!=other
            margins={k:v[COLORS.index(own)]-v[COLORS.index(other)] for k,v in scores.items()} if ok else None
            edits.append(dict(case_id=q['case_id'],other=other,contrast=ok,scale=c['scale'][i],exact=bool(c['exact'][i]),baseline=(tops['native']==q['first_token_id'] and scores['native']==q['color_scores']),margins=margins,dose=pick('dose'),tops=tops,scores=scores,kl=pick('kl'),raw=name))
    return edits,name

def judge(rs):
    rng=np.random.default_rng(3152);frames=[]
    for fr in (0,1):
        frame=[r for r in rs if r['frame']==fr];exact=all(r['edit']['exact'] and r['edit']['baseline'] for r in frame);routes={}
        for arm,ctrl,sgn,threshold in [('matched_genus','rotate',-1,.25),('matched_genus','epithet_control',-1,.25),('genus','rotate_full',-1,.25)]+[(k,k+'_rot',1,.10) for k in RESCUE]:
            by=defaultdict(list)
            for r in frame:
                e=r['edit']
                if not e['contrast']:continue
                ds=e['dose'];valid=ds[arm]>=.01 and .95<=ds[ctrl]/max(ds[arm],1e-12)<=1.05 and (ctrl!='epithet_control' or e['scale']<=2.)
                by[r['family_id']].append((valid,sgn*(e['margins'][arm]-e['margins'][ctrl])))
            v=np.array([np.mean([x for _,x in group]) for group in by.values() if all(ok for ok,_ in group)])
            ci=np.quantile(v[rng.integers(len(v),size=(16000,len(v)))].mean(1),[.005,.995]).tolist() if len(v) else None
            routes[arm+'-'+ctrl]=dict(informative=len(by),valid=len(v),avg=float(v.mean()) if len(v) else None,ci99=ci,passed=bool(exact and len(v)>=max(12,.8*len(by)) and v.mean()>threshold and ci[0]>0))
        frames.append(dict(frame=fr,all_native_exact=exact,routes=routes,genus_first_changes=sum(r['edit']['tops']['genus']!=r['first_token_id'] for r in frame),deleted_first_changes=sum(r['edit']['tops']['delete']!=r['first_token_id'] for r in frame),genus_margin_drop=float(np.mean([r['edit']['margins']['native']-r['edit']['margins']['genus'] for r in frame if r['edit']['contrast']]))))
    same=[k for k in frames[0]['routes'] if all(f['routes'][k]['passed'] for f in frames)]
    return dict(frames=frames,replicated=same,source_pass=all('matched_genus-'+x in same for x in ('rotate','epithet_control')),product_pass='A-A_rot' in same)

def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='预留新属的真实行为和原模型因果验证');p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp)
    assert s['versions']==versions() and s['freeze']==file_sha(D/'freeze.json') and file_sha(qp)==p['dataset']['content_sha256'] and digest(p)==read(qp.parent/'preflight.json')['plan_sha256'];P.checked_model_snapshot()
    rec=[];rep=dict(run=read(qp.parent/'review.json')['server_run_id'],state='running',candidate=s['candidate']);arts={'sources.zip':'reproducibility'}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        z.write(D/'freeze.json','candidate-freeze.json')
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',rep);save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in arts.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'WIDTH',s['width']),patch.object(S,'BATCH',8):
        m=Engine()
        try:
            for off in range(0,len(qs),96):
                batch=[q|dict(cohort='reserve-'+str(off)) for q in qs[off:off+96]];native,out,n=S.strict_generate(m,batch,s,w);del native;arts[n]='native_field'
                for q,r in zip(batch,out,strict=True):
                    r.update({k:q[k] for k in ('stage','i','j','grade','distribution','truth_shape','informative','genus','epithet')});word=r['output'].strip().casefold() if r['eos'] else None;r['word']='gray' if word=='grey' else word
                rec+=out;flush()
            rep['behavior'],_=evaluate(rec);flush()
            if 'genus' in rep['behavior']['passed_routes']:
                for i in range(0,len(qs),32):
                    batch=[q|r for q,r in zip(qs[i:i+32],rec[i:i+32],strict=True)]
                    edits,n=intervene(m,batch,s,w,str(i));arts[n]='native_field';arts['head-WO.npy']='native_field'
                    for r,e in zip(rec[i:i+32],edits,strict=True):assert r['case_id']==e['case_id'];r['edit']=e
                    flush()
                rep['causal']=judge(rec)
            else:
                for r in rec:r['missing']='预留组属名选词行为门未过，未执行路径干预。'
        finally:m.close()
    rep.update(state='completed',measured=len(rec),edits=sum('edit' in r for r in rec));flush()

if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(Path(sys.argv[2]).resolve(strict=True),sys.argv[3])
    else:collect()
