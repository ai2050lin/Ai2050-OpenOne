"""Measure BF16 layout dependence on identical, unaided Qwen fruit prompts."""
import os
from pathlib import Path
import shutil
import sys
from functools import partial
from unittest.mock import patch
import time

from unaided_cultivar_parts import OUT as CULTIVAR, ROOT, COLORS, MODEL, POSITIONS
from unaided_cultivar_parts import checked_dir, read, save, digest, file_sha, lines, write_lines, validate_plan, runtime_identity

ENTRY = ROOT/'tests/gpt5/unaided_native_layout.py'
OUT = CULTIVAR.parent/'unaided_native_layout_v1'
PARENT = Path(read(CULTIVAR/'work.json')['work'])
WHY = '相同模型输入独立交叉位置偏移与批次行，测量绿黄选词相对分的数值误差；只重算首步。'
METHOD = 'unaided-fruit-bf16-layout-cross.v1'
STARTS = ('right0','right1','right7','native','native-1','native-7')
FIELDS = ('embed','attention0','after0','before20','write20','after20','after39')
WIDTH = 112
RULES = dict(inputs='Exactly eight exposed parent prompts: Hayward and Hort16A; skin and outer flesh; both frozen English frames. Same 8 prompts in every batch. No new independent families. No continuation or unit intervention.',
             layout='112 physical slots, 8 rows. Six physical starts crossed with rotations 0 and 3. One exact duplicate of right0/rotation0. Preserve logical ids and RoPE positions, gather the true final token. Check valid-query attention masks against lower triangles.',
             controls='Bit-exact B0/B20/B39 measured fields, all vocabulary logits and token winners on exact repeat and row-only moves. Same absolute start across different suffixes requires identical name-end fields; old native layout must reproduce parent stored common fields, spelling logits and first token.',
             endpoints='Flesh G=max(green spelling logits)-max(yellow spelling logits). For each wording compare paired D=G(Hayward)-G(Hort16A) and independent worst=min(G_Hayward)-max(G_Hort16A). Report whether every G keeps sign, top token is stable, each independent worst >=1 and max change in paired D from parent <=0.5. Old free-generation gate stays failed. Signed difference cannot alone establish memory storage.')


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结原题同输入数值对照')
    hist=read(OUT/'history.json')
    assert hist['queries'][0]['total']==0 and hist['parent']==read(PARENT/'closeout.json')['run']
    for name,sha in hist['files'].items():
        assert file_sha(PARENT/name)==sha
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    base=[q for q in lines(PARENT/'questions.jsonl') if q['id'] in ('hayward','hort') and q['part'] in ('skin','outer flesh')]
    assert len(base)==8
    rows=[]
    trials=[(start,rot,0) for start in STARTS for rot in (0,3)]+[('right0',0,1)]
    for trial,(layout,rot,rep) in enumerate(trials):
        group=[]
        for i,q in enumerate(base):
            assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
            length=len(q['input_ids'])
            start=int(layout[5:]) if layout.startswith('right') else WIDTH-length-({'native':0,'native-1':1,'native-7':7}[layout])
            assert 0<=start<=WIDTH-length
            group.append(q|dict(source=q['case_id'],case_id=f"{q['case_id']}|{layout}|r{rot}|{rep}",
                                trial=trial,layout=layout,rotation=rot,repeat=rep,row=(i+rot)%8,start=start))
        rows.extend(sorted(group,key=lambda x:x['row']))
    write_lines(OUT/'questions.jsonl',rows)
    p=read(PARENT/'protocol.json'); sha=file_sha(OUT/'questions.jsonl'); code=file_sha(ENTRY)
    deps={s:file_sha(ROOT/s) for s in ('tests/gpt5/unaided_layout_score.py','tests/gpt5/unaided_colour_run.py','tests/glm5/kv_bf_q14.py','tests/glm5/long_color_binding.py','tests/gpt5/unaided_cultivar_parts.py')}
    plan=p|dict(title='无档案同一原题的数值校准与品种颜色差复核',objective=WHY,principle=RULES['layout'],
       hypothesis='固定逻辑提示时，仅变批次行或左右填充，仍应保持两个品种在两种问法下的首步差异。',
       alternatives='BF16 运算随物理位置产生数值变化；浅层读出和选词偏好分别核验。',criteria=RULES['controls']+' '+RULES['endpoints'],
       entrypoint_sha256=code,dataset=p['dataset']|dict(id=METHOD,case_count=len(rows),revision=sha,content_sha256=sha,
             questions_file_sha256=sha,split_manifest_sha256=digest(trials),exposure=RULES['inputs']),
       acquisition=p['acquisition']|dict(seed=3207,entrypoint_sha256=code,code_sha256=digest(deps),environment_sha256=digest(runtime_identity()),
             questions_file_sha256=sha,inputs_sha256=digest([(q['input_ids'],q['start'],q['row']) for q in rows]),
             generation=p['acquisition']['generation']|dict(max_new_tokens=1,width=WIDTH),
             capture=p['acquisition']['capture']|dict(boundary='BF16 embedding, B0 attention before O, B0 residual, B20 pre/write/post and B39 residual; full first-token logits. Prefix Q/K/V checksums at B0.')),
       analysis=p['analysis']|dict(method_version=METHOD,code_sha256=digest(deps),scoring_sha256=digest([RULES,deps]),
             selection=dict(choices=p['analysis']['selection']['choices'],rules=RULES,dependencies=deps,history=file_sha(OUT/'history.json'))))
    validate_plan(plan);save(OUT/'protocol.json',plan)
    print('Frozen',len(rows),'observations of',len(base),'original questions.',flush=True)


def execute():
    import hashlib
    import numpy as np
    import torch as t
    from unaided_colour_run import checked_model_snapshot,progress
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    from unaided_layout_score import score
    w=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True)
    rc=Path(os.environ['AI2050_TEST_QUESTIONS']).parent
    for src in (rc/'protocol.json',rc/'questions.jsonl',rc/'preflight.json',OUT/'history.json',OUT/'registration.json'):
        shutil.copyfile(src,w/src.name)
    p=read(w/'protocol.json'); hist=read(w/'history.json')
    assert read(w/'registration.json')['id']==read(rc/'review.json')['server_run_id']
    assert file_sha(ENTRY)==p['entrypoint_sha256'] and file_sha(w/'questions.jsonl')==p['dataset']['content_sha256']
    assert digest(p)==read(w/'preflight.json')['plan_sha256'] and file_sha(w/'history.json')==p['analysis']['selection']['history']
    for n,h in (p['analysis']['selection']['dependencies']|{}).items():assert file_sha(ROOT/n)==h
    for n,h in hist['files'].items():assert file_sha(PARENT/n)==h
    checked_dir(w,4*2**30,operation='同原题实测首词与原场')
    qs=lines(w/'questions.jsonl');print('Starting BF16 snapshot check for 13 batches of 8, 40 layers.',flush=True)
    checked_model_snapshot()
    start=time.monotonic(); saved={}; outputs=[]; batch=8
    def bits(x):
        return x.contiguous().cpu().view(t.uint16).numpy()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
        m=Engine()
        try:
            tri=t.ones(WIDTH,WIDTH,device='cuda',dtype=t.bool).tril()
            ixrow=t.arange(batch,device='cuda')[:,None]; chunks=[]
            for group in range(len(qs)//batch):
                rows=qs[group*batch:(group+1)*batch]
                ids=t.full((batch,WIDTH),m.tok.pad_token_id,device='cuda',dtype=t.long); valid=t.zeros_like(ids,dtype=t.bool); sites=[]
                for j,q in enumerate(rows):
                    assert j==q['row'] and group==q['trial']
                    a=q['start']; end=a+len(q['input_ids']);ids[j,a:end]=t.tensor(q['input_ids'],device='cuda')
                    valid[j,a:end]=True;sites.append([a+u for u in q['sites']])
                mask=valid[:,None,None,:]&tri; pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                for j,q in enumerate(rows):
                    a=q['start']; n=len(q['input_ids']);logical=t.arange(n,device='cuda')
                    assert t.equal(pos[j,a:a+n],logical)
                    assert t.equal(mask[j,0,a:a+n,a:a+n],logical[None,:]<=logical[:,None])
                    assert not mask[j,0,a:a+n,:a].any() and not mask[j,0,a:a+n,a+n:].any()
                sites=t.tensor(sites,device='cuda');x=m.decoder.embed_tokens(ids)
                chunks.append(dict(rows=rows,mask=mask,pos=pos,sites=sites,x=x.cpu(),fields={'embed':bits(x[ixrow,sites])},hashes=[]))
            for bi in range(40):
                with m.block(bi) as layer:
                    for c in chunks:
                        x=c['x'].cuda();idx=c['sites'];q,k,v=m.qkv(layer,x,m.rope(x,c['pos']))
                        if bi==0:
                            for j,r in enumerate(c['rows']):
                                a=r['start'];end=a+r['sites'][0]+1
                                c['hashes'].append([hashlib.sha256(bits(tensor[j,:,a:end]).tobytes()).hexdigest() for tensor in (q,k,v)])
                        z=m.attention(layer,q,k,v,c['mask']).reshape_as(x)
                        post=x+layer.self_attn.o_proj(z);write=layer.mlp(layer.post_attention_layernorm(post));y=post+write
                        if bi==0:c['fields'].update(attention0=bits(z[ixrow,idx]),after0=bits(y[ixrow,idx]))
                        if bi==20:c['fields'].update(before20=bits(post[ixrow,idx]),write20=bits(write[ixrow,idx]),after20=bits(y[ixrow,idx]))
                        if bi==39:c['fields']['after39']=bits(y[ixrow,idx])
                        c['x']=y.cpu() if bi<39 else y[ixrow[:,0],idx[:,-1]].contiguous().cpu()
                if bi%5==0 or bi==39:progress('layout prefill',bi+1,40,start,m)
            choices=p['analysis']['selection']['choices']
            for i,c in enumerate(chunks):
                logits=m.logits(c['x'].cuda());tops=logits.argmax(-1).tolist()
                name=f'layout-field-{i:02}.npz'
                np.savez_compressed(w/name,ids=[r['case_id'] for r in c['rows']],logits=bits(logits),**c['fields']);saved[name]=file_sha(w/name)
                for j,r in enumerate(c['rows']):
                    variants={color:logits[j,slots].float().tolist() for color,slots in zip(COLORS,choices,strict=True)}
                    outputs.append(dict(case_id=r['case_id'],first_id=tops[j],first_text=m.tok.decode([tops[j]]),variants=variants,
                                        prefix_qkv=c['hashes'][j],file=name,row=j))
        finally:m.close()
    write_lines(w/'native-answers.jsonl',outputs)
    save(w/'native.json',dict(files=saved,positions=POSITIONS,fields=FIELDS,width=WIDTH,batch=batch,seconds=time.monotonic()-start))
    score(w)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':execute()
