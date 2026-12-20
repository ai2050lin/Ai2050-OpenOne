"""Prospective Qwen3-14B USDA reserve. Reuse the exact P4464 sampler and scoring."""
import csv,hashlib
from contextlib import contextmanager
import p4467_panel as f
from p4467_panel import (np,BASE,old,m,r,u,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,subjects,execute,b)
ROOT=BASE/'natural'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='2d3dff8550ba412a1744410ace7399e14e00dc120b7cce3344c441cee7ed7b07'
RULE=('All 64 reserve species remaining after synonym audit. Same P4464 natural measurement, no '
 'substitutions. Engineering pilot 8 then main 56, pass unique full vocabulary colour first token '
 '>=.65 overall and >=.55 per frame each. Exact single-token reference AND closed exact word '
 'under greedy at most 5 tokens until quote/newline/EOS for every prompt for dual stability (>=20 '
 'main species needed for next two-part stage). Known genera. Store raw states at 4 endpoints all '
 '41 layers, and all valid products of B34 for fixed-address checks. No edit. '
 'Precommit downstream readouts before opening new responses: P4466 project common and aliases '
 'frozen keys and identical direction, measure BF16 local norm at all positions. Predict worst of '
 '56 main species on same field, maximum across 8 final rows, by top seven of prior list. '
 'Primary aliases genus-first requires >=80% directions and >=10 percentage points above better '
 'of lex and family-first, positive lower 95% by source family clusters. Report all 64 separately. '
 'Cross-name test: main query flips name, order AND frame, both candidate parts, no answer labels. '
 'Use cosine after subtracting old template mean pooled over parts. Preselected hs27 newline and '
 'hs33 final, z34 final and static noun mean. Main separate cross-species retrieval at fixed part '
 'and joint exact identity+part. Require both prespecified states improve vs static by >=10 points '
 'and lower family bootstrap positive, >=50% joint, report token-disjoint subset. All layer profiles '
 'exploratory. No editing conclusions. CUDA BF16 SDPA 8x64, head batch64. GPU>=12GiB/host>=9GiB, '
 'disk 9GiB, 2700s. Reserve has no novel genus or family. Development only.')
def prior():
    b.prior(f)
    r.verify_inputs()
    need(file_sha(f.D/'index.json')==REF and read(f.D/'conclusion.json')['passed'],'panel')
def questions():
    q=m.ident()
    plants=read(f.D/'panel.json')
    from tokenizers import Tokenizer
    import re
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    rows=[]
    for i,p in enumerate(plants):
        for name in ('common','scientific'):
            for form,(intro,nlabel,plabel) in enumerate(r.TASKS):
                for order in ('NP','PN'):
                    for field,part in [('flower','flower'),('fruitseed','fruit or seed')]:
                        text=intro+'\n';where={}
                        for k in order:
                            label,value=(nlabel,p[name]) if k=='N' else (plabel,part)
                            text+=label+':\n'
                            where[k]=(len(text),len(text)+len(value))
                            text+=value+'\n'
                        text+='The answer is "'
                        enc=tok.encode(text,add_special_tokens=False)
                        spans={k:[j for j,(u,v) in enumerate(enc.offsets) if u<end and v>start] for k,(start,end) in where.items()}
                        need(tok.decode(enc.ids)==text and len(enc.ids)<=59 and
                             set(re.findall('[a-z]+',text.lower())).isdisjoint(HUES),'prompt')
                        for k,(l,h) in where.items():need(tok.decode([enc.ids[j] for j in spans[k]])==text[l:h],'span')
                        pos=[spans['N'][-1],spans['P'][-1],max(spans['N']+spans['P'])+1,len(enc.ids)-1]
                        need(len(set(pos))==4 and pos[-1]>pos[2]>max(pos[:2]),'visible')
                        rows.append(dict(case_id=f"{p['case_id']}:{name}:{form}:{order}:{field}",symbol=p['case_id'],
                            item=i,family=p['family'],genus=p['genus'],noun=p[name],name=name,form=form,order=order,field=field,
                            text=text,spans=spans,ids=enc.ids,pos=pos,stage=p['stage'],
                            hint=bool(re.search('russet|mahogany|cherry|chestnut|olive|buttercup|milkweed|strawberry|sunflower|ash|rose|cotton|incarnata|canescens|buffalo|iris|plum|canescens',
                                (p['common']+' '+p['scientific']).lower())),newgenus=False,
                            gold=HUES.index(p[field]),source=p['url']))
    need(len(rows)==len(set(x['text'] for x in rows))==1024,'complete')
    need(not {x['text'] for x in rows}&{x['text'] for x in b.data()[0]['cases']},'new')
    return dict(**q,cases=rows)
def design():
    q=questions();s=dict(panel=REF,rows=[[x['symbol'],x['stage']] for x in q['cases']],forecast=file_sha(f.D/'forecast.json'))
    p=m.base_plan(__file__,[HERE/x for x in ['p4467_panel.py','p4464_cuda.py','p4464_run.py','p4464_score.py','p4466_run.py']],
        'P4467 新 64 个同属物种名与部位颜色，检验寻址及干扰名单的自然场',
        '检验模型是否区分同属异物和异名同物，测量跨题保护问题。','至少 20 个主样本双部位八问稳定。','先测真实生成，再对冻结方案测局部干扰。',
        '双部位标签含合并项，已知属、物种选择偏差和词形暗示。',RULE,'p4467-natural',1024,q,s,
        dict(layers=list(range(41)),readouts=['noun','part','newline','answer'],batch=8,pad=64,targets=['B34/U9998'],
             boundary='All endpoints; B34 all-position products, natural full-vocab first logits and continuation.'),s)
    p['acquisition'].update(inputs_sha256=digest([x['ids'] for x in q['cases']]),generation=dict(new_tokens=5,sampling=False,
        script_args=['--stop=quote,eos,newline']))
    p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,s
def run(q,s):
    import p4464_cuda as gpu,p4440_order as order
    save(D/'questions.json',q)
    prev=(gpu.D,gpu.PLAN,gpu.PF,order.Stream)
    work=[];lookup={}
    ix=np.full((1024,64),-1,np.int32)
    class Stream(order.Stream):
        @contextmanager
        def block(self,i):
            with super().block(i) as layer:
                tag='main' if (D/'main_hs00.npy').is_file() else 'pilot'
                if i!=34 or tag in work:
                    yield layer
                    return
                rows=[(j,x) for j,x in enumerate(q['cases']) if x['stage']==tag]
                count=0
                def collect(_,args):
                    nonlocal count
                    if count>=len(rows):return
                    bits=order.bits(args[0])
                    for v in bits:
                        j,x=rows[count];count+=1
                        for p in range(64-len(x['ids']),64):
                            z=v[p]
                            sig=hashlib.sha256(z).digest()
                            if sig not in lookup:
                                lookup[sig]=len(lookup)
                                dest.write(z.tobytes())
                            ix[j,p]=lookup[sig]
                with layer.mlp.down_proj.register_forward_pre_hook(collect):yield layer
                need(count==len(rows),'capture')
                work.append(tag)
    gpu.D,gpu.PLAN,gpu.PF,order.Stream=D,PLAN,PF,Stream
    try:
        with (D/'product.u16').open('xb') as dest:gpu.run(q)
    finally:
        gpu.D,gpu.PLAN,gpu.PF,order.Stream=prev
    need(work==['pilot','main'],'groups')
    np.save(D/'index_map.npy',ix)
def zmap():
    ix=np.load(D/'index_map.npy')
    return ix,np.memmap(D/'product.u16',dtype=np.uint16,mode='r',shape=(int(ix.max())+1,17408))
def score(q,s,first):
    import p4464_score as ev
    orig=ev.D;ev.D=D
    try:report,table,species=ev.score(q)
    finally:ev.D=orig
    ix,z=zmap()
    need(z.nbytes==(D/'product.u16').stat().st_size and len(np.unique(ix))==len(z)+1,'unique')
    for row,x in zip(ix,q['cases'],strict=True):need(np.array_equal(row>=0,np.arange(64)>=64-len(x['ids'])),'coverage')
    end=np.concatenate([np.load(D/(t+'_B34.npz'))['product'] for t in ['pilot','main']])
    need(np.array_equal(z[ix[:,-1]],end),'product')
    report.update(unique=len(z),positions=int((ix>=0).sum()))
    return report,table,species
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,9)
