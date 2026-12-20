"""P4464. Natural CPU-prepared, CUDA-evaluated dual-name USDA development panel."""
import os,traceback,re
from tokenizers import Tokenizer
import p4464_material as m
from p4464_material import (a,src,host,cap,Path,need,np,parent,HERE,save,file_sha,read,check_write,
    validate_plan,runtime_identity,digest,GpuLease,color,f64,rms,margin,HUES,prev)
ROOT=m.ROOT/'natural'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='d820c106a6865d4e21b11d37018f292ea4c299a2fba43c59ce9bd6d1911a2075'
TASKS=[('Give the typical color of the requested part of this plant in one English word.','Plant','Part'),
 ('For the plant specified below, give the usual color of the indicated feature in one English word.','Name','Feature')]
RULE=('128 USDA development species. Two name types (English common, Latin binomial), two part fields '
 'flower and fruit or seed (USDA combined field only), two orders and two frames. No answers in input. '
 'First 16 species by fixed digest as engineering pilot, remaining 112 development, not a lockbox. '
 'Before main require unique full-vocabulary first colour token in >=.55 per frame and >=.65 overall. '
 'Same gate for interpreting main. Greedy continuation to quote, newline or EOS up to 5 tokens, no '
 'forced colours; unclosed not strict. Save full first logits, exact input embeddings and 4 original '
 'positions all 41 states and B34 final post, products and selected gates. Compare full word reference, '
 'top1, within-label agreement between names, and joint stable answers on every phrasing. '
 'Primary: on remaining development species require >=20 species correct on all 16 prompts to support '
 'dual-name two-part follow-through. Report single-part availability separately. No family confirmation, '
 'source labels imperfect and combined fruit/seed. Examine prior-genus-free and secondary hint sensitivity. '
 'CUDA Qwen3 BF16 SDPA batch 8 left pad 64, head full batches 64. Verify repeat first batch, '
 'first-layer static equality at common endpoint with same visible prefix; no claim identity from this. '
 'No model edit. 2700s, GPU>=12 GiB, RAM>=9 GiB, disk 9GiB. No registration or upload.')
def questions():
    need(file_sha(m.D/'index.json')==REF and src.inventory(m.D)==read(m.D/'index.json')['files'] and
         read(m.D/'conclusion.json')['gate'],'materials')
    q=m.ident()
    plants=read(m.D/'panel.json')
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    ids=sorted(range(len(plants)),key=lambda i:digest([4464,'pilot',plants[i]['case_id']]))
    rows=[]
    for ctr,i in enumerate(ids):
        p=plants[i]
        for name in ('common','scientific'):
            for form,(intro,nlabel,plabel) in enumerate(TASKS):
                for order in ('NP','PN'):
                    for field,part in [('flower','flower'),('fruitseed','fruit or seed')]:
                        text=intro+'\n'
                        where={}
                        for k in order:
                            label,value=(nlabel,p[name]) if k=='N' else (plabel,part)
                            text+=label+':\n'
                            where[k]=(len(text),len(text)+len(value))
                            text+=value+'\n'
                        text+='The answer is "'
                        t=tok.encode(text,add_special_tokens=False)
                        spans={k:[j for j,(u,v) in enumerate(t.offsets) if u<end and v>start] for k,(start,end) in where.items()}
                        need(tok.decode(t.ids)==text and len(t.ids)<=59 and
                             set(re.findall('[a-z]+',text.lower())).isdisjoint(HUES),'prompt')
                        for k,(l,r) in where.items():
                            need(tok.decode([t.ids[j] for j in spans[k]])==text[l:r],'endpoint')
                        pos=[spans['N'][-1],spans['P'][-1],max(spans['N']+spans['P'])+1,len(t.ids)-1]
                        need(len(set(pos))==4 and pos[-1]>pos[2]>max(pos[:2]),'visible')
                        rows.append(dict(case_id=f"{p['case_id']}:{name}:{form}:{order}:{field}",symbol=p['case_id'],
                            item=i,family=p['family'],genus=p['genus'],noun=p[name],name=name,form=form,order=order,field=field,
                            text=text,spans=spans,ids=t.ids,pos=pos,stage='pilot' if ctr<16 else 'main',
                            hint=bool(re.search('russet|mahogany|cherry|chestnut|olive|buttercup|milkweed|strawberry|sunflower|ash|rose|cotton|incarnata|canescens|buffalo|iris|plum|canescens',
                                (p['common']+' '+p['scientific']).lower())),newgenus=not p['old_genus'],
                            gold=HUES.index(p[field]),source=p['url']))
    need(len(rows)==len(set(x['text'] for x in rows))==2048,'complete grid')
    return dict(**q,cases=rows)
def design():
    q=questions()
    p=m.base_plan(__file__,[HERE/'p4464_cuda.py',HERE/'p4464_score.py'],'P4464 双名称两部位植物颜色的完整基线及输入到 B34 原场',
        '先检验跨名称部位颜色可靠性，再进行参数位置假说比较。','同一植物两名称两部位在所有问法都答对至少 20 种。',
        '128 物义、两语序两句式，答案未给出，开放式生成与词表胜者分离。',
        '植物类别和词形、部位先验、合并字段含混、常见性或罕见名称。',RULE,'p4464-natural',2048,q,
        [(x['symbol'],x['stage']) for x in q['cases']],dict(layers=list(range(41)),readouts=['noun','part','newline','answer'],
            batch=8,pad=64,arms=['base'],targets=['B34/U9998','B34/U15391'],
            boundary='hs0..40 endpoints; B34 natural final pre-down and post-attention; all logits step 1.'),
        dict(source=REF))
    p['acquisition'].update(inputs_sha256=digest([r['ids'] for r in q['cases']]),generation=dict(new_tokens=5,sampling=False,
        script_args=['--stop=quote,eos,newline']))
    p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q
def ok(x,q):
    label=color(x,q)
    rates= (label>=0).reshape(-1,2,2,2,2).mean((0,1,3,4))
    return dict(rate=float((label>=0).mean()),per_form=rates.tolist(),passed=bool(min(rates)>=.55 and (label>=0).mean()>=.65))
def verify_inputs():
    host.reviewed(read(m.PLAN),m.ROOT,read(m.PF)['preflight_id'])
    need(m.ident()=={k:questions()[k] for k in ('snapshot','design')} and
         src.inventory(m.SOURCE)==read(m.D/'sources.json')['files'],'source')
def main(args):
    import p4464_cuda as gpu
    import p4464_score as score
    check_write(ROOT,9*2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_inputs()
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'questions.json',q)
                gpu.run(q)
                host.write(D,*score.score(q),first=True)
                need(design()[0]==p,'drift')
                idx['state']='completed'
            except BaseException:
                idx.update(error=traceback.format_exc())
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'run')
    if args.action=='verify':host.write(D,*score.score(q),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
