"""New phrasings with frozen detectors. No write or edit to any parameters."""
import re,traceback
from tokenizers import Tokenizer
import p4457_address as addr
import p4456_birds as bird
import p4456_basis as b
from p4457_run import (src,host,Path,BASE,read,save,need,prev,file_sha,np,cap,f64,margin,rms,color,check_write,
                        digest,runtime_identity,parent,validate_plan,GpuLease)
ROOT=BASE/'p4457'/'transfer2'
D=ROOT/'local'
PLAN=ROOT/'plan.json'
PF=ROOT/'preflight.json'
REF='70d59b4191272a011aaa3040fc33c59bf4da3fe87d61341c9cd3bb80439f964e'
ARMS=['base','sham','off']
RULE=('Prior detector build stopped with an indexing error before running the model. Two new English frames and two orders per food part, no colour words. Same 104 names, no new noun claim. '
      '24 names not used in detector fit for behaviour pilot (192), then 80 familiar food names (640). '
      'Require >=.55 unique colour in each frame and >=.65 overall for pilot and test, stop before test on pilot failure. '
      'Precompute two sets of 160 fixed linear detector directions, one for each previous form on OLD 80 x 4 only. '
      'No learning on any new phrasing. Primary scalar is the squared output of the fixed B33 product detector, '
      'compare linear, single coordinate, 9998, B34 product and quadratic kernel. Include each old train and old '
      'validation, all new prompts and additional out-of-fit negatives (24 food names old + new, 32 birds). '
      'For each old fit form require min response m>0 on every target query (four original, four fresh), '
      'max absolute response on every other query h<=.10*m. Report old, new, guard expansion and first failures. '
      'Require both objects pass in both fit directions in >=50% of the 57 distinct original stable-white pairs, '
      'and >=50% among at least 12 pairs also strict white on all fresh prompts. Repeats not independent. '
      'Hypothesis concerns only external scalar selection, no parameter edit. '
      'Separately forecast measured effect of turning off 9998 between paired objects on fresh frames, compare '
      'zero, P4455 frozen z formula using fresh activations, and measured OLD mean per part (response lookup for '
      'repeatability only, not a selector). On 57 pairs x 4 forms/orders require z prediction RMSE <=.75 of '
      'zero overall and each new frame. Report strict white losses per frame and colour/part inconsistencies. '
      'Single Qwen3 CUDA BF16 SDPA seed 4440 with the P4456 engine, 8x64. 8GiB disk, free GPU 12GiB, RAM '
      'and commit 9GiB. Pilot and test serial each <=1800s. No registration or upload.')

def questions():
    panel=prev.questions()
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    first={'N':'Food item','P':'Requested portion'}
    frames=[
       ('What color is this part of the food normally? Answer with one English color word.\n',
        first,('exterior','inner part'),'\nThe answer is "'),
       ('Describe the usual color in a single English word.\n',
        {'N':'Name of food','P':'Where to look'},('on the outside','on the inside'),'\nColor: "')]
    out=[]
    for r in panel['cases']:
        f=r['form']
        start,tag,parts,end=frames[f]
        part=parts[r['role']]
        text=start
        offsets={}
        for k in r['order']:
            s=r['noun'] if k=='N' else part
            text+=tag[k]+':\n'
            offsets[k]=(len(text),len(text)+len(s))
            text+=s+'\n'
        text=text[:-1]+end
        t=tok.encode(text,add_special_tokens=False)
        spans={k:[i for i,(x,y) in enumerate(t.offsets) if x<hi and y>lo] for k,(lo,hi) in offsets.items()}
        need(tok.decode(t.ids)==text and len(t.ids)<=64 and set(re.findall('[a-z]+',text.lower())).isdisjoint(panel['design']['colors']),'prompt')
        for k,(lo,hi) in offsets.items():need(tok.decode([t.ids[i] for i in spans[k]])==text[lo:hi],'span')
        pos=[spans[k][-1] for k in r['order']]+[max(spans['N']+spans['P'])+1,len(t.ids)-1]
        need(pos==sorted(set(pos)) and max(pos)<64,'visibility')
        out.append(dict(r,case_id='n'+r['case_id'],phrase=part,text=text,ids=t.ids,spans=spans,pos=pos))
    need(len({r['text'] for r in out+panel['cases']})==1664,'prompt overlap')
    return dict(panel,cases=out)

def design():
    need(file_sha(addr.D/'index.json')==REF and file_sha(bird.D/'index.json')==
         '509c9d7351594993202ad5ad6db862d9dbe08144a40e988c984ca8e929f16a0c','parent')
    q=questions()
    p=read(prev.PLAN)
    files=[Path(__file__).resolve(),Path(__file__).with_name('p4457_transfer2_score.py'),
           Path(addr.__file__),Path(__file__).with_name('p4457_run.py'),Path(bird.__file__),*b.SCRIPTS]
    scripts={x.name:file_sha(x) for x in files}
    p.update(title='P4457 新问法与额外保护对象下的同色双向选择',
       hypothesis='平方读出在新问法和拟合外保护集仍能区分同色物体，9998 的关闭差可由原公式预报。',
       objective='区分同一批物名上的线性插值与跨问法选择。',principle='冻结旧读出，两种全新句式及额外保护物名，原模型只干预 9998。',
       alternatives='同模板过拟合，白词优势相近，未见近邻泄漏。',criteria=RULE,
       dataset=dict(id='p4457-fresh-prompts',revision='v1',case_count=832,content_sha256=digest(q),
         questions_file_sha256=digest(q),exposure='New phrasings, all names already known. 24 pilot guards, 80 targets.',
         split_manifest_sha256=digest([(r['case_id'],r['stage']) for r in q['cases']])),
       analysis=dict(method_version='p4457-transfer-v2',code_sha256=digest(scripts),scoring_sha256=digest(RULE),
           selection=dict(origins=[REF,addr.PAIRS,b.PARENT,file_sha(bird.D/'index.json')],scripts=scripts,arms=ARMS),
           required_artifact_roles=['native_field','case_results']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=scripts[Path(__file__).name],
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest([r['ids'] for r in q['cases']]),
        questions_file_sha256=digest(q),capture=dict(layers=list(range(41)),targets=['B34/U9998'],
        boundary='B31..34 all MLP units at answer and all hidden states at four positions, only 9998 knockout.',
        readouts=['noun','part','newline','answer'],batch=8,pad=64,arms=ARMS))
    validate_plan(p)
    return p,q

def gate(q,base):
    hue=color(base['scores'],q)
    rates=(hue>=0).reshape(-1,2,4).mean((0,2))
    need(rates.min()>=.55 and rates.mean()>=.65,'colour gate '+str(rates))
    return rates.tolist()

def inventory():
    return {p.relative_to(D).as_posix():file_sha(p) for p in D.rglob('*') if p.is_file() and p!=D/'index.json'}

def main(args):
    check_write(ROOT,8*2**30)
    p,q=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    need(src.inventory(addr.D)==read(addr.D/'index.json')['files'] and
         src.inventory(b.D)==read(b.D/'index.json')['files'] and bird.inventory()==read(bird.D/'index.json')['files'],'prior fields')
    import p4457_transfer2_score as metrics
    if args.action=='local':
        import gc
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                metrics.freeze_detector()
                for split,rows in [('pilot',q['cases'][:192]),('test',q['cases'][192:])]:
                    folder=D/split
                    folder.mkdir()
                    batch=dict(q,cases=rows)
                    host.engine.run(batch,folder,read(b.D/'selection.json'),ARMS,folder,PLAN,PF,RULE,fresh=True,gate=gate)
                    with np.load(folder/'base.npz') as f:save(folder/'gate.json',dict(rates=gate(batch,f)))
                    import torch
                    gc.collect()
                    torch.cuda.empty_cache()
                metrics.score(q,True)
                need(p==design()[0],'drift')
                idx['state']='completed'
            except BaseException:
                idx['error']=traceback.format_exc()
                raise
            finally:
                idx.update(end=parent.now(),files=inventory())
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==inventory(),'inventory')
    metrics.score(q,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
