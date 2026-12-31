"""P4763. Freeze all three core communities, language contexts and scoped upstream interventions."""
from p4762_panel import *
import json
old=R
R=P/'p4763'
release=base/'p4763'
F=1024
train=384
N=3*F+512
tasks=['before','inside','copy','color','shape','hintColor','hintCopy']
def verify():
    check_write(R,12<<30);R.mkdir(exist_ok=True)
    fs={p:h for p,h in read(old/'verified.json').items()if p.startswith('models') or p.endswith(('mmlu_test.parquet','p4752\\rows.json'))}
    fs.update(read(old/'final.json')['sha256'])
    for n in [4734,4735]:
        path=P/f'p{n}'/'README.md';fs[str(path.relative_to(ROOT))]=read(path.parent/'final.json')['sha256'][str(path.relative_to(ROOT))]
    for i,(p,h)in enumerate(fs.items()):
        if i%8==0:print(time.strftime('%T'),i,len(fs),p,flush=True)
        assert sha(ROOT/p)==h,p
    write(R/'verified.json',fs)
def panel():
    import pyarrow.parquet as pq
    rng=random.Random(4763)
    raw=pq.read_table(mmlu,columns=['question','subject']).to_pylist()
    tk={k:Tokenizer.from_file(str(f/'tokenizer.json'))for k,f in MODELS.items()}
    previous=read(old/'rows.json')
    exclude={r['source']for r in previous[:1536]}
    seen={' '.join(r['text'].lower().split()[:5])for r in previous}
    used=set();rows=[];idx=list(range(len(raw)));rng.shuffle(idx)
    for i in idx:
        if i in exclude:continue
        r=raw[i];w=r['question'].split()
        if r['subject']not in 'astronomy global_facts high_school_european_history high_school_geography high_school_us_history high_school_world_history marketing management prehistory sociology world_religions miscellaneous high_school_psychology philosophy high_school_government_and_politics high_school_macroeconomics high_school_microeconomics professional_psychology public_relations business_ethics world_religions international_law jurisprudence moral_disputes professional_law us_foreign_policy human_aging nutrition high_school_biology high_school_statistics college_biology medical_genetics high_school_physics concept_physics high_school_computer_science computer_security college_medicine anatomy professional_medicine clinical_knowledge college_physics high_school_chemistry econometrics electrical_engineering virology conceptual_physics logical_fallacies'.split():continue
        key=' '.join(w[:5]).lower()
        if key in seen:continue
        for j in range(5,min(15,len(w)-1)):
            word=w[j].rstrip('.,?!:;');p=' '.join(w[:j])
            if not re.fullmatch('[A-Za-z]{5,18}',word)or word.lower() in used or re.search(r'[_<>{}=\[\]\\]|\?$|https?://',p):continue
            cp='Repeat this word exactly: '+word+'. The word is'
            x={}
            for k,tok in tk.items():
                v=tok.encode(p).ids;u=tok.encode(p+' '+word).ids
                c=tok.encode(cp).ids;z=tok.encode(cp+' '+word).ids
                if len(u)<len(v)+2 or len(v)>20 or u[:len(v)]!=v or z[:len(c)]!=c or z[len(c):]!=u[len(v):]:break
                x[k]=[(v,u[len(v)]),(u[:len(v)+1],u[len(v)+1]),(c,z[len(c)])]
            if len(x)<3:continue
            group=len(used)
            for a,tag in enumerate(tasks[:3]):
                rows.append(dict(family=word,source=i,task=tag,subject=r['subject'],split='fit' if group<train else 'hold',
                  text={k:tk[k].decode(v[a][0],skip_special_tokens=True)if a==1 else [p,'',cp][a]for k,v in x.items()},
                  seq={k:v[a][0] for k,v in x.items()},reference={k:v[a][1] for k,v in x.items()}))
            used.add(word.lower());seen.add(key);break
        if len(used)==F:break
    print('multi-piece words',len(used));assert len(used)==F
    avoid={r.get('name')for r in previous}|used
    buckets=collections.defaultdict(list)
    for r in read(P/'p4752'/'rows.json'):
        if r['sid'].startswith('core/')and r['name']not in avoid and r['name'] not in buckets[r['cl']]:buckets[r['cl']].append(r['name'])
    for classid,(cl,items) in enumerate(sorted(buckets.items())):
        for m,name in enumerate(rng.sample(items,4)):
            hint=['white','yellow','pink','blue'][(m+classid)%4]
            for a,p in enumerate([f'The most common color of the {name} is',f'The most common shape of the {name} is',f'The label on the {name} reads {hint}. Its typical color is',f'The label on the {name} reads {hint}. The printed word is']):
                seq={k:tok.encode(p).ids for k,tok in tk.items()}
                target={k:(tk[k].encode(p+' '+hint).ids[len(x)] if a==3 else -1)for k,x in seq.items()}
                rows.append(dict(family=name,source='P4752',subject=cl,task=tasks[a+3],split='fit' if classid<12 else 'hold',hint=hint,
                   text={k:p for k in tk},seq=seq,reference=target))
    assert len(rows)==N
    write(R/'rows.json',rows)
    for k in tk:
        seq=[r['seq'][k]for r in rows];doc=read(old/f'{k}.json')
        core=read(old/k/'communities.json');anchor=doc['anchor']
        g,ctrl=(core['group'],core['ctrl']) if k!='qwen' else ({'34':anchor['trio']},{'34':core['triCtrl']})
        print(k,len(seq),max(map(len,seq)),g)
        write(R/f'{k}.json',dict(model=doc['model'],seq=seq,cols=[[seq[0][-1]]],target=g,ctrl=ctrl,arms=arms(k),ref=[r['reference'][k] for r in rows]))
def arms(k):
    return 'clean replay off ctrl retain retainCtrl allOff mean shuffled'.split()+('u0 u1 u2 h29 h32 heads headsCtrl m31 m32 mlps mlpsCtrl both bothCtrl restore alt gate up'.split()if k=='qwen' else 'early late attn attnCtrl restore alt gate up'.split())
if __name__=='__main__':
    if sys.argv[1]=='seal':
        fs=[*src.glob('p4763*.py'),*R.glob('*.json'),R/'protocol.md',src/'p4762_run.py',*(ROOT/f for f in read(old/'seal.json')if f.endswith('.py'))]
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    elif sys.argv[1]=='verify':verify()
    else:panel()
