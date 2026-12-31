"""Natural English next-token prefixes and two fixed transfer panels. No task answers are used."""
from p4762_sources import *
import random,re,collections
T=1024
M=1536
N=M+512+96
tasks=['color','shape','texture','category']
A='clean replay trioOff trioCtrl soloOff routeOff routeCtrl routeTrio routeAlt groupOff groupCtrl layerOff groupOnly ctrlOnly routeGroup routeOther attrOff polyOff'.split()
def anchors(k):
    D=describe(k)['blocks']
    units=[int(r['unit'])for r in table(4732,k,'units')];assert len(units)==128
    attrs={a:[int(r['index'])for r in table(4752,k,'edges')if r['kind']=='MLP product' and r['task']==a]for a in tasks}
    shared=sorted(set.intersection(*map(set,attrs.values())))
    assert len(shared) and (k!='qwen'or 13627 in shared)
    route={r['role']:int(r['head'])for r in table(4733,k,'heads')if int(r['block'])==D-12 and r['role']in ['selected','control']}
    poly={}
    for j in [D-7,D-3]:
        blocks=[np.load(P/f'p{n}'/k/f'{"pred"if n<4758 else "forecast"}{j}.npz')['chosen'].tolist()for n in (4756,4757,4758)]
        assert blocks[0]==blocks[1]==blocks[2] and len(blocks[0])==128
        poly[str(j)]=blocks[0]
    return dict(trio=units[:3],rank128=units,attr=attrs,shared=shared,poly=poly,route=route)
def data():
    import pyarrow.parquet as pq
    raw=pq.read_table(mmlu,columns=['question','subject']).to_pylist()
    rng=random.Random(4762);idx=list(range(len(raw)));rng.shuffle(idx)
    tok={k:Tokenizer.from_file(str(f/'tokenizer.json'))for k,f in MODELS.items()}
    pool=[];seen=set()
    for i in idx:
        r=raw[i];sub=r['subject']
        if sub not in 'astronomy global_facts high_school_european_history high_school_geography high_school_us_history high_school_world_history marketing management prehistory sociology world_religions miscellaneous high_school_psychology philosophy high_school_government_and_politics high_school_macroeconomics high_school_microeconomics'.split():continue
        w=r['question'].strip().split()
        if len(w)<10:continue
        m=rng.randint(6,min(12,len(w)-2));p=' '.join(w[:m]);key=' '.join(w[:5]).casefold()
        if key in seen or re.search(r'[_<>{}=\[\]\\]|\?$|https?://',p):continue
        enc={}
        for k,tok0 in tok.items():
            z=tok0.encode(p).ids;u=tok0.encode(p+' '+w[m]).ids
            if len(z)>19 or u[:len(z)]!=z or len(u)<=len(z):break
            enc[k]=u[len(z)]
        if len(enc)<3:continue
        seen.add(key)
        pool.append(dict(text=p,task='natural',family='mmlu/'+str(i),source=i,subject=sub,nextToken=enc))
        if len(pool)==M:break
    assert len(pool)==M,len(pool)
    for i,r in enumerate(pool):r['split']='discover'if i<T else'hold'
    buckets=collections.defaultdict(set)
    for r in read(P/'p4752'/'rows.json'):
        if r['split']!='hold' or r['f']!=0 or not r['sid'].startswith('core/'):continue
        b=buckets[r['cl']]
        if len(b)>=4 and r['name']not in b:continue
        b.add(r['name']);a=tasks[r['task']]
        p=f'The usual {a} of the {r["name"]} is'
        pool.append(dict(text=p,task=a,split='transfer',family=r['cl'],name=r['name'],source=r['id']))
    assert len(pool)==M+512 and len(buckets)==32,(len(pool),len(buckets))
    for r in read(prev/'rows.json'):
        pool.append(dict(text=r['text'],task='poly',split='retest',family=r['word'],source=r['i']))
    assert len(pool)==N and len({r['text']for r in pool})==N
    write(R/'rows.json',pool)
    for k,tk in tok.items():
        a=anchors(k);seq=[tk.encode(r['text']).ids for r in pool]
        print(k,len(seq),max(map(len,seq)),a['route'],a['trio'],a['shared'])
        write(R/f'{k}.json',dict(model=describe(k),anchor=a,seq=seq,arms=A,cols=[[seq[0][-1]]]))
if __name__=='__main__':
    if 'seal'in sys.argv:
        fs=[*src.glob('p4762*.py'),*R.glob('*.json'),R/'protocol.md',*[src/f for f in ['p4761_panel.py','p4761_sources.py','p4759_run.py','p4755_retry.py','p4747_run.py','p4732_run.py','p4667_run.py','p4612_base.py','p4609_stream.py','research_models.py']]]
        assert not(R/'seal.json').exists() and (R/'verified.json').exists()
        write(R/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in fs})
    else:data()
