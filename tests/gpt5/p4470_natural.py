"""Freeze and measure only the new P4470 prompts. No forced answer and no inference-time labels."""
import re
from contextlib import contextmanager
from tokenizers import Tokenizer
import p4470_material2 as panel
import p4470_heads as h
from p4470_heads import (np,m,BASE,g,need,parent,read,save,src,execute,HERE,file_sha,b,HUES,digest,validate_plan)
from p4464_score import word
ROOT=BASE/'natural';PF=ROOT/'preflight.json';D=ROOT/'local'
REF='55d59b23212da73757b093affb7328f68f5724727fe840ac359a241cd2ccfdb4'
RANK='665fea49cbdbf1702c8cb258c48530b8ee7236934f1e731b9254236f096663d7'
RULE=('Before new answers. All P4470 aligned species pairs with modal flower consensus from >=2 named '
 'databases, split by P4464/4467 family absence. Use every length-matched name type, both NP/PN, '
 'same P4469 frame0. Separate NCSU previously studied flower vs fruit not assumed ripe, no fixed singleton '
 'claim. Exclude prompt explicit color or token misalignment. Pilot only old-family first 8 pairs. '
 'Format gate >=65% unique first color and >=55% by order. Save all states and prefix25 for reuse. '
 'Strict natural success = unique correct first + closed exact same accepted word. No changes after scoring. '
 'Downstream reserve all strict paired directions, main absent-family flower. Mark >=20 independent '
 'species pairs required to grade mechanism; if fewer exploratory only. Frozen transfer predictions: '
 'early and mid G1 single plus omission superior to mean of alternatives, B28 H6 priority, test these '
 'against other B28 G1 heads, B30 and scope not tuned. Require positive signed donor margin projection '
 'for B28/H6 >=.05 and lower paired gap vs average four peers >0 in each order; drop claims if fail. '
 'Do not pool aliases as species. All signals diagnostic, first-step path only. 3000s GPU>=12GiB '
 'host>=9GiB disk 10GiB.')
def questions():
    q=m.ident()
    pairs=read(panel.D/'pairs.json');organ=read(panel.D/'organ.json')
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    intro,nlabel,plabel=g.r.TASKS[0]
    pilot={i for i,z in enumerate(pairs) if not z['novel']}
    pilot=set(sorted(pilot)[:8])
    rows=[];skips=[]
    def build(i,family,genus,symbol,name,noun,part,order,labels,group):
        text=intro+'\n';sp={}
        for k in order:
            label,value=(nlabel,noun) if k=='N' else (plabel,part)
            text+=label+':\n'
            sp[k]=(len(text),len(text)+len(value));text+=value+'\n'
        text+='The answer is "'
        e=tok.encode(text,add_special_tokens=False)
        spans={k:[j for j,(u,v) in enumerate(e.offsets) if u<end and v>start] for k,(start,end) in sp.items()}
        if tok.decode(e.ids)!=text or len(e.ids)>59 or not set(re.findall('[a-z]+',text.lower())).isdisjoint(HUES):return None
        if not all(tok.decode([e.ids[j] for j in spans[k]])==text[u:v] for k,(u,v) in sp.items()):return None
        pos=[spans['N'][-1],spans['P'][-1],max(spans['N']+spans['P'])+1,len(e.ids)-1]
        return dict(case_id=f'{i}:{symbol}:{name}:{order}:{part}',pair=i,symbol=symbol,genus=genus,family=family,
            name=name,noun=noun,order=order,form=0,field=part,labels=[HUES.index(k) for k in labels],panel=group,
            text=text,spans=spans,ids=e.ids,pos=pos,stage='pilot' if i in pilot else 'main')
    def add(i,name,order,v,w,key):
        if v and w and v['spans']==w['spans'] and v['pos']==w['pos'] and len(v['ids'])==len(w['ids']):
            delta={j for j,(x,y) in enumerate(zip(v['ids'],w['ids'])) if x!=y}
            if delta and delta.issubset(v['spans'][key]):
                rows.extend([v,w]);return
        skips.append([i,name,order])
    for i,z in enumerate(pairs):
        for name in z['names']:
            for order in ['NP','PN']:
                def flower(x):
                    return build(i,x['family'],x['genus'],x['symbol'],name,x[name],'flower',order,[x['flower']],'new' if z['novel'] else 'known')
                add(i,name,order,flower(z['one']),flower(z['two']),'N')
    for i,z in enumerate(organ,len(pairs)):
        for name,noun in [('common',z['alias']),('scientific',z['taxon'])]:
            for order in ['NP','PN']:
                def part(k):
                    return build(i,z['family'],z['genus'],str(z['gbif']),name,noun,k,order,z['colors'][k],'organ')
                add(i,name,order,part('flower'),part('fruit'),'P')
    need(len(set(x['text'] for x in rows))==len(rows),'duplicate text')
    rows.sort(key=lambda x:x['stage']!='pilot')
    return dict(**q,cases=rows,skips=skips)
def design():
    q=questions()
    s=dict(sources=REF,ranks=RANK,pilot=[v['case_id'] for v in q['cases'] if v['stage']=='pilot'],skips=q['skips'])
    p,_,_=h.make(__file__,['p4470_material2.py','p4464_cuda.py','p4464_score.py'],'P4470 新科同属对与未给色真花、果实双部位基线',
        '两套来源花色一致的物种对中能得到至少20对模型两侧均可正确闭合的样本。',RULE,'natural',q,s)
    p['dataset']['exposure']='Fresh paired prompts with exact local prior-name audit. Separate old NCSU material. Not independent of material selection.'
    p['family_ids']=['plant-4470-modal-flower','plant-alias-organ']
    p['acquisition']['capture'].update(layers=list(range(41)),readouts=['noun','part','newline','answer'],targets=['B34/U9998'],boundary='Natural endpoints, B25 prefix, five-token maximum natural generation')
    p['acquisition']['generation']=dict(new_tokens=5,sampling=False,script_args=['--stop=quote,eos,newline'])
    validate_plan(p)
    return p,q,s
def prior():
    need(file_sha(panel.D/'index.json')==REF and read(panel.D/'conclusion.json')['pass_new'],'panel')
    b.prior(panel)
    need(file_sha(BASE/'rank/local/index.json')==RANK,'training')
def gate(x,q):
    y=b.color(x,q)
    valid=(y>=0).reshape(-1,2,2)
    rates=valid.mean((0,2))
    return dict(rate=float(valid.mean()),by_order=rates.tolist(),passed=bool(min(rates)>=.55 and valid.mean()>=.65))
def run(q,s):
    import p4464_cuda as gpu,p4440_order as old
    from p4469_cuda import memory
    save(D/'questions.json',q)
    orig=old.Stream;old.shared=memory
    class Stream(orig):
        @contextmanager
        def block(self,l):
            with super().block(l) as layer:
                tag='main' if (D/'main_hs00.npy').exists() else 'pilot'
                if l!=25 or (D/(tag+'_prefix.npy')).exists():
                    yield layer
                    return
                vs=[]
                def cap(_,args):vs.append(old.bits(args[0]))
                with layer.register_forward_pre_hook(cap):yield layer
                n=sum(x['stage']==tag for x in q['cases'])
                np.save(D/(tag+'_prefix.npy'),np.concatenate(vs)[:n])
    old.Stream=Stream;gpu.ok=gate;gpu.D=D;gpu.PLAN=ROOT/'plan.json';gpu.PF=PF
    try:gpu.run(q)
    finally:old.Stream=orig
def score(q,s,first):
    rows=q['cases'];tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'));tab=[]
    need(read(D/'questions.json')==q,'question')
    for stage in ['pilot','main']:
        sel=[x for x in rows if x['stage']==stage]
        data=np.load(D/(stage+'_base.npz'))['scores']
        seq=read(D/(stage+'_words.json'))['tokens'];f=b.color(data,q)
        need(gate(data,q)['passed'] and gate(data,q)==read(D/(stage+'_gate.json')),'gate')
        prefix=np.load(D/(stage+'_prefix.npy'),mmap_mode='r')
        need(np.array_equal(prefix[:,-1],np.load(D/(stage+'_hs25.npy'),mmap_mode='r')[:,3]),'prefix hs25')
        for j,(v,w,one) in enumerate(zip(sel,seq,f,strict=True)):
            text,closed,k=word(w,tok)
            need(w[0]==int(data[j,11]),'first')
            tab.append(dict(case_id=v['case_id'],pair=v['pair'],name=v['name'],order=v['order'],panel=v['panel'],
                stage=stage,source=j,actual=text,first=int(one),word=k,strict=bool(k==one and k in v['labels'] and closed)))
    rep={};counts=[]
    for tag in ['new','known','organ','pilot']:
        z=[x for x in tab if (x['stage']=='pilot' if tag=='pilot' else x['stage']=='main' and x['panel']==tag)]
        ok=[x for x,y in zip(z[::2],z[1::2]) if x['strict'] and y['strict'] and x['word']!=y['word']]
        ids=sorted(set(x['pair'] for x in z))
        per={p:[x for x in ok if x['pair']==p] for p in ids}
        rep[tag]=dict(n=len(z),correct=sum(x['strict'] for x in z),pairs=len(ids),eligible=len(ok)*2,
            subjects=sum(bool(y) for y in per.values()),both_names=sum(len(set(x['name'] for x in v))==2 for v in per.values()),
            both_orders=sum(len(set(x['order'] for x in v))==2 for v in per.values()))
        counts.extend(dict(panel=tag,pair=p,strict_cells=len(per[p])) for p in ids)
    return dict(results=rep,pass_new=rep['new']['subjects']>=20),tab,counts
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,True,10)
