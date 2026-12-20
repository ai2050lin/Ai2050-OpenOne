"""P4475. Reserve same-genus scientific-name minimal pairs not used for choosing the four components."""
import csv,re,itertools
from collections import defaultdict,Counter
from tokenizers import Tokenizer
import p4474_native as h, p4470_natural as oldn, p4464_material as mat
from p4474_native import (k,late,n,need,read,save,src,execute,file_sha,digest,validate_plan,lines,np,floats,
        natural,check_write,HERE,HUES,b,parent,logger,threadpool_limits)
BASE=h.BASE.parent/'p4475';ROOT=BASE/'panel';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='765cc79f360020c1c3fb2b2d012ed8abc8505b4990204e74fc09b598e9ef4d0a'
F=oldn.panel.F
RULE=('No model answers for selection. Source Katori & Oguro Zenodo 19130722 CC-BY-4.0. At least two of GBIF, '
 'TRY, BIEN, eFloras modal flower colours present and all identical basic colours. Independence not assumed. '
 'ASCII binomial, genus with one family in local USDA accepted list, exclude explicit color stems and '
 'observed scientific name in P4464 question-file scope plus through P4474. Label exact USDA known name '
 'separately. Untested synonyms and training exposures possible. Within genus pair equal token count '
 'Latin names, exact non-name token and genus match, 2 swapped orders. Greedy disjoint up to 416 different '
 'and 112 same color pairs. Distinct genera first, prefer separate families relative P4474 nominations, '
 'then USDA accepted names, more sources, deterministic hash. 8 pilot pairs from used families or reserve '
 'other genera if unavailable. Require main >=64 different and >=16 same. Fixed 4 candidates B28H6 B30H5 '
 'B30U5711 B31U2063. P4473 fruit and fruitseed separate as exposed historical controls. CPU 900s, disk1GiB.')
def make(entry,tag,title,hyp,method,rule,q,s,extra=(),gpu=False,layers=(0,),boundary='Materials only',generation=0):
    files=['p4474_native.py','p4474_rescue.py','p4474_forecast.py','p4470_material2.py','p4464_score.py',
           'p4464_cuda.py','p4473_panel.py','p4473_material.py','p4473_keys.py','p4469_pairs.py']
    if tag!='panel':files.append('p4475_panel.py')
    plan,_,_=h.make(entry,tag,title,hyp,method,rule,q,s,files+list(extra),gpu,layers,boundary)
    plan.update(objective='在同属同色、同属异色和同物异部位上区分物名与颜色信号。',
        principle=method,alternatives='词形、属内颜色倾向、颜色分数基线、白色通道与旧样本选择。')
    plan['dataset'].update(id='p4475-'+tag,exposure='Latin name audit in local question scope. Prior labels exposed. Old part controls separated. No blind truth claim.')
    plan['analysis']['method_version']='p4475-'+tag+'-v1'
    if gpu:
        plan['acquisition']['capture'].update(targets=['B28/H6','B30/H5','B30/U5711','B31/U2063','B34/U9998'])
    if generation:plan['acquisition']['generation']=dict(new_tokens=generation,sampling=False,script_args=['--stop=quote,eos,newline'])
    validate_plan(plan)
    return plan,q,s
def design():
    hist={u:v for u,v in mat.inputs().items() if not u.startswith('p4475/')}
    for fn in (oldn.g.r.D/'questions.json',F.parent/'congeneric-alias-card/panel.json',*(d/'questions.json' for d in k.p.PARENTS)):
        hist[fn.relative_to(BASE.parent).as_posix()]=file_sha(fn)
    q=dict(**mat.ident(),cases=[dict(ids=[],species=file_sha(F),usda=file_sha(mat.USDA),history=digest(hist))])
    return make(__file__,'panel','P4475 未参与选头的同属同色、异色拉丁双名材料',
      '既有跨库一致花色中还存在足够多未问过的同属对。','固定属名、句式及词元长度，只变种加词，按科和属去重。',RULE,q,
      dict(history=hist,previous=REF,seed=4475))
def prior():
    dest=h.BASE/'completion.json'
    need(file_sha(dest)==REF and read(dest)['parent']==file_sha(h.BASE/'verification.json'),'parent')
    for mod in [h,k.m]:
        idx=read(mod.D/'index.json')
        need(src.inventory(mod.D)==idx['files'] and idx['state']=='completed','old')
    need(file_sha(h.D/'index.json')==read(h.BASE/'verification.json')['stages']['native']['index'],'inventory')
    need(file_sha(F)=='c160efd080ac560fc933f3b372e90584731be42b3b6d0c975ce9857615f6ebf2','flower')
    mat.ident()
def prompt(tok,x,order):
    intro,nlab,plab=oldn.g.r.TASKS[0]
    text=intro+'\n';sp={}
    for key in order:
        label,value=(nlab,x['noun']) if key=='N' else (plab,'flower')
        text+=label+':\n';sp[key]=(len(text),len(text)+len(value));text+=value+'\n'
    text+='The answer is "'
    enc=tok.encode(text,add_special_tokens=False)
    spans={key:[i for i,(l,r) in enumerate(enc.offsets) if l<end and r>start] for key,(start,end) in sp.items()}
    need(all(tok.decode([enc.ids[i] for i in spans[key]])==text[a:z] for key,(a,z) in sp.items()),'span')
    pos=[spans['N'][-1],spans['P'][-1],max(spans['N']+spans['P'])+1,len(enc.ids)-1]
    need(len(enc.ids)<=59 and tok.decode(enc.ids)==text and set(re.findall('[a-z]+',text.lower())).isdisjoint(HUES),'explicit')
    return dict(x,order=order,ids=enc.ids,text=text,spans=spans,pos=pos,form=0,name='scientific',field='flower')
def rank(x):
    return (not x['unseen'],not x['accepted'],-x['nsource'],digest([4475,x['noun']]))
def build(s,log):
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    _,cat,syn=mat.catalogue();family=defaultdict(set)
    accepted={v[0]:code for code,v in cat.items()}
    for x in cat.values():
        if x[2]:family[x[0].split()[0]].add(x[2])
    old=late.design()[1]['cases'];oldfam={x['family'] for x in old}
    prev={x['family'] for x in k.data()['cases']}
    cols=['GBIF_FC_frequent','TRY_FC_frequent','BIEN_FC_frequent','eFloras_FC']
    candidates=[];duplicates=Counter();count=Counter()
    with F.open(encoding='utf-8-sig',newline='') as inp:
        for line,x in enumerate(csv.DictReader(inp),2):
            name=x['standard_taxon_name_binominal'].strip();duplicates[name]+=1
            if not re.fullmatch('[A-Z][a-z]+ [a-z][a-z-]+',name):continue
            genus=name.split()[0]
            if len(family[genus])!=1:continue
            values=[x[c].lower().strip().replace('grey','gray') for c in cols]
            actual=[a for a in values if a not in ('na','nan','','null')]
            if len(actual)<2 or len(set(actual))!=1 or actual[0] not in HUES:continue
            count['agree']+=1
            if mat.cue('',name) or not set(name.lower().split()).isdisjoint(HUES):continue
            fam=next(iter(family[genus]));lens=tok.encode(name,add_special_tokens=False).ids
            if len(lens)>15:continue
            candidates.append(dict(noun=name,genus=genus,family=fam,accepted=name in accepted,
                unseen=fam not in oldfam,unseen876=fam not in prev,line=line,source=values,nsource=len(actual),
                gold=HUES.index(actual[0]),length=len(lens),taxon=name.lower()))
    log('source',1,4)
    terms={mat.canon(x['noun']) for x in candidates}
    found,nfiles=mat.history(dict(prior=s['history']),terms,lambda i,n:log('history',i,n))
    groups=defaultdict(list)
    for x in candidates:
        if duplicates[x['noun']]!=1 or mat.canon(x['noun']) in found:continue
        groups[x['genus'],x['length']].append(x)
    count.update(candidates=len(candidates),found=len(found),remaining=sum(map(len,groups.values())),files=nfiles)
    log('available',2,4)
    used=set();pairs=[]
    for diff,cap in [(True,416),(False,112)]:
        local=defaultdict(list)
        for (genus,sz),objects in groups.items():
            values=sorted([v for v in objects if v['noun'] not in used],key=rank)
            for i,x in enumerate(values):
                if x['noun'] in used:continue
                y=next((a for a in values[i+1:] if a['noun'] not in used and (x['gold']!=a['gold'])==diff),None)
                if y is None:continue
                local[genus].append((x,y))
                used.update([x['noun'],y['noun']])
        edges=[]
        for g,pool in local.items():
            def cost(v):
                x,y=v
                return (not x['unseen'],2-int(x['accepted'])-int(y['accepted']),-x['nsource']-y['nsource'],digest([4475,x['line'],y['line']]))
            for j,pair in enumerate(sorted(pool,key=cost)):edges.append((j,cost(pair),pair))
        count['available_diff' if diff else 'available_same']=len(edges)
        pairs.extend([pair for i,c,pair in sorted(edges,key=lambda z:z[:2])[:cap]])
        used={x['noun'] for pair in pairs for x in pair}
    log('pairs',3,4)
    pilot=set(sorted({a['genus'] for a,z in pairs},key=lambda g:(next(a['unseen'] for a,z in pairs if a['genus']==g),digest([4475,g])))[:8])
    rows=[]
    for i,(a,z) in enumerate(pairs):
        for order in ['NP','PN']:
            u,v=[prompt(tok,x,order) for x in (a,z)]
            need(u['spans']==v['spans'] and u['pos']==v['pos'] and len(u['ids'])==len(v['ids']),'align')
            changes=[j for j,(x,y) in enumerate(zip(u['ids'],v['ids'])) if x!=y]
            need(changes and set(changes)<=set(u['spans']['N']),'only name')
            for j,x in enumerate([u,v]):
                rows.append(dict(x,case_id=f'L{i}:{j}:{order}',pair=i,stage='pilot' if a['genus'] in pilot else 'main',
                    panel='diff' if a['gold']!=z['gold'] else 'same',changed=changes))
    rows.sort(key=lambda v:v['stage']!='pilot')
    return dict(**mat.ident(),cases=rows,counts=dict(count),sources=cols)
def run(q,s):
    log=logger(D,900);log('start',0,4)
    save(D/'pool.json',build(s,log));log('done',4,4)
def score(q,s,first):
    v=read(D/'pool.json');rows=v['cases']
    need(len(set(x['text'] for x in rows))==len(rows) and len(set(x['noun'] for x in rows))*2==len(rows),'unique')
    need(not {x['genus'] for x in rows if x['stage']=='pilot'}&{x['genus'] for x in rows if x['stage']=='main'},'split')
    stats=[];res={'counts':v['counts']}
    for stage in ['pilot','main']:
        for panel in ['diff','same']:
            rr=[x for x in rows if x['stage']==stage and x['panel']==panel][::4]
            z=dict(stage=stage,panel=panel,pairs=len(rr),genera=len(set(x['genus'] for x in rr)),
                families=len(set(x['family'] for x in rr)),outside74=sum(x['unseen'] for x in rr),
                outside876=sum(x['unseen876'] for x in rr))
            stats.append(z);res[stage+panel]=z
    res['ok']=res['maindiff']['pairs']>=64 and res['mainsame']['pairs']>=16
    return res,[{k:v[k] for k in ['case_id','pair','stage','panel','genus','family','noun','line','gold','source']} for v in rows],stats
if __name__=='__main__':
    check_write(BASE,2**30);BASE.mkdir(exist_ok=True)
    execute(src.arguments(),ROOT,design,run,score,prior,False,1)
