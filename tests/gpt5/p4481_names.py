"""Freeze unasked listed synonyms and vernacular queries, no model or answer-based selection."""
import csv,re
import p4481_source as src0
from p4481_source import (tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,LAST,BASE,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
ROOT=BASE/'names';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='5d256e52706ef68e0ebf24a594d3b35bc74f65575c31f7423f59a9cb1c99ea43'
RULE=('Remaining P4481 roster only. Accepted binomial and common plus listed USDA synonym binomial, one accepted '
 'genus each. Exclude shared known alias identities, cue forms and already-used primary names. Record overlap. '
 'Pilot 8 triads, main 64, plus 16 missing from gallery common questions. Deterministic seed priority 4481. '
 'Enrich absent families and alternate binomials with different last words. Frozen before new answers. '
 'Old sentence frame. Synonym code links are not claims of botanical validity. Report feasibility only. CPU 900s 1GiB.')
def design():
    return plan_for(__file__,'names','P4481 余库未问三名称及缺候选物种冻结',
        '旧资料中仍有足够的俗名、异名与接受名，可用于未问属的检验。','核对 USDA 代码、名称记录、冲突、分词、历史暴露和显色词。',RULE,dataset(sent),
        dict(seed=4481,source=REF,db=file_sha(mat.USDA)),['p4481_source.py'])
def prior():
    need(file_sha(src0.D/'index.json')==REF,'prior');b.prior(src0)
    key=mat.USDA.relative_to(BASE.parent).as_posix()
    need(file_sha(mat.USDA)==read(nat.m.D/'selection.json')['assets'][key],'catalogue')
    need(file_sha(parent.MDL/'tokenizer.json')==dataset(sent)['snapshot']['hashes']['tokenizer.json'],'tokenizer')
def records():
    pool=read(src0.D/'remaining.json')
    by={x['code']:x for x in pool};seen={};options={}
    for m in [nat,n,fresh,sent]:
        for v in read(m.D/'questions.json')['cases']:seen[mat.canon(v['noun'])]=True
    holders={}
    with mat.USDA.open(encoding='cp1252',errors='replace',newline='') as f:
        for line,u in enumerate(csv.DictReader(f),2):
            c=u['Symbol'];label=mat.binomial(u['Scientific Name with Author'])
            if label:holders.setdefault(mat.canon(label),set()).add(c)
            if not label or c not in by or not u['Synonym Symbol']:continue
            row=by[c];name=mat.canon(label)
            if name not in row['syn'] or name in seen or name in {mat.canon(row['taxon']),mat.canon(row['common'])}:continue
            if mat.cue(row['common'],label) or re.search('candida|cardinalis|indigo|a[u]?rantia|punice|sanguine|caesi|citrin|croce|carmine|ochroleuc|cerule|azure|maculat',name):continue
            if set(name.split())&(set(HUES)|set(mat.canon(row['common']).split())):continue
            options.setdefault(c,[]).append((label,line))
    listed=[]
    for k,x in by.items():
        if any(mat.canon(x[t]) in seen for t in ['taxon','common']):continue
        keep=[(s,line) for s,line in options.get(k,[]) if holders[mat.canon(s)]=={k}]
        if not keep:continue
        s,line=min(keep,key=lambda v:(v[0].split()[1]==x['taxon'].split()[1],v[0].split()[0]==x['genus'],digest([4481,v[0]]),v[1]))
        listed.append(dict(x,listed=s,catalog_line=line))
    shuffled=lambda v:digest([4481,v['taxon']])
    listed.sort(key=lambda v:(not v['other_family'],v['taxon'].split()[1]==v['listed'].split()[1],-v['support'],shuffled(v)))
    gen=set();tri=[];missing=[]
    for v in listed:
        if v['genus'] in gen:continue
        tri.append(v);gen.add(v['genus'])
        if len(tri)==72:break
    for v in sorted(pool,key=lambda x:(not x['other_family'],shuffled(x))):
        if v['genus'] in gen or any(mat.canon(v[t]) in seen for t in ['taxon','common']):continue
        missing.append(v);gen.add(v['genus'])
        if len(missing)==16:break
    need(len(tri)==72 and len(missing)==16,'capacity')
    tri.sort(key=shuffled)
    return tri[:8],tri[8:],missing,len(listed)
def build():
    pilot,main,extra,names=records();tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'));rows=[]
    for stage,items in [('pilot',pilot),('main',main),('absent',extra)]:
        for i,v in enumerate(items):
            for kind in (['common'] if stage=='absent' else ['taxon','listed','common']):
                noun=v[kind];start='What is the usual color of the flower of '
                text=start+noun+'? Give one English color word.\nThe answer is "'
                enc=tok.encode(text,add_special_tokens=False)
                need(tok.decode(enc.ids)==text and len(enc.ids)<60 and not set(re.findall('[a-z]+',text.lower()))&set(HUES),'tokens')
                at=start.index('flower');ss={'P':(at,at+6),'N':(len(start),len(start)+len(noun))}
                spans={k:[z for z,(a,h) in enumerate(enc.offsets) if a<y and h>x] for k,(x,y) in ss.items()}
                need(all(tok.decode([enc.ids[z] for z in spans[k]]).strip()==text[a:h] for k,(a,h) in ss.items()),'span')
                rows.append(dict(case_id=f'4481.{stage}.{i}.{kind}',family=v['family'],genus=v['genus'],taxon=v['taxon'],
                    name=kind,noun=noun,field='flower',gold=HUES.index(v['flower']),stage=stage,ids=enc.ids,text=text,spans=spans,
                    pos=[spans['N'][-1],len(enc.ids)-1],code=v['code'],family_new=v['other_family'],sources=v['flower_sources'],
                    line=v.get('catalog_line') if kind=='listed' else v['usda']))
    need(len(rows)==len({v['text'] for v in rows})==232,'unique')
    return dict(dataset(sent),cases=rows),names
def run(q,s):
    log=logger(D,900);log('catalogue',0,1)
    nq,count=build();save(D/'roster.json',nq);save(D/'catalogue.json',dict(count=count));log('done',1,1)
def score(q,s,first):
    nq,count=build();need(read(D/'roster.json')==nq,'roster')
    rows=nq['cases'];tab=[dict(id=v['case_id'],name=v['noun'],taxon=v['taxon'],stage=v['stage'],code=v['code']) for v in rows]
    stats=[]
    for k in ['pilot','main','absent']:
        subset=[v for v in rows if v['stage']==k]
        stats.append(dict(stage=k,questions=len(subset),genera=len({v['genus'] for v in subset}),
              families=len({v['family'] for v in subset}),other_family=len({v['taxon'] for v in subset if v['family_new']}),
              corroborated=len({v['taxon'] for v in subset if len(v['sources'])>1})))
    return dict(available=count,roster=file_sha(D/'roster.json'),groups=stats),tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
