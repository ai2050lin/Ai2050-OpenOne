"""P4464. New natural reference fields only. Selection made before reading any new model output."""
import csv,sys,json,time,re,traceback,os
from collections import defaultdict,Counter
import p4462_follow as prev
from p4462_run import (a,src,host,cap,Path,need,np,parent,HERE,save,file_sha,read,check_write,
    validate_plan,runtime_identity,digest,GpuLease,color,f64,rms,margin)
ROOT=a.BASE/'p4464'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
SOURCE=ROOT/'source'
USDA=a.BASE/'flower_species_colour_v1'/'congeneric-alias-card'/'plantlst.txt'
REF='034d5e27d908274efc0c5ab3f874b3ef720deaf3a127bfcd412372c01d89fb07'
URL='https://huggingface.co/datasets/lakerguy16/plant-data-sheets/tree/981c9a0dca4b2deade72727ccbd0dd16d135fca3'
HUES='black blue brown gray green orange pink purple red white yellow'.split()
RULE=('Source audit only. Join CC0 plant-data-sheets 981c9a0d USDA PLANTS 534 rows to the local USDA '
 'plantlst by exact accepted symbol, first two scientific words, family and common name. One unique '
 'common name in national accepted binomials. Dicot/Monocot species only. Literal basic Flower Color '
 'and Fruit/Seed Color (combined characteristic, no assertion that fruit = seed). No foliage shortcut. '
 'Exclude explicit English colour stems and conspicuous Latin colour hints. Scan available earlier '
 'question and panel files at declared paths for both names, also declared common and scientific '
 'synonyms and prior protected species. Report genus/family overlap. Claim only local search scope '
 'and development status. Choose one per genus first, prefer new genera, different parts, no shared '
 'noun IDs and deterministic order. Fill to max 128 from remaining eligible, no substitutions. '
 'Preserve failure reasons. Independent source of labels from model, two USDA files not independent. '
 'No output-based inclusion. Underfill allowed, >=32 objects >=8 families for model pilot. '
 'No model run, no upload, 15min CPU, 1GiB disk.')
def inputs():
    prior=set()
    for pattern in ['routine-work/*/questions.jsonl','*/questions.jsonl','p44*/**/*questions.json',
        'p4439/guards/pairs.jsonl','*flower*/panel.json','fresh_flower_names_v1/species.json',
        'plant_alias_organ_v1/panel.jsonl','plant_part_color_material_v1/paired-material.jsonl',
        'fruit*/panel.json','*plant*/panel.json','*fruit*/pairs.jsonl','*flower*/pairs.jsonl']:
        prior.update(x for x in a.BASE.glob(pattern) if 'p4464' not in x.parts and x.is_file())
    return {x.relative_to(a.BASE).as_posix():file_sha(x) for x in sorted(prior)}
def ident():
    need(file_sha(prev.ROOT/'verification.json')==REF,'P4462')
    need(file_sha(USDA)=='2a08310dfc2fd33dd441e935ed169ab680bcea367e7bb5fb6c11d450d0c0d0bf','catalogue')
    need(file_sha(SOURCE/'plants.csv')=='aa30143ed0ed5e35f765961ecc84b0a12ecabfa3ebc5e26cd7d89502252eef1a','source')
    base=read(prev.w.D/'questions.json')
    need(base['design']['colors']==HUES and base['snapshot']['hashes']['tokenizer.json']==file_sha(parent.MDL/'tokenizer.json'),'tokenizer')
    return {k:base[k] for k in ['design','snapshot']}
def base_plan(entry,paths,label,why,hyp,prin,alt,rule,key,size,questions,split,acq,extra):
    p=read(prev.PLAN)
    scripts={x.name:file_sha(x) for x in [Path(entry),*paths,Path(__file__),Path(host.__file__),
        Path(src.__file__),Path(parent.__file__),HERE/'p4440_order.py',Path(cap.__file__)]}
    p.update(title=label,objective=why,hypothesis=hyp,principle=prin,alternatives=alt,criteria=rule,
        family_ids=['plant-usda-flower-fruitseed-4464'],
        dataset=dict(id=key,revision='v1',case_count=size,content_sha256=digest(questions),
            questions_file_sha256=digest(questions),split_manifest_sha256=digest(split),
            exposure='Development only. USDA reference fields. No independent confirmation or lockbox.'),
        analysis=dict(method_version=key+'-v1',code_sha256=digest(scripts),scoring_sha256=digest(rule),
            selection=dict(parent=REF,scripts=scripts,extra=extra),required_artifact_roles=['case_results']))
    p['acquisition'].update(code_sha256=digest(scripts),entrypoint_sha256=file_sha(Path(entry)),
        environment_sha256=digest(runtime_identity()),inputs_sha256=digest(questions),
        questions_file_sha256=digest(questions),capture=acq)
    validate_plan(p)
    return p
def design():
    q=ident()
    sources=dict(snapshot=file_sha(USDA),dataset=URL,files=src.inventory(SOURCE),prior=inputs(),tokenizer=q['snapshot']['tokenizer_sha256'])
    p=base_plan(__file__,[],'P4464 学名和俗名双名称双部位，USDA 特征与旧题暴露审查',
        '为输入嵌入、部位寻址和保护测试建立可追溯开发材料。','去旧、除歧义后可支持 128 个物义。',
        '按 USDA 编号与名称连接，保留花色和果实或种子色，逐行标记。','历史泄漏、俗名重名、色词线索、分类变化。',RULE,
        'p4464-material',534,sources,sources['prior'],dict(layers=[0],readouts=['noun'],targets=[],
        boundary='CPU metadata and tokenizer only, no model forward.'),dict(source=URL))
    p['acquisition'].update(precision='CPU text only',model_id='USDA PLANTS and Qwen tokenizer')
    validate_plan(p)
    return p,sources

def canon(s):return ' '.join(re.findall('[a-z]+',s.lower()))
def binomial(s):
    m=re.match(r"^([A-Z][a-z]+ [a-z][a-z-]+)(?:\s|$)",s)
    return m[1] if m else ''
def cue(c,n):
    c=canon(c)
    hints=HUES+['grey','scarlet','gold','silver','violet','crimson','ebony','ivory','snow','lemon','cream','azure','rust','ruby','bronze','copper','flame','indigo','rose','sulphur','sulfur','blood','lavender','chocolate','coral','tan','maroon']
    if any(k in c.split() or (len(k)>=4 and k in c.replace(' ','')) or (k=='red' and any(z.startswith('red') for z in c.split())) for k in hints):return 'English cue'
    if re.search(r'(alb[aui]|albo|albesc|flav|nigr|atr[auio]|purpur|rube|rubr|rose[ua]|aure|caerul|coerul|lute[auo]|virid|glauc|coccin|leuc|arg[e]nt|chrys|cyan|erythr|melan|fusc|violace|ochr|cinere|pallid)',n.lower()):return 'Latin cue'
    return ''
def catalogue():
    names=defaultdict(set);by_code={};others=defaultdict(set)
    with USDA.open(encoding='cp1252',errors='replace',newline='') as f:
        for x in csv.DictReader(f):
            n=binomial(x['Scientific Name with Author'])
            c=canon(x['Common Name'])
            if not n:continue
            code=x['Symbol']
            if x['Synonym Symbol']:
                others[code].add(canon(n))
                if c:others[code].add(c)
            else:
                by_code[code]=(n,c,x['Family'])
                if c:names[c].add(n)
    return names,by_code,others
def history(sources,lookup,log):
    words=defaultdict(set)
    for s in lookup:
        if s:words[s.split()[0]].add(tuple(s.split()))
    found={}
    checked=set()
    unique=set()
    pat=re.compile(rb'"([^"\\\r\n]{2,1200})"')
    prior=list(sources['prior'].items())
    for i,(rel,sha) in enumerate(prior):
        if sha in checked:continue
        checked.add(sha)
        p=a.BASE/rel
        if i%35==0:log(i,len(prior))
        # Every relevant candidate is ASCII. Match complete words, including in literal JSON prompts.
        for line in p.open('rb'):
            if not re.search(rb'[A-Za-z]',line):continue
            text=line.replace(b'\\n',b' ').replace(b'\\r',b' ').replace(b'\\t',b' ')
            for token in set(pat.findall(text.replace(b'\\"',b' '))):
                if token in unique:continue
                if len(unique)<500000:unique.add(token)
                if not re.search(b'[A-Za-z]',token):continue
                ts=canon(token.decode('utf8','ignore')).split()
                for j,t in enumerate(ts):
                    for key in words.get(t,()):
                        if tuple(ts[j:j+len(key)])==key:found.setdefault(' '.join(key),rel)
    log(len(prior),len(prior))
    return found,len(checked)
def choose(sources,first):
    from tokenizers import Tokenizer
    tt=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    start=time.monotonic()
    def log(i,n):
        elapsed=time.monotonic()-start
        need(elapsed<=900,'budget')
        check_write(D,2**28)
        msg=f'{parent.now()} prior {i}/{n} elapsed={elapsed:.1f}s ETA={elapsed*(n-i)/max(i,1):.1f}s'
        if first:
            print(msg,flush=True)
            with (D/'output.log').open('a',encoding='utf8') as f:print(msg,file=f)
    names,by_code,others=catalogue()
    with (SOURCE/'plants.csv').open(encoding='utf-8-sig',newline='') as f:source=list(csv.DictReader(f))
    need(len(source)==len({x['symbol'] for x in source})==534,'source')
    table=[];all_terms=set();syn={}
    for rev,x in enumerate(source,2):
        c=x['common_name'].strip();n=binomial(x['scientific_name']);gen=n.split(' ')[0]
        code=x['symbol'];fam=x['family']
        gold=[x[k].strip().lower().replace('grey','gray') for k in ('Flower Color','Fruit/Seed Color')]
        why=''
        if x['rank'].lower()!='species' or not n or not c or x['group'] not in ('Dicot','Monocot'):why='taxon'
        elif not all(k in HUES for k in gold):why='reference'
        elif by_code.get(code)!=(n,canon(c),fam):why='registry'
        elif names[canon(c)]!={n}:why='ambiguous'
        elif not re.fullmatch("[a-zA-Z][a-zA-Z' -]{1,58}",c):why='form'
        else:why=cue(c,n)
        if not why:
            syn[code]={canon(c),canon(n)}|others[code]
            all_terms.update(syn[code]|{canon(gen),canon(fam)})
        one=tt.encode(c,add_special_tokens=False).ids
        two=tt.encode(n,add_special_tokens=False).ids
        table.append(dict(case_id=code,source_row=rev,common=c,scientific=n,family=fam,genus=gen,
            flower=gold[0],fruitseed=gold[1],url=x['plants_profile'],reason=why,old_name='',old_genus='',old_family='',
            disjoint=not set(one).intersection(two),selected=False))
    old,nfiles=history(sources,all_terms,log)
    pool=[]
    for rec in table:
        if rec['reason']:continue
        hits=sorted(syn[rec['case_id']]&set(old))
        rec.update(old_name=old[hits[0]] if hits else '',old_genus=old.get(canon(rec['genus']),''),
                   old_family=old.get(canon(rec['family']),''))
        if hits:rec['reason']='prior name'
        else:pool.append(rec)
    pool.sort(key=lambda r:(bool(r['old_genus']),r['flower']==r['fruitseed'],not r['disjoint'],digest([4464,r['case_id']])))
    selected=[];gen=set();tax=set()
    for repeat in (False,True):
        for rec in pool:
            if len(selected)>=128:break
            if rec['scientific'] in tax or (not repeat and rec['genus'] in gen):continue
            gen.add(rec['genus']);tax.add(rec['scientific'])
            rec.update(selected=True,reason='selected')
            selected.append(rec)
    for rec in pool:
        if not rec['reason']:rec['reason']='reserve'
    total=len(selected);families=len({x['family'] for x in selected})
    result=dict(total=total,genera=len(gen),families=families,available=len(pool),
        reason=dict(Counter(r['reason'] for r in table)),disjoint=sum(t['disjoint'] for t in selected),
        diff=sum(x['flower']!=x['fruitseed'] for x in selected),new_genus=sum(not x['old_genus'] for x in selected),
        flower=dict(Counter(x['flower'] for x in selected)),fruitseed=dict(Counter(x['fruitseed'] for x in selected)),
        files=nfiles,manifest=len(sources['prior']),gate=total>=32 and families>=8)
    if first:
        save(D/'panel.json',selected)
        save(D/'matches.json',old)
    need(selected==read(D/'panel.json') and old==read(D/'matches.json'),'panel')
    host.write(D,result,table,[],first)
    print(result,flush=True)
def main(args):
    check_write(ROOT,2**30)
    p,s=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    if args.action=='local':
        D.mkdir()
        idx=dict(start=parent.now(),state='failed',run_id=None)
        try:
            save(D/'sources.json',s)
            choose(s,True)
            need(design()[0]==p,'source drift')
            idx['state']='completed'
        except BaseException:
            idx.update(error=traceback.format_exc())
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'index')
    if args.action=='verify':choose(s,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
