"""Post P4475 audit of observational side cues, using no further model runs."""
import csv,re
from collections import defaultdict
from p4475_forecast import (nat,p,BASE,h,oldn,mat,k,late,n,need,read,save,src,execute,file_sha,digest,validate_plan,lines,np,
     floats,natural,check_write,HERE,HUES,b,parent,logger,threadpool_limits,make,ci,Counter,Tokenizer)
import p4475_forecast as fc
ROOT=BASE/'stem';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='0b3ee6bffb50ae408a034b6c2194b5ffbc46869fe4ecbe2bffd597fc67c715a0'
RULE=('Post hoc challenge after weak pair-level accuracy and 60.7% score orientation. No new model execution. '
 'From previous local agreement table use scientific epithets only, no test species or pilot, only USDA '
 'single-family genera mapped to other families. Same material exclusions and two databases modal agreement. '
 'Simple additive-one smoothed 11-color conditional frequency on exact epithet or first 5 letters. '
 'Do not use genus as feature. Among new-selection-family different pairs test model association when neither '
 '5-letter stem occurs outside family. Contrast two-way signed logits with first and closed global winner, '
 'binary two-species closed assignment vs reversed, and forced choice of two colors. '
 'Report exact and prefix, sign ties get half, model residual orientation under absent prefix must exceed .55 with '
 'positive genus lower over .5 and at least 20 genera. Count stronger subset where neither side is resolved by '
 'the first token. Do not infer a fact from signal or ignore shorter stems, database overlap or lexical differences. '
 'Diagnostic of aggregate effects not new confirmation. Bootstrap 4000 by genus seed4475 CPU 900s disk1GiB.')
def design():
    q=fc.data()
    return make(__file__,'stem','P4475 属外种加词统计能否解释同属异色的微弱分数优势',
        '在未出现相同前五字母词干的物种对中，模型仍偏向资料中的颜色分配。',
        '剔除本批物种和同科记录，分别统计完整种加词、前五字母及模型的分配。',RULE,q,
        dict(ref=REF,source=file_sha(p.F),seed=4475),['p4475_natural.py','p4475_forecast.py'])
def prior():
    need(file_sha(fc.D/'index.json')==REF and read(fc.D/'index.json')['files']==src.inventory(fc.D),'prediction')
    need(file_sha(nat.D/'index.json')==fc.REF,'baseline')
    for name in ['main_base.npz','case_results.jsonl','questions.json']:
        need(file_sha(nat.D/name)==read(nat.D/'index.json')['files'][name],'raw')
    need(file_sha(p.F)=='c160efd080ac560fc933f3b372e90584731be42b3b6d0c975ce9857615f6ebf2','references')
def run(q,s):
    log=logger(D,900);log('start',0,3)
    panel=read(p.D/'pool.json')
    names={x['noun'] for x in panel['cases']}
    _,db,_=mat.catalogue()
    families=defaultdict(set)
    for name,_,family in db.values():
        if family:families[name.split()[0]].add(family)
    freq=defaultdict(list);records=[]
    with p.F.open(encoding='utf-8-sig',newline='') as f:
        for line,x in enumerate(csv.DictReader(f),2):
            name=x['standard_taxon_name_binominal'].strip()
            if name in names or not re.fullmatch('[A-Z][a-z]+ [a-z][a-z-]+',name):continue
            g,stem=name.split()
            if len(families[g])!=1:continue
            v=[x[k0].lower().strip().replace('grey','gray') for k0 in panel['sources']]
            a=[z for z in v if z not in ('','na','nan','null')]
            if len(a)<2 or len(set(a))!=1 or a[0] not in HUES or mat.cue('',name) or not set(name.lower().split()).isdisjoint(HUES):continue
            fam=next(iter(families[g]));records.append([line,name,fam,a[0]])
            for mode,token in [('exact',stem),('prefix',stem[:5])]:freq[mode,token].append((fam,HUES.index(a[0])))
    log('source',1,3)
    save(D/'source.json',records)
    counts=[]
    for v in q['cases']:
        stem=v['noun'].split()[1]
        counts.append([np.bincount([z for fam,z in freq[t,u] if fam!=v['family']],minlength=11)
                      for t,u in [('exact',stem),('prefix',stem[:5])]])
    np.save(D/'counts.npy',np.array(counts));log('frequencies',2,3)
    log('finish',3,3)
def score(q,s,first):
    rows=q['cases'];counts=np.load(D/'counts.npy')
    scores=np.load(nat.D/'main_base.npz')['scores'][:,:11].astype(float)
    seq=[r for r in lines(nat.D) if r['stage']=='main']
    tab=[];stats=[];rep=dict(source=len(read(D/'source.json')))
    for i in range(0,len(rows),2):
        a,d=rows[i:i+2]
        if a['panel']!='diff':continue
        y,z=a['gold'],d['gold']
        left=scores[i,y]-scores[i,z];right=scores[i+1,z]-scores[i+1,y]
        x=np.log1p(counts[i:i+2]);comp=x[0,:,y]-x[0,:,z]+x[1,:,z]-x[1,:,y]
        t=[seq[j]['first'] for j in (i,i+1)]
        w=[seq[j]['word'] if seq[j]['word']==seq[j]['first'] else -1 for j in (i,i+1)]
        tab.append(dict(pair=a['pair'],order=a['order'],genus=a['genus'],x=a['noun'],u=d['noun'],unseen=a['unseen'],
                 y=y,z=z,left=float(left),right=float(right),gain=float(left+right),forced=bool(left>0 and right>0),
                 exactN=int(counts[i:i+2,0].sum()),prefixN=int(counts[i:i+2,1].sum()),exact=float(comp[0]),prefix=float(comp[1]),
                 actual=w,both=w==[y,z],rev=w==[z,y],same=bool(t[0]==t[1]>=0),miss=t[0]!=y and t[1]!=z))
    def col(key):return np.array([x[key] for x in tab])
    for name,mask in dict(all=np.ones(len(tab),bool),new=col('unseen'),absent=col('unseen')&(col('prefixN')==0),
              no_exact=col('unseen')&(col('exactN')==0),present=col('unseen')&(col('prefixN')>0),
              bothmiss=col('unseen')&col('miss'),same_first=col('unseen')&col('same')).items():
        if not mask.any():continue
        g=col('genus')[mask];d=col('gain')[mask]
        r=dict(group=name,rows=len(g),genera=len(set(g)),both=int(col('both')[mask].sum()),rev=int(col('rev')[mask].sum()),
               forced=int(col('forced')[mask].sum()),same=int(col('same')[mask].sum()),positive=int(sum(d>0)),tied=int(sum(d==0)))
        for key in ['gain','prefix','exact']:
            x=col(key)[mask];v=.5+.5*np.sign(x)
            r[key],r[key+'_low'],r[key+'_high']=ci(v,g);r[key+'_nonzero']=int(sum(x!=0))
        r['adv'],r['lower'],r['upper']=ci((np.sign(d)-np.sign(col('prefix')[mask]))*.5,g)
        stats.append(r);rep[name]=r
    a=rep.get('absent',{})
    rep['passed']=bool(a.get('genera',0)>=20 and a['gain']>.55 and a['gain_low']>.5)
    return rep,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
