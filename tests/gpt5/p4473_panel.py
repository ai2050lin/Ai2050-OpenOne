"""P4473, build disjoint natural-query controls. No activation differences or donor answers for addressing."""
from collections import Counter,defaultdict
import re, itertools
import p4472_native as n, p4472_rank as r, p4472_causal as c, p4470_natural as nat
from p4472_native import (np,read,save,need,file_sha,b,e,LS,DIM,bf,floats,threadpool_limits,src,execute,
                          check_write,json,parent,Path,HERE,digest,validate_plan,HUES)
from p4467_shared import logger
from tokenizers import Tokenizer
BASE=n.BASE.parent/'p4473';ROOT=BASE/'panel';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='aba84cc01cf69e780dbb93c15884f5595bcc117c5a2c60e8d71f666284273728'
PARENTS=[*e.g.p.INPUTS,nat.D]
HASH=[*e.g.p.REF,'3a7cf751d409a19550a824d469583e292a41c6845d1e5ffd4a95a195847b29da']
RULE=('Development only. Reuse P4464/4467/4470 single strict plant prompts, no simultaneous eligibility required. '
 'No explicit color cues. Canonical scientific aliases merged across releases, remove conflicting vernaculars. '
 'One reference-correct flower input per species, common before scientific, form 0, NP preferred. '
 'Freeze same-name reversed order, alias same order, alternate wording, and same name/order fruit or separate fruitseed if strict. '
 'Maximal disjoint same-color dyads, greedy within new-to-Nfit families and exposure class; favor genus, family, '
 'matching form, name type, order, and shared tokens. Exposure rel P4472 by taxon. Never call unseen answers. '
 'No weight editing. Need >=20 family-held pairs outside P4472 species for a separate descriptive screen, '
 '>=20 alias taxa without shared name token for alias grade. 900s CPU, disk 1GiB.')
def make(entry,tag,title,hyp,method,rule,q,s,extra=(),gpu=False,layers=(5,9,11),boundary='Existing strict single-query materials'):
    code=['p4472_native.py','p4472_rank.py','p4472_causal.py','p4470_natural.py','p4469_pairs.py',
          'p4470_heads.py','p4466_run.py','p4469_cuda.py','p4466_address.py','p4473_panel.py']
    p=n.m.base_plan(entry,[HERE/f for f in code+list(extra)],title,
        '题面未给色时，从单一输入选择固定神经元，检验同物异名保留和他物同色干扰。',hyp,method,
        '问法复用、别名词形、类别先验、基线选题偏差、共同词元和离开自然分布。',rule,
        'p4473-'+tag,len(q['cases']),q,s,dict(layers=list(layers),readouts=['noun','part','answer'],
         batch=8,pad=64,targets=(['B34/U9998'] if 34 in layers else []),boundary=boundary),
        dict(ref=REF,parents=HASH,settings=s))
    p['family_ids']=['plant-4470-modal-flower','plant-alias-organ','plant-usda-flower-fruitseed-4464']
    p['acquisition'].update(inputs_sha256=digest([x['ids'] for x in q['cases']]),
          precision='CUDA BF16, FP32 readouts' if gpu else 'CPU native BF16 and FP32/FP64')
    p['dataset']['exposure']='All natural answers exposed in P4464/4467/4470. Family separation relative to Nfit only. No blind test.'
    if gpu:p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,s
def lines(d):return [json.loads(a) for a in (d/'case_results.jsonl').read_text('utf8').splitlines()]
def prior():
    nat.prior()
    need(file_sha(n.BASE/'verification.json')==REF,'P4472')
    for mod in [r,n,c]:
        ix=read(mod.D/'index.json')
        need(read(n.BASE/'verification.json')['stages'][mod.ROOT.name]['index']==file_sha(mod.D/'index.json')
            and ix['state']=='completed' and src.inventory(mod.D)==ix['files'],'P4472 source')
    for d,sha in zip(PARENTS,HASH):
        ix=read(d/'index.json')
        need(file_sha(d/'index.json')==sha and ix['state']=='completed','past')
        for k in ['case_results.jsonl','questions.json','main_base.npz','main_hs40.npy','main_hs05.npy']:
            need(ix['files'][k]==file_sha(d/k),'raw')
def canon(s):return ' '.join(s.lower().split())
def pool():
    q=n.m.ident()
    rows=[];latin={}
    for pair in read(nat.panel.D/'pairs.json'):
        for x in [pair['one'],pair['two']]:latin[(2,x['symbol'])]=canon(x['scientific'])
    for x in read(nat.panel.D/'organ.json'):latin[(2,str(x['gbif']))]=canon(x['taxon'])
    for source,d in enumerate(PARENTS):
        data=read(d/'questions.json')
        need(all(data[k]==v for k,v in q.items()),'snapshot')
        i=-1
        for row,out in zip(data['cases'],lines(d),strict=True):
            need(row['case_id']==out['case_id'],'row')
            if row['name']=='scientific':latin[(source,row['symbol'])]=canon(row['noun'])
            if row['stage']!='main':continue
            i+=1
            if row['field'] not in ('flower','fruit','fruitseed'):continue
            if source<2:
                ok=out['match'] and out['first_match'] and not out['tie'] and out['closed']
                gold=row['gold']
                need(out['ref']==HUES[gold],'ref')
            else:ok=out['strict'];gold=out['word']
            v=dict(row,origin=source,index=i,valid=bool(ok),gold=gold,case_id=str(source)+'/'+row['case_id'])
            rows.append(v)
    for x in rows:x['taxon']=latin[(x['origin'],x['symbol'])]
    return dict(**q,cases=rows)
def design():
    q=pool()
    return make(__file__,'panel','P4473 单题寻址的同色配对与无共享词元别名清单',
       '已有单题覆盖足以区分别名与同色邻居。','按学名合并并严控别名与颜色冲突。',RULE,q,dict(sources=HASH,old=REF))
def toks(v):return {v['ids'][i] for i in v['spans']['N']}
def select(q):
    old=n.data()['cases']
    fit=r.groups(dict(cases=old),read(r.D/'selection.json'))['Nfit']
    trainfamilies={x['family'] for i,x in enumerate(old) if fit[i]}
    trainnames={canon(x['noun']) for i,x in enumerate(old) if fit[i]}
    oldnames={canon(x['noun']) for x in old}
    oldids={x['symbol'] for x in old}
    index=defaultdict(set);pool=defaultdict(list)
    for i,x in enumerate(q['cases']):
        index[canon(x['noun'])].add(x['taxon'])
        pool[x['taxon']].append(x)
    reasons=Counter();entities={}
    for key,vs in sorted(pool.items()):
        good=[]
        for x in vs:
            if not x['valid']:continue
            if len(index[canon(x['noun'])])>1:reasons['ambiguous_name']+=1;continue
            if len(x['ids'])>59 or x.get('hint') or not set(re.findall('[a-z]+',x['text'].lower())).isdisjoint(HUES):
                reasons['color_or_length']+=1;continue
            good.append(x)
        flowers=[v for v in good if v['field']=='flower']
        if not flowers:reasons['no_strict_flower']+=1;continue
        if len({x['gold'] for x in flowers})!=1:reasons['ambiguous_color']+=1;continue
        seen=any(v['family'] in trainfamilies or canon(v['noun']) in trainnames for v in vs)
        old72=any(v['symbol'] in oldids or canon(v['noun']) in oldnames for v in vs)
        exposure='fitFamily' if seen else 'seen72' if old72 else 'other'
        a=min(flowers,key=lambda v:(v['form'],v['name']!='common',v['order']!='NP',v['case_id']))
        def get(mode):
            out=[]
            for x in good:
                same=canon(x['noun'])==canon(a['noun'])
                frame=x['form']==a['form'];order=x['order']==a['order']
                if mode in ('fruit','fruitseed'):ok=x['field']==mode and same and frame and order
                elif mode=='alias':ok=x['field']=='flower' and not same and x['name']!=a['name'] and frame and order
                elif mode=='order':ok=x['field']=='flower' and same and frame and not order
                else:ok=x['field']=='flower' and same and not frame and order
                if ok:out.append(x)
            return min(out,key=lambda v:v['case_id']) if out else None
        follow={k:v for k in ['alias','order','frame','fruit','fruitseed'] if (v:=get(k)) is not None}
        entities[key]=dict(a=a,subset=exposure,follow=follow)
    edges=[]
    for u,v in itertools.combinations(entities,2):
        A,B=entities[u],entities[v];a,b0=A['a'],B['a']
        if A['subset']!=B['subset'] or a['gold']!=b0['gold']:continue
        ta,tb=toks(a),toks(b0)
        rank=(a['genus']!=b0['genus'],a['family']!=b0['family'],a['form']!=b0['form'],
              a['name']!=b0['name'],a['order']!=b0['order'],-len(ta&tb)/len(ta|tb),abs(len(a['ids'])-len(b0['ids'])))
        edges.append((rank,u,v))
    used=set();rows=[];pairs=[]
    for _,u,v in sorted(edges):
        if u in used or v in used:continue
        used.update([u,v]);pair=len(pairs);pairs.append([u,v])
        for j,key in enumerate([u,v]):
            obj=entities[key];a=obj['a']
            for role,x in dict(anchor=a,**obj['follow']).items():
                rows.append(dict(x,role=role,subset=obj['subset'],duo=pair,refid=2*pair+j,
                                  shared=len(toks(a)&toks(x)),other=2*pair+1-j))
    reasons['unmatched']=len(entities)-len(used)
    need(len(set(x['text'] for x in rows))==len(rows),'duplicate prompt')
    return dict(design=q['design'],snapshot=q['snapshot'],cases=rows,pairs=pairs,
                trainfamilies=sorted(trainfamilies),reasons=dict(reasons))
def run(q,s):
    log=logger(D,900);log('start',0,1)
    v=select(q);save(D/'material.json',v)
    tok=Tokenizer.from_file(str(parent.MDL/'tokenizer.json'))
    for x in v['cases']:
        need(tok.encode(x['text'],add_special_tokens=False).ids==x['ids'],'tokens')
        need(tok.decode([x['ids'][i] for i in x['spans']['N']])==x['noun'],'span')
        need(x['pos'][3]==len(x['ids'])-1>max(x['spans']['N']+x['spans']['P']),'visible')
    log('material',1,1)
def score(q,s,first):
    v=read(D/'material.json');need(v==select(q),'stable')
    rows=v['cases'];ref={x['refid']:x for x in rows if x['role']=='anchor'}
    need(len(ref)==2*len(v['pairs'])==len(set(x['taxon'] for x in rows)),'partition')
    rep=dict(total=len(rows),taxa=len(ref),reasons=v['reasons'])
    stats=[];table=[]
    for subset in ('other','seen72','fitFamily','held','all'):
        sel=[x for x in rows if x['subset']==subset or subset=='all' or (subset=='held' and x['subset']!='fitFamily')]
        anchors=[x for x in sel if x['role']=='anchor']
        v0=dict(group=subset,n=len(sel),taxa=len(anchors),families=len({x['family'] for x in anchors}),
          pairs=len(anchors)//2,genus=sum(x['genus']==ref[x['other']]['genus'] for x in anchors)//2,
          alias_disjoint=sum(x['role']=='alias' and x['shared']==0 for x in sel),
          **{k:sum(x['role']==k for x in sel) for k in ['alias','order','frame','fruit','fruitseed']})
        rep[subset]=v0;stats.append(v0)
    for x in rows:
        y=ref[x['refid']];z=ref[x['other']]
        need(y['taxon']==x['taxon']!=z['taxon'] and y['gold']==z['gold'] and x['duo']==z['duo'],'dyad')
        need((x['family'] not in v['trainfamilies']) or x['subset']=='fitFamily','family')
        table.append({k:x[k] for k in ['case_id','duo','refid','role','origin','index','family','taxon','gold','shared','subset']})
    return rep,table,stats
if __name__=='__main__':
    check_write(BASE,2**30);BASE.mkdir(exist_ok=True)
    execute(src.arguments(),ROOT,design,run,score,prior,False,1)
