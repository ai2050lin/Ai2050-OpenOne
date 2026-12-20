"""P4448. Read the saved P4441/43 outputs only. Cross-check the published counts
without a solver, forward pass, data fitting, centre request or new candidate.
"""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import gzip
import json

import p4448_local_replay as replay

read, need, sha = replay.read, replay.need, replay.file_sha
ROOT = replay.ROOT
SITES = replay.parent.SITES
EPS = F(1, 10)


def records(name):
    with gzip.open(ROOT / (name + '.jsonl.gz'), 'rt', encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def verified_files():
    top = read(ROOT / 'local-index.json')
    need(top['files'] == replay.contents(ROOT), 'root inventory changed')
    need(set(top['children']) == {'p4441', 'p4443'}, 'missing child')
    for k, value in top['children'].items():
        folder = ROOT / k
        path = folder / 'local-index.json'
        idx = read(path)
        need(sha(path) == value and idx['state'] == 'completed'
             and idx['files'] == replay.contents(folder), 'child inventory changed')
        report = read(folder / 'conclusion.json')
        need(report['local_only'] and report['scientific_review'] == 'pending'
             and not report['centre_registered'], 'status mismatch')
    refs = read(ROOT / 'inputs.json')
    need(sha(ROOT / 'p4441/analysis.plan.json') == replay.PLAN == refs['plans']['p4441']
         and sha(ROOT / 'p4443/transfer.rule.json') == replay.RULE == refs['plans']['p4443'], 'plan drift')
    for filename, digest in refs['source_hashes'].items():
        need(sha(ROOT/filename) == sha(Path(__file__).with_name(filename)) == digest, 'code drift')
    need(read(ROOT/'p4443/reproducibility.json')['local_p4441_index'] == top['children']['p4441'],
         'wrong local parent')


def lp():
    rows = list(records('p4441/case_results'))
    named = replay.parent.NAMES
    expected = {f'{s}_{i}_{r}_{f}' for s, i, r, f in product(SITES, range(6), (0,1), ('pool',0,1))}
    need({z['case_id'] for z in rows} == expected and len(rows) == 180, 'solution IDs')
    q = read(ROOT / 'p4441/questions.json')['cases']
    for z in rows:
        site, i, r, f = z['case_id'].split('_')
        need((site,named[int(i)],int(r),f)==(z['site'],z['noun'],z['role'],str(z['fold'])), 'case drift')
        targets = [j for j,x in enumerate(q) if (f=='pool' or x['form']==int(f))
                   and x['noun']==z['noun'] and x['role']==int(r)]
        need(z['train_targets'] == targets and z['train_guards'] == (244 if f=='pool' else 122), 'training rows')
        g = z['gain']
        lo,hi,single = F(g['lower']),F(g['upper']),F(z['single']['trained'])
        need(0 <= lo <= hi and 0 <= single <= hi and F(g['norm']) <= 16 and F(g['guarded']) <= EPS, 'interval')
        need(g['status'] == ('witness' if lo>=1 else 'excluded' if hi<1 else 'unresolved'), 'gain decision')
        if f != 'pool':
            for t,a in [(z,lo), (z['single'],single)]:
                held = t['held']
                need(held['passed'] == (a>=1 and F(held['minimum'])>=1 and F(held['maximum_abs'])<=EPS),
                     'wrong transfer decision')
    def summary(group):
        best = max(group,key=lambda z:F(z['gain']['upper']))
        top = max(group,key=lambda z:F(z['single']['trained']))
        return dict(cases=len(group), decision=dict(Counter(z['gain']['status'] for z in group)),
                    witnesses=[z['case_id'] for z in group if z['gain']['status']=='witness'],
                    largest_upper=best['case_id'], upper=float(F(best['gain']['upper'])),
                    max_gap=max(float(F(z['gain']['upper'])-F(z['gain']['lower'])) for z in group),
                    best_single=top['case_id'], single_max=float(F(top['single']['trained'])),
                    single_ok=sum(F(z['single']['trained'])>=1 for z in group))
    def block(data):
        pooled = [z for z in data if z['fold']=='pool']
        folds = [z for z in data if z['fold']!='pool']
        ans = dict(pooled=summary(pooled), training=summary(folds))
        for part in ['joint','single']:
            hits = Counter(z['case_id'].rsplit('_',1)[0] for z in folds
                           if (z if part=='joint' else z['single'])['held']['passed'])
            ans[part] = dict(one_way_passes=sum(hits.values()),both=sum(v==2 for v in hits.values()))
        ans['watermelon_pool_upper'] = [float(F(z['gain']['upper'])) for z in pooled if z['noun']=='watermelon']
        return ans
    output = {site:block([z for z in rows if z['site']==site]) for site in SITES}
    output['overall'] = block(rows)
    return output,{z['case_id']:z for z in rows}


def block_check(data, indices, b, norm):
    pos = [(k, v) for k,v,g in (data[i] for i in indices) if g=='target']
    guards = [(k,v,g) for k,v,g in (data[i] for i in indices) if g!='target']
    m = min(v for k,v in pos)
    h = max(abs(v) for k,v,g in guards)
    mins = [k for k,v in pos if v==m]
    maxes = [[k,g] for k,v,g in guards if abs(v)==h]
    n = sum(abs(v)>EPS for k,v,g in guards)
    need((len(pos),len(guards),m,h,n,mins[0],*maxes[0]) ==
         (b['targets'],b['guards'],F(b['minimum']),F(b['maximum_abs']),b['violations'],
          b['weakest'],b['worst'],b['worst_group']), 'block mismatch')
    need(b['fixed'] == (m>=1 and h<=EPS and norm<=16), 'fixed decision')
    possible = m>0 and h<=m*EPS and norm<=16*m
    reason = 'nonpositive_target' if m<=0 else '+'.join(
        k for k,v in [('budget',norm>16*m),('spill',h>m*EPS)] if v) or 'possible'
    bounds = b['interval']
    need((bounds['eligible'],bounds['reason'])==(possible,reason), 'positive scale criterion')
    if m>0:
        need(F(bounds['lo'])==1/m and F(bounds['hi'])==(min(EPS/h,F(16)/norm) if h else F(16)/norm),
             'dose endpoints')
    return dict(minimum=float(m), maximum_abs=float(h), weakest=mins, worst=maxes,
                violations=n, negatives=sum(v < -EPS for k,v,g in guards), guards=len(guards),
                targets=len(pos), reason=reason, fixed=b['fixed'])

def directions(cert):
    q=read(ROOT/'p4443/questions.json')
    need(q['fruit']==read(ROOT/'p4441/questions.json'), 'fruit changed')
    ordered=[prefix+'/'+r['case_id'] for prefix in ['fruit','v1','v2'] for r in q[prefix]['cases']]
    need(len(set(ordered))==1048,'missing row identities')
    expected={f'{s}_{r}_{f}_{m}' for s,r,f,m in product(SITES,(0,1),('pool',0,1),('joint','single'))}
    responses=records('p4443/case_results')
    table={}
    counts=Counter()
    for row in records('p4443/directions'):
        name=row['direction']
        need(name in expected and name not in table, 'direction key')
        s,r,f,method=name.split('_')
        ref=cert[f'{s}_0_{r}_{f}']
        d=row['diagnostics']
        norm=F(d['norm'])
        need(norm<=16 and row['training_divisor']==ref['denominator'], 'budget and denominator')
        data=[]
        failures=Counter()
        for j,k in enumerate(ordered):
            a=next(responses)
            need((a['direction'], a['row'],a['case_id'])==(name,j,k), 'row key')
            v=F(a['value'])
            group=a['group']
            valid=v>=1 if group=='target' else abs(v)<=EPS
            need(a['passed']==valid,'case threshold')
            data.append((k,v,group))
            if not valid:
                failures[k.split('/')[0]+'/'+group]+=1
        need(failures==row['failures'], 'failure counts')
        split={'v1':range(248,648),'v2':range(648,1048)}
        split['train']=[j for j,y in enumerate(q['fruit']['cases']) if f=='pool' or str(y['form'])==f]
        if f!='pool':
            split['held']=[j for j in range(248) if j not in split['train']]
        need(set(split)==set(d['blocks']),'missing panel')
        blocks={b:block_check(data,ii,d['blocks'][b],norm) for b,ii in split.items()}
        blocks['all']=block_check(data,range(1048),d['all'],norm)
        train=F(d['blocks']['train']['minimum'])
        need(train==F(ref['gain']['lower'] if method=='joint' else ref['single']['trained']), 'parent train')
        if f!='pool':
            orig=(ref if method=='joint' else ref['single'])['held']
            need(all(orig[k]==d['blocks']['held'][k] for k in ['minimum','maximum_abs']), 'parent holdout')
        scale=d['train_unit']
        if blocks['train']['fixed']:
            need(F(scale['factor'])==1/train and scale['passed']==(
                F(d['all']['minimum'])>=train and F(d['all']['maximum_abs'])<=EPS*train and norm<=16*train),
                'train-only dose')
        else:
            need(scale is None,'ineligible dose')
        category=('zero_witness' if not norm else 'fixed_pass' if blocks['all']['fixed'] else
                  'excluded_on_ray' if blocks['all']['reason']!='possible' else
                  'train_attenuation_pass' if scale and scale['passed'] else 'undemonstrated')
        need(d['status']==category,'dose classification')
        counts[method+('/pool/' if f=='pool' else '/transfer/')+category]+=1
        corners=row['rectangles']
        need(len(set(tuple(c['rows']) for c in corners))==len(corners)==76, 'rectangle count')
        for c in corners:
            i,j,k,l=c['rows']
            a,b,t,u=[data[idx][1] for idx in (i,j,k,l)]
            val=a-b-t+u
            need(F(c['interaction'])==val and F(c['absolute_total'])>=abs(val) and
                 c['passes_necessary']==(val>=1-3*EPS),'rectangle identity')
        table[name]=dict(blocks=blocks,status=category,rectangles_ok=sum(c['passes_necessary'] for c in corners),
                         failures=dict(failures),train_unit=scale)
    need(next(responses,None) is None and expected==set(table), 'incomplete directions')
    need(counts==read(ROOT/'p4443/conclusion.json')['counts'],'conclusion counts')
    totals={}
    for method in ['joint','single']:
        rows=[x for k,x in table.items() if k.endswith('_'+method)]
        totals[method]=dict(status=dict(Counter(z['status'] for z in rows)),
            reasons=dict(Counter(z['blocks']['all']['reason'] for z in rows)),
            fixed_by_panel={panel:sum(z['blocks'].get(panel,{}).get('fixed',False) for z in rows)
                            for panel in ('train','held','v1','v2','all')},
            rectangles_ok=sum(z['rectangles_ok'] for z in rows),
            rectangles_all_ok=sum(z['rectangles_ok']==76 for z in rows),
            worst_ties=sum(len(z['blocks']['all']['worst'])>1 for z in rows),
            weakest_ties=sum(len(z['blocks']['all']['weakest'])>1 for z in rows))
    return totals,table


def main():
    replay.check_write(ROOT.parent,16*2**20)
    verified_files()
    summary,cert=lp()
    totals,table=directions(cert)
    report=dict(scope='P4448 local output audit only, not registered or independently replicated',
                index_sha256=sha(ROOT/'local-index.json'),report_code_sha256=sha(Path(__file__)),
                p4441=summary,p4443=totals,directions=table)
    dest=ROOT.parent/'summary.json'
    if dest.exists():
        need(read(dest)==report,'existing output differs')
    else:
        replay.save(dest,report)
    print(sha(dest),summary['overall'],totals,flush=True)


if __name__=='__main__':
    main()
