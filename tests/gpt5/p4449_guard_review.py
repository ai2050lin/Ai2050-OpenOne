"""P4449. Review of the P4447 frozen four-group decisions. No fitting or model code.
All changes of mask refer to existence in the same fixed linear class. A relaxed
problem may have a different solution. No inference about behavioural side effects.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import gzip
import json

YES, NO, UNKNOWN = 'witness', 'excluded', 'unresolved'
MASKS = tuple(range(16))
BITS = (1, 2, 4, 8)
SIZES = (4, 4, 228, 8)
GROUPS = ('other_part', 'whole', 'other_named', 'anonymous')


def need(value, reason):
    if not value:
        raise ValueError(reason)


def subset(a, b):
    return a & b == a


def classify(status):
    """Obtain logical consequences by subset closure, with missing decisions explicit."""
    need(set(status) == set(MASKS) and set(status.values()) <= {YES, NO, UNKNOWN}, 'mask coverage')
    active = [m for m in MASKS if status[m] == YES]
    blocked = [m for m in MASKS if status[m] == NO]
    need(not any(subset(b, a) for a in active for b in blocked), 'inconsistent certificates')
    d = [YES if any(subset(m,a) for a in active) else
         NO if any(subset(b,m) for b in blocked) else UNKNOWN for m in MASKS]
    minimum = [m for m in MASKS if d[m]==NO and all(
        d[k]==YES for k in MASKS if k!=m and subset(k,m))]
    uncertain = [m for m in MASKS if d[m]==NO and m not in minimum and not any(
        d[k]==NO for k in MASKS if k!=m and subset(k,m))]
    # The deletion set must hit every minimal conflict. With unknowns, require a
    # witness for the remaining mask and an exclusion for every smaller deletion.
    repairs = [r for r in MASKS if d[15^r]==YES and all(
        d[15^s]==NO for s in MASKS if s!=r and subset(s,r))]
    sufficient = [b for b in BITS if d[b]==NO and d[0]==YES]
    rescues = [b for b in BITS if d[15^b]==YES and d[15]==NO]
    if d[0]==NO:
        reason = 'target_or_budget'
    elif d[1]==NO:
        reason = 'other_part_already_excludes'
    elif d[3]==YES:
        reason = 'pair_feasible'
    elif d[1]==YES and d[3]==NO:
        reason = {NO:'whole_alone_excludes', YES:'joint_conflict_only',
                  UNKNOWN:'whole_alone_unknown'}[d[2]]
    else:
        reason = 'indeterminate'
    if UNKNOWN not in d:
        hit = [r for r in MASKS if all(r & m for m in minimum)]
        need(repairs==[r for r in hit if not any(v!=r and subset(v,r) for v in hit)],
             'deletion theorem')
        need(rescues==[b for b in BITS if minimum and all(b & m for m in minimum)],
             'single deletion theorem')
    return dict(decisions=d, minimal=minimum, uncertain=uncertain,
                unresolved=[m for m in MASKS if d[m]==UNKNOWN],
                sufficient_alone=sufficient, restores_alone=rescues, minimal_deletions=repairs,
                whole_contrast=reason, match=(d[1]==YES and d[3]==NO),
                unknown=(d[1]!=NO and d[3]!=YES and not(d[1]==YES and d[3]==NO)))


def decisions(rec):
    cases = rec['cases']
    need([c['mask'] for c in cases]==list(MASKS),'out-of-order masks')
    for m,c in enumerate(cases):
        need(c['groups']==[k for k,b in zip(GROUPS,BITS) if b&m] and
             c['guards']==sum(n for n,b in zip(SIZES,BITS) if b&m), 'groups')
        g = c['joint']
        lo, hi, one = F(g['lower']), F(g['upper']), F(c['single']['gain'])
        need(0<=lo<=hi and 0<=one<=hi and 0<=F(g['norm'])<=16 and
             0<=F(g['guarded'])<=F(1,10), 'bounds')
        need(g['status']==(YES if lo>=1 else NO if hi<1 else UNKNOWN) and
             c['single']['status']==(YES if one>=1 else NO), 'rounded or changed decision')
        src=c['source']
        if m==15:
            need(src=='P4441_pool','missing prior')
        elif src.startswith('exclusion_from_'):
            start=int(src.split('_')[-1])
            need(start<m and subset(start,m) and g['status']==cases[start]['joint']['status']==NO,
                 'propagation mismatch')
        elif src=='witness_from_full':
            need(g['status']==cases[15]['joint']['status']==YES,'propagation mismatch')
        else:
            need(src=='solve','unknown proof source')
    ans={}
    for method in ('joint','single'):
        raw={c['mask']:c[method]['status'] for c in cases}
        a=classify(raw)
        ref=rec['summary'][method]
        need((a['minimal'],a['uncertain'],a['unresolved'],a['decisions'][15])==
             (ref['minimal_masks'],ref['uncertain_minima'],ref['undecided'],ref['full']), 'decision drift')
        need({str(k):v for k,v in enumerate(a['decisions']) if v!=raw[k]}==ref['proved_by_inclusion'],
             'subset drift')
        ans[method]=a
    return ans


def read_gzip(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        yield from map(json.loads,f)


def summarize(items):
    return dict(n=len(items), masks={str(m):dict(Counter(z['decisions'][m] for z in items)) for m in MASKS},
                whole_contrast=dict(Counter(z['whole_contrast'] for z in items)),
                conflicts=dict(Counter(str(k) for z in items for k in z['minimal'])),
                patterns=dict(Counter(','.join(map(str,z['minimal'])) for z in items)),
                restores=dict(Counter(str(k) for z in items for k in z['restores_alone'])),
                multiple=sum(len(z['minimal'])>1 for z in items),
                uncertain=sum(bool(z['uncertain'] or z['unresolved']) for z in items))

def verify_artifacts(folder, parent, runner, progress=None):
    """Read a completed P4447 result and check outputs. Requires a reviewed source.
    Does not start a new solve. Uses frozen model/column ordering and old hash list.
    """
    read,sha=runner.read,runner.file_sha
    rows=read(folder/'questions.json')['cases']
    keys,ids=runner.core.layout(rows)
    need(sha(folder/'questions.json')==sha(parent/'questions.json'),'wrong original questions')
    prev={r['case_id']:r for r in read_gzip(parent/'case_results.jsonl.gz')}
    need(len(prev)==180,'wrong parent count')
    report=read(folder/'conclusion.json')
    need(report['completed']==60 and report['orientations']==800,'partial result')
    prior={}
    paths=Counter()
    for r in read_gzip(folder/'case_results.jsonl.gz'):
        idx=r['case_id']
        name=r['noun']
        role,site=r['role'],r['site']
        need(idx==f'{site}_{runner.parent.NAMES.index(name)}_{role}_pool' and idx not in prior and
             r['proof_file']=='proof_'+idx+'.npz' and sha(folder/r['proof_file'])==r['sha256'],'proof identity')
        code=runner.core.partition(rows,ids[name],role)
        need(code.tolist()==r['code'],'membership')
        runner.check_full(prev[idx],site,name,role,r['denominator'],code,r['cases'][15])
        a=decisions(r)
        for case in r['cases']:
            paths[case['source'].split('_from_')[0]]+=1
        a.update(site=site,noun=name,role=role,denominator=r['denominator'],
                 cases=[dict(source=z['source'],joint=[float(F(z['joint'][k])) for k in ('lower','upper')],
                             single=float(F(z['single']['gain']))) for z in r['cases']])
        prior[idx]=a
        if progress and len(prior)%12==0:
            progress(len(prior))
    expected={f'{s}_{n}_{r}_pool' for s,n,r in product(runner.parent.SITES,range(6),(0,1))}
    need(set(prior)==expected and dict(paths)==report['mask_provenance'] and sum(paths.values())==960,
         'incomplete proof inventory')
    melons=[k for k,v in prior.items() if v['noun']=='watermelon']
    for flag,key in [('match','hypothesis_matches'),('unknown','unresolved_watermelon')]:
        need(sorted(k for k in melons if prior[k]['joint'][flag])==sorted(report[key]),'primary contrast')
    seen=set()
    counts=Counter()
    for row in read_gzip(folder/'triads.jsonl.gz'):
        s,i,f,o,r=[row[x] for x in ('site','item','form','order','role')]
        key=s,i,f,o,r
        need(key not in seen and row['indices']==[keys[i,f,o,j] for j in (r,1-r,2)],'triple identity')
        need(row['denominator']==prior[f'{s}_0_0_pool']['denominator'],'triple scale')
        seen.add(key)
        cert=row['result']
        if cert is not None:
            w,h=F(cert['mixing']),F(cert['residual'])
            need(0<w<=1 and h>=0 and ((2-w)/10+16*h)/w==F(cert['upper'])<1,'triple bound')
            counts[s]+=1
            for z in prior.values():
                if (z['site'],ids[z['noun']],z['role'])==(s,i,r):
                    need(z['joint']['decisions'][3]!=YES,'incompatible triple result')
    need(seen==set(product(runner.parent.SITES,range(20),range(2),('NP','PN'),(0,1))), 'missing triples')
    aggregates={}
    for method in ['joint','single']:
        aggregates[method]=dict(overall=summarize([x[method] for x in prior.values()]),
            watermelon=summarize([prior[k][method] for k in melons]),
            by_site={s:summarize([x[method] for x in prior.values() if x['site']==s])
                     for s in runner.parent.SITES})
    return dict(groups=dict(zip(map(str,BITS),GROUPS)),definitions='1/2/4/8 are bit flags. Decision and interval lists indexed from zero. A propagated interval need not be tight.',
                conclusions=aggregates, cases=prior, triad_exclusions_by_site={s:counts[s] for s in runner.parent.SITES},
                mask_provenance=dict(paths),matches=report['hypothesis_matches'],unknown=report['unresolved_watermelon'])


def registered_review():
    """Output consistency check for the original registered analysis only."""
    import p4447_guard_plan as runner
    from pathlib import Path
    read,sha=runner.read,runner.file_sha
    folder=runner.OUT/'audit'
    dest=runner.BASE/'p4449'/'registered-review.json'
    runner.check_write(dest,16*2**20)
    rule=read(runner.FROZEN)
    need(sha(runner.FROZEN)=='e3e4f5156a7b7b154bf39325d866e6f1d36afa1a3fa3dc1f7b0d004cd379be16'
         and runner.design()==rule,'frozen method changed')
    need((folder/'server-receipt.json').is_file(),'P4447 receipt not yet available')
    plan=read(folder/'protocol.json')
    linked=plan['analysis']['selection']['linked']
    need(plan==read(runner.PLAN)==runner.bound(rule,linked),'changed protocol')
    reg=read(folder/'registration.json')
    pf=read(folder/'preflight.json')
    need(reg['decision']=='analysis_only' and reg['source_run_id']==linked[0]['run']
         and pf['plan_sha256']==runner.digest(plan) and reg['preflight_id']==pf['preflight_id'],
         'unmatched registration')
    def verified(root,rid,plan_sha,manifest_sha,required):
        receipt=read(root/'server-receipt.json')
        runner.archive.receipt_ok(receipt,rid,plan_sha,manifest_sha)
        files={a['name']:a['sha256'] for a in receipt['artifacts'] if a['availability']=='uploaded'}
        need(all(name in files and sha(root/name)==files[name] for name in required),'changed artifacts')
        return receipt
    for root,link,names in [(runner.SOURCE,linked[0],['questions.json','local-fields.json']),
                             (runner.PARENT,linked[1],['questions.json','case_results.jsonl.gz','conclusion.json'])]:
        verified(root,link['run'],link['plan'],link['manifest'],names+['protocol.json'])
    state=read(folder/'submit-state.json')
    need(state['status']=='completed' and state['run_id']==reg['id'],'incomplete run')
    receipt=read(folder/'server-receipt.json')
    manifest=runner.digest(dict(status=state['status'],summary=state['summary'],artifacts=receipt['artifacts']))
    proof_files=[f'proof_{s}_{n}_{r}_pool.npz' for s,n,r in product(runner.parent.SITES,range(6),(0,1))]
    verified(folder,reg['id'],runner.digest(plan),manifest,
             ['questions.json','case_results.jsonl.gz','triads.jsonl.gz','conclusion.json','protocol.json',*proof_files])
    doc=dict(scope='Local consistency check of registered outputs. No new observations or scientific approval.',
             run_id=reg['id'],manifest=manifest,script=sha(Path(__file__)),
             result=verify_artifacts(folder,runner.PARENT,runner))
    if dest.exists():
        need(read(dest)==doc,'do not overwrite different review')
    else:
        runner.save(dest,doc)
    print(dest,sha(dest),flush=True)


if __name__=='__main__':
    registered_review()
