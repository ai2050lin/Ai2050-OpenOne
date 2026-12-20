"""P4456 local, offline verification. Re-count first-token losses without the model scorer."""
import csv
from types import SimpleNamespace
from collections import Counter
import p4456_run as host
import p4456_birds as birds
from p4456_basis import (ROOT, D, read, need, np, prev, src, check_write, file_sha, freeze, Path)


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def audit_answers(folder,arms,mode,report):
    data=rows(folder/'cases.csv')
    fields=folder if mode=='food' else folder/'test'
    q=read(fields/'questions.json')
    tokens={t:col for col,idx in zip(q['design']['colors'],q['design']['choices'],strict=True) for t in idx}
    white=[j for j,k in enumerate(tokens) if tokens[k]=='white']
    other=[j for j,k in enumerate(tokens) if tokens[k]!='white']
    for a,b in zip(data,q['cases'],strict=True):
        need(a['case_id']==b['case_id'] and a['noun']==b['noun'],'identity')
        if mode=='bird':need(a['gold']==q['design']['colors'][b['gold']],'truth')
    summary=[]
    for arm in arms:
        old=arm=='off' and mode=='food'
        srcpath=prev.D/'evaluation' if old else fields
        with np.load(srcpath/(arm+'.npz')) as ar:
            raw=ar['raw'].astype(float)
            margins=raw[:,white].max(1)-raw[:,other].max(1)
            for row,s,m in zip(data,ar['scores'],margins,strict=True):
                answer='tie' if s[13]==s[14] else tokens.get(int(s[11]),'noncolour')
                if old:
                    need(m-float(row['base_M'])==float(row['off_M_change']),'old margin')
                    row['off_answer']=answer
                    row['off_M']=str(m)
                need(row[arm+'_answer']==answer and m==float(row[arm+'_M']),'first token or margin')
        for form in ('0','1','-1'):
            group=[r for r in data if form=='-1' or r['form']==form]
            eligible=[r for r in group if r['base_answer'] in tokens.values()
                      and (mode=='food' or r['gold']==r['base_answer'])]
            count=Counter('white' if r['base_answer']=='white' else 'other' for r in eligible)
            changed=Counter('white' if r['base_answer']=='white' else 'other' for r in eligible
                            if r[arm+'_answer']!=r['base_answer'])
            gained=sum(r['gold']==r[arm+'_answer'] and r['gold']!=r['base_answer'] for r in group) if mode=='bird' else ''
            if not old and form in report['frames']:
                rec=report['frames'][form]['arms'][arm]
                need(sum(changed.values())==rec['lost'],'total losses')
                if mode=='food':need(rec['white_lost']==changed['white'],'white loss')
                else:
                    need(gained==rec['gains'] and rec['hits']==len(eligible)-rec['lost']+gained,'gain')
                    for key in ['white','other']:
                        need((count[key],changed[key])==(rec[key]['rows'],rec[key]['lost']),'denominators')
            summary.append(dict(panel=mode,eligible='original_colour' if mode=='food' else 'reference_correct',
                frame=form,arm=arm,white=count['white'],white_lost=changed['white'],
                other=count['other'],other_lost=changed['other'],corrected=gained))
    return data,summary


def breakdown(data):
    # Descriptive denominator checks only. Do not change any predeclared gate.
    paired=[]
    for i in range(0,len(data),2):
        a,b=sorted(data[i:i+2],key=lambda r:r['gold']!='white')
        need(a['gold']=='white' and b['gold']!='white' and
             all(a[k]==b[k] for k in ('noun','form','order')),'paired labels')
        if all(r['gold']==r['base_answer'] for r in [a,b]):
            paired.append(dict(white=a['case_id'],other=b['case_id'],name=a['noun'],
                       white_lost=int(a['gold']!=a['off_answer']),other_lost=int(b['gold']!=b['off_answer'])))
    src.write_csv(ROOT/'jointly_correct.csv',paired)
    errors=[x for x in data if x['base_answer']=='white' and x['gold']!='white']
    return dict(original_correct_by_colour=dict(Counter(x['gold'] for x in data if x['base_answer']==x['gold'])),
        wrong_white=len(errors),wrong_white_changed=sum(x['off_answer']!='white' for x in errors),
        wrong_white_fixed=sum(x['off_answer']==x['gold'] for x in errors),
        both_correct=len(paired),both_species=len(set(x['name'] for x in paired)),
        white_lost=sum(x['white_lost'] for x in paired),other_lost=sum(x['other_lost'] for x in paired))


def main():
    check_write(ROOT,6*2**30)
    args=SimpleNamespace(action='verify')
    host.main(args)
    birds.main(args)
    food=read(D/'conclusion.json')
    bird=read(birds.D/'conclusion.json')
    a,f=audit_answers(D,[*host.ARMS,'off'],'food',food)
    b,g=audit_answers(birds.D,birds.ARMS,'bird',bird)
    src.write_csv(ROOT/'comparison.csv',f+g)
    details=breakdown(b)
    for r in rows(D/'pairs.csv'):
        i,j=[next(t for t in a if t['case_id']==r[key]) for key in ['first','second']]
        need(i['base_answer']==j['base_answer']=='white' and abs(float(i['base_M'])-float(j['base_M']))<=.5,'match')
        def gap(k):return float(i[k])-float(j[k])
        need(gap('base_u')-gap('positive_u')==float(r['actual_delta_u']) and
             gap('off_M')-gap('base_M')==float(r['actual_delta_M']),'pair effect')
    for part in ('pilot','test'):
        folder=birds.D/part
        with np.load(folder/'base.npz') as base,np.load(folder/'sham.npz') as sham:
            need(all(np.array_equal(sham[k],base[k]) for k in base.files),'bird sham')
            states=np.concatenate([np.load(folder/f'states_{j:02d}.npz')['states'][:,:,-1] for j in (32,40)])
            need(np.array_equal(states[3:],base['states']),'bird late states')
    receipts=[]
    for folder in [ROOT,birds.ROOT]:
        pf=read(folder/'preflight.json')
        idx=read(folder/'local/index.json')
        receipts.append(dict(panel=folder.name,receipt=pf['preflight_id'],plan=pf['plan_sha256'],
            receipt_sha=file_sha(folder/'preflight.json'),index_sha=file_sha(folder/'local/index.json'),
            start=idx['start'],end=idx['end'],files=len(idx['files']),state=idx['state'],run_id=idx['run_id']))
    proof=dict(phase=4456,same_machine=True,archived=False,runs=receipts,food_strict=food['passed'],
        matched_u=food['white_pairs'],matched_M=food['white_9998'],bird={k:bird[k] for k in
        ['white_effect','selective','group','mediated']},denominator_audit=details,
        summary=file_sha(ROOT/'comparison.csv'),pairs=file_sha(ROOT/'jointly_correct.csv'),
        script=file_sha(Path(__file__).resolve()),references=file_sha(birds.REF))
    freeze(ROOT/'verification.json',proof)
    print(details)
    print(file_sha(ROOT/'verification.json'),sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file()))


if __name__=='__main__':main()
