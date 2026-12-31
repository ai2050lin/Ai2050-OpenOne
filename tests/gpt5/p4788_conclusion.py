"""Summary and post hoc safeguards. No edits to the primary verdicts."""
from p4788_stats import *
def summarize(tag):
    p=R/tag;st=read(p/'stats.json');tr=read(p/'review.json')
    g=table(data(tag));a=st['all'];m=st['main'];q=st['qa']
    # Detect generated questions and blanks among the putatively clean references.
    flagged=[i for i in a['matched'] if any(re.search(r'\?|_{2,}',g[i][k]['text'])for k in ['natural','donor'])]
    cases=[i for i in a['matched'] if i not in flagged]
    h=read(atlas/(tag+'.json'))
    of=next(y for y in h['geometry']if y['lead']=='of'and y['subset']=='visible')
    leads={g[i][k]['tokens'][0]for i in test if rows[i]['task']==1 and all(g[i][v]['lead'].strip()=='of' and g[i][v]['trigger']==1 for v in ['natural','donor'])for k in ['natural','donor']}
    s=read(R/'bridge'/tag/'summary.json')
    print(tag,'primary',m['n'],m['b'],m['c'],m['p'],'aligned',a['n'],'questions',len(flagged),'exact of token',leads)
    print('by property',[(v['double'],v['n'])for v in st['by']])
    print('of',of['n'],[round(of['geometry'][k]['delta'],4) for k in ['afterLead0','afterLead8','afterLead14','candidate1','active1']])
    print('counts',[(k,x['count'],len(x['changed'])) for k,x in a['arms'].items()if k in ['open','content','both','energy','lateEnergy']])
    print('new matched',st['added']['n'],'qa',len(q['ok']),len(q['triggered']),len(q['exact']))
    return dict(tag=tag,phase=4788,n=st['n'],stop=st['stops'],primary={k:m[k]for k in ['total','double','n','b','c','p','power','passGate','ocAnswered']},
        aligned=a['n'],flagged=flagged,alignedNoQuestions=len(cases),alignedByAttr=[v['n']for v in st['by']],
        all={k:dict(labels=v['count'],textChanged=len(v['changed']),kept=v['kept'])for k,v in a['arms'].items()},
        naturalQA=dict(n=q['total'],ok=len(q['ok']),triggered=len(q['triggered']),exact=len(q['exact'])),
        eligibleRescue=st['rescue']['usable'],jointSwitch=st['rescue']['pool'],fullyAlignedDonors=len(st['rescue']['aligned']),
        afterOf=of,ofToken=sorted(leads),supplement=dict(peak=s['peak'],shared=s['shared'],audit=s['checks']))
if __name__=='__main__':
    common=read(R/'common.json')
    doc=dict(phase=4788,offline=True,mainScope='direct object knowledge only',models=[summarize(tag)for tag in MODELS],
      primaryRule='per object first row; both forms complete and aligned before intervention; unique alternative, C vs active C; >=5pp, power >=.8 and two-sided adjusted p<.05',
      common=common,limits=['Restricted label inventory, truncation, unintended interrogative continuations, polysemy.',
        'Reference token logits are diagnostics. A dictionary miss is not an error. Post hoc bridge uses fixed of and one decision only.'])
    print('common',len(common),count(rows[i]['task']for i in common))
    write(R/'conclusion.json',doc)
