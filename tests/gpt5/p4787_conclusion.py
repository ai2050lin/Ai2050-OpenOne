"""Roll up predeclared endpoints and exploratory timing. See README for case adjudication."""
from p4787_stats import *
result=dict(phase=4787,scope='direct object knowledge, ordinary English prompts, offline, fixed weights',protocol=sha(R/'seal.json'),repair=sha(R/'repair.json'),
    test=289,objects=len(primary),fit=112,alias=25,common=read(R/'common.json')['eligible'],models={})
for tag in MODELS:
    p=R/tag;s=read(p/'stats.json');u=s['primary'];v=s['all'];w=read(p/'review.json');t=read(p/'timing.json')[-1]
    e=read(p/'reentry.json')['off'];g=read(atlas/(tag+'.json'))
    result['models'][tag]=dict(sha=g['raw'],run=g['run'],n=s['n'],stops=s['stop'],qualified=v['q'],by=[y['q']for y in s['by']],
        matched={k:len(y)for k,y in s['pairs'].items()},primary=dict(n=u['q'],off=u['arms']['off'],equal=u['arms']['equal'],b=u['b'],c=u['c'],p=u['p'],
          adjustedP=min(1.,3*u['p']),power=u['power'],passed=u['passed'],bothScored=w['primary']['fullyScored']),
        cellsPass=[y['passed']for y in s['by']],allOff=v['arms']['off'],allEqual=v['arms']['equal'],changed=v['change']['off'],
        loss=v['wrong']['off'],fullTargetRestored=v['restored'],donors=w['donor'],firstMatch=[t[k]['n']for k in ['at0','at1','later']],
        postponed=e['delayed'],timingIfRetained=e['timing'],expressionRestored=e['restoredText'],mechanism='candidate only, not a knowledge storage site')
result['allPassCount']=sum(int(x['primary']['passed'])for x in result['models'].values())
result['limitations']=['Only first two generation decisions manipulated. Donors aligned by step, not by semantic slot.',
 'Non-unique, missing or truncated terms unresolved. The working vocabulary can misclassify object uses and broader categories.',
 'Study tests fixed groups, not single neuron or long-term necessity. No logic tasks, no persistent changes.']
write(R/'conclusion.json',result)
print('common',len(result['common']),collections.Counter(rows[i]['task'] for i in result['common']))
for tag,m in result['models'].items():
    print(tag,m['primary'],m['timingIfRetained'])
