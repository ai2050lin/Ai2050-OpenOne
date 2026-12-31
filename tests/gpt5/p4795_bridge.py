"""Actual paired readouts and Gate/Up histories. Conditional summaries only."""
from p4795_stats import *
def run():
    with (R/'case_results.jsonl').open(encoding='utf8')as f:
        rows=[json.loads(x)for x in f]
    d=read(R/'test.json');g=collections.defaultdict(dict);results=[];contrast=[]
    for x in rows:
        if x['stage']=='base' or not x['replay']:continue
        g[x['case']][x['arm']]=x
    for i,h in g.items():
        if 'foreign'not in h:continue
        m=lambda k:h[k]['margin']
        rec=h['natural'];t=h['foreign']
        dm=m('foreign')-m('natural')
        cut=m('foreignCut')-m('cut')
        ctrl=m('foreignMatch')-m('match')
        ratio=lambda k:len(d['spans'][h[k]['donorSeq']])
        keys=['natural','cut','match','foreign','foreignCut','foreignMatch','foreignZ','erase','eraseZ','wideBack','only','onlyCtrl','onlySwap','ctrlSwap','same','across']
        contrast.append(dict(case=i,seq=rec['seq'],name=rec['entity'],scope=rec['scope'],first=rec['first'],source=t['donor'],form=rec['form'],sameLength=ratio('natural')==ratio('foreign'),full=dm,cut=cut,ctrl=ctrl,headInteraction=cut-dm,matchedInteraction=ctrl-dm,net=cut-ctrl,
            **{'answer_'+k:h[k]['answer']for k in keys if k in h}))
    save(atlas/'matched.csv',contrast)
    rates=[]
    for scope in ['fruit','other','other4','diagnostic','parts']:
        x=[r for r in contrast if r['scope']==scope or scope=='other4' and r['scope']=='other' and g[r['case']]['natural']['color'] in ('red','orange','green','yellow')]
        for form in ['all','first','second','equalLength']:
            a=[r for r in x if form=='all'or form=='first'and r['first']or form=='second'and not r['first']or form=='equalLength'and r['sameLength']]
            if not a:continue
            vals=[g[r['case']]for r in a]
            def col(k):return np.array([r[k]for r in a])
            def wins(k):return int((col(k)>0).sum())
            obj=dict(scope=scope,form=form,n=len(a),negative=int((col('full')<0).sum()),attenuated=wins('headInteraction'),beat=wins('net'),
                **{k:float(col(k).mean())for k in ['full','cut','ctrl','headInteraction','matchedInteraction','net']})
            results.append(obj)
            for k in ['cut','match','headBack','foreign','foreignCut','foreignMatch','erase','eraseZ','only','onlyCtrl','wideBack','same','across','foreignZ','onlySwap','ctrlSwap']:
                y=[z[k]for z in vals if k in z]
                if not y:continue
                rates.append(dict(scope=scope,form=form,arm=k,n=len(y),**{j:float(np.median([v[j]for v in y])) for j in ['gateShift','upShift','zShift','marginChange']},
                       held=sum(v['category']=='held'for v in y),other=sum(v['category']=='other'for v in y),exact=sum(v['exact']for v in y)))
        print(results[-4]if len(results)>=4 else results[0])
    save(atlas/'bridge.csv',results);save(atlas/'response_shift.csv',rates)
    write(R/'bridge.json',dict(results=results,rates=rates))
if __name__=='__main__':run()
