"""Read-back from raw outputs and independent group masks. No original weights modified."""
from p4786_stats import *
def audit(tag):
    p,doc,raw,top,ok,q,L=check(tag);token=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    data=[json.loads(x)for x in (p/'cases.jsonl').read_text('utf8').splitlines()]
    assert len(data)==n
    for i,r in enumerate(rows):
        assert doc['rows'][i]['ids']==token.encode(r['text']).ids
        assert r['id']==i and rows[i^1]['name']==r['name'] and rows[i^1]['task']==r['task']
        for k in ['alias','same','different']:
            if r[k]<0: continue
            v=rows[r[k]]
            assert v['task']==r['task'] and v['f']!=r['f']
            assert (v['sid']==r['sid'])==(k=='alias')
            assert (v['answers']==r['answers'])==(k!='different')
        for j,a in enumerate(data[i]['arms']):
            assert a['hit']==ok[j,i] and abs(a['lp']-(a['logit']-a['logZ']))<.0001
            assert a['winner']==token.decode([int(top[j,i])],skip_special_tokens=False)
    u=np.load(p/'groups.npz')
    assert np.array_equal(u['fit'],(col('split')=='fit')&~second)
    f=u['scores'];score=f/np.sqrt(np.mean(f*f,1,keepdims=True));shared=np.argsort(-score.min(0))[:24]
    assert set(shared)==set(u['shared'])
    score[:,shared]=-1
    for a in range(3):
        assert set(np.argsort(-score[a])[:24])==set(u['groups'][a])
        assert not set(u['control'][a])&(set(u['groups'].flatten())|set(shared))
    doses=np.load(p/'dose.npz')['norm']
    eq=float(np.max(abs(doses[5]-doses[task+1,idx])/(1+doses[5])))
    assert eq<1e-4
    assert np.array_equal(top[0],top[-1])
    used=np.load(p/'units.npz')
    assert np.max(abs(used['z']-used['clean'].prod(0)))<.03
    extra=[]
    for a,rec in enumerate(read(p/'stats.json')['summary'][:3]):
        inds=[i for i in range(1,n,2)if rows[i]['split']=='new'and rows[i]['task']==a and data[i]['both']]
        assert len(inds)==rec['qualified']
        effect=mean([data[i]['arms'][5]['lp']-data[i]['arms'][1+a]['lp']for i in inds])
        assert abs(effect-rec['net'])<1e-6
        v=idx[novel&second&q&(task==a)]
        active=v[~ok[a+1,v]]
        exact=[int(i)for i in active if data[i]['arms'][a+1]['winner'].strip().lower()==data[i]['arms'][0]['winner'].strip().lower()]
        extra.append(dict(affected=active.tolist(),whitespaceOrCase=exact,sharedLoss=int((~ok[10,v]).sum())))
    return dict(rows=n,rawArms=n*len(arms),validArms=sum(a['available']for d in data for a in d['arms']),replay=read(p/'audit.json')['peak'],equalError=eq,diagnostic=extra)
if __name__=='__main__':
    for seal in ['seal.json','continuation.json']:
        for f,h in read(R/seal).items():assert sha(ROOT/f)==h
    results={}
    for tag in MODELS:
        results[tag]=audit(tag);print(tag,results[tag],flush=True)
    write(R/'audit.json',results)
