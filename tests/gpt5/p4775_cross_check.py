"""Independently match registered donors, held accuracy, and changes to the two selected topics."""
from p4775_stats import *
def check():
    z=read(R/'cross_conclusion.json')
    r=[json.loads(x)for x in (R/'cross_case_results.jsonl').read_text('utf8').splitlines()]
    assert len(r)==1152
    seen=set()
    for start in range(0,1152,288):
        p=np.load(R/f'cross/part{start}.npz')
        w=p['ids'][:,:,0];q=p['option']
        for i,v in enumerate(r[start:start+288]):
            assert v['winners']==w[i].tolist()and v['row']==start+i
            seen.add(v['text'])
            assert r[v['otherForm']]['answer']==v['answer']==r[v['otherPair']]['answer']
            assert r[v['otherForm']]['slot']==v['slot']!=r[v['otherPair']]['slot']
            alt=3 if v['family']=='country'else 4
            sign=1 if v['answer']=='music'else -1
            assert np.max(abs(sign*(q[i,:,2]-q[i,:,alt])-v['margins']))<1.e-5
    assert len(seen)==1152
    for f,part in z['results'].items():
        for form,c in part.items():
            vals=[x for x in r if x['family']==f and x['mode']==form]
            for k,name in enumerate(z['arms']):
                h=c['all'][name]
                assert h['hit']==sum(v['winners'][k]==tokens[words.index(v['answer'])]for v in vals)
                assert h['saved']-h['lost']==sum(int(v['winners'][0]==v['winners'][k])-int(v['winners'][0]==v['winners'][1]) for v in vals)
    print('cross checked',len(seen),'inputs',z['drift'])
if __name__=='__main__':check()
