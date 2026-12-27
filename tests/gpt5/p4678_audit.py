"""Independent endpoint checks and simple local-context baseline on ordered slots."""
from p4678_panel import *


def audit(tag):
    d=B/tag[0]
    counts={}
    for stage in ['train','test']:
        rows=read(B/f'{tag}_{stage}.json')
        n=768 if stage=='train' else 1280
        # Train uses outside/inside and "the" in both slots. Infer rule from text, no use of model.
        stats=[0,0,0,0]
        patterns=set()
        for r in rows[:n]:
            if r['frame']<2:continue
            tail=r['text'].splitlines()[-1].lower().replace(',','').replace('?','').split()
            terms=['outside','inside'] if stage=='train' else ['exterior','interior']
            positions=[i for i,x in enumerate(tail) if x in terms]
            parts=[tail[i] for i in positions]
            focus=[i for i in positions if tail[i-2]=='is']
            assert len(focus)==1
            stats[0]+=1
            for j,op in enumerate([parts[0],parts[-1],tail[focus[0]]]):
                stats[j+1]+=int(op==terms[r['inner']])
            patterns.add(' '.join(tail))
        counts[stage]=[len(patterns),*stats]
    a=np.load(d/'arms.npz')
    m=read(B/f'{tag}_metrics.json')
    z=np.load(d/'scores.npy')[:1280]
    assert np.isfinite(z).all()
    assert sha(d/'pred.npz')==read(d/'forecast.json')['digest']
    # Independent scalar tally using text IDs, without bootstrap code.
    obj=read(B/'panel.json')['test']
    pred=np.load(d/'pred.npz')['joint14'][:,0]
    tally=np.zeros(7,int)
    for i,r in enumerate(rows[:1280]):
        if r['frame']<2:continue
        item=obj[r['i']//2]
        target=item['outer' if r['inner'] else 'inner']
        want=item['inner' if r['inner'] else 'outer']
        right=z[i].argmax()==want
        ans=a['111' if pred[i]>=0 else 'minus'][i].argmax()
        tally[0]+=int((pred[i]>0)==(not r['inner']))
        if target!=want:
            tally[1:4]+=[z[i].argmax()==target,a['predict'][i].argmax()==target,ans==target]
        elif right:
            tally[4:]+=[1,a['predict'][i].argmax()!=want,ans!=want]
    v=m['interventions']['both']['predict']
    f=read(B/f'{tag}_dose.json')['joint14']
    assert tally.tolist()==[f['sign'],m['both']['baseline'],v['flips'],f['hits'],v['same_base'],v['same_damage'],f['same_hurt']]
    shard=read((Q if tag=='qwen' else G)/'config.json')
    assert shard['model_type'] in ('qwen3','glm')
    print(tag,counts,tally,shard['architectures'])
    return dict(order=['patterns','rows','first_slot','last_slot','two_back_is'],counts=counts,model=shard['architectures'],tally=tally.tolist())


if __name__=='__main__':
    write(B/'audit.json',{tag:audit(tag) for tag in models})
