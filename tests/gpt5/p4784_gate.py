"""Fixed behavioral gate. A discovery family cannot be made eligible by dropping its errors."""
from p4784_panel import *
import csv
def table(name,rows):
    with (release/name).open('w',newline='',encoding='utf8')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def original():
    for k,h in read(M/'done.json').items():assert sha(M/k)==h
    v=[np.load(M/f'part{n}.npz')for n in range(0,3200,384)]
    return {k:np.concatenate([p[k]for p in v])for k in v[0].files}
def gate():
    data=original();rows=read(R/'rows.json');tk=np.array(read(R/'llama.json')['cols'])[:,0]
    ans=np.array([words.index(r['answer'])for r in rows]);hit=data['ids'][:,0]==tk[ans]
    ok=hit[:3072].reshape(64,4,2,3,2);top=data['ids'][:3072,0].reshape(ok.shape)
    scores=[];panel=[];summary=[]
    ready=np.zeros((4,2,2),bool)
    for g in range(4):
      for md in [0,1]:
        ix=np.arange(16*g+md,16*g+16,2)
        for dual in [0,1]:
          for coded in [0,1]:
            sub=ok[ix,:,dual,coded:(3 if coded else 1)]
            target=ans[:3072].reshape(ok.shape)[ix,:,dual,coded:(3 if coded else 1)]
            pred=top[ix,:,dual,coded:(3 if coded else 1)]
            strict=int(sub.sum());n=sub.size;both=int(sub.all(-1).sum())
            pairs=n//2;maps=int(sub.all(-2).sum())if coded else None
            outside=int(((pred!=tk[target])&(pred!=tk[target^1])).sum())
            passed=bool(strict>.75*n and both>.5*pairs and (not coded or maps>.5*pairs)and outside<=.1*n)
            scores.append(dict(domain=topics[g*2],mode=md,dual=dual,code=coded,n=n,strict=strict,pairs=pairs,bothSpeakers=both,bothMaps=maps,outside=outside,passed=passed))
        ready[g,md,0]=all(v['passed']for v in scores[-4::2])
        ready[g,md,1]=all(v['passed']for v in scores[-4:])
    for i in range(64):
      for m in range(4):
        t=i*48+m*12
        direct=bool(ok[i,m,:,0].all());cod=bool(ok[i,m,:,1:].all())
        chosen=rows[t]['causal'];wordOK=bool(chosen and direct and ready[i//16,i%2,0])
        codeOK=bool(wordOK and cod and ready[i//16,i%2,1])
        panel.append(dict(slot=i,schedule=m,chosen=chosen,direct=direct,coded=cod,wordOK=wordOK,codeOK=codeOK))
        if wordOK:summary.append([t,t+1,t+6,t+7])
        if codeOK:summary.append([t+2,t+3,t+4,t+5,t+8,t+9,t+10,t+11])
    release.mkdir(exist_ok=True)
    table('eligibility.csv',scores);table('panel.csv',panel)
    selected=[v for k in (4,8)for r in summary if len(r)==k for v in r]
    print('eligible',ready.sum((0,1)),'cells 4/8',sum(len(v)==4 for v in summary),sum(len(v)==8 for v in summary),len(selected))
    return dict(rows=selected,blocks=summary,qual=scores,source=sha(M/'done.json'))
if __name__=='__main__':
    res=gate()
    if 'verify'in sys.argv:assert res==read(R/'selection.json')
    else:
        assert not(R/'selection.json').exists()
        write(R/'selection.json',res)
