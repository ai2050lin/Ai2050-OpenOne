"""Candidate roster only. No new confirmatory population or intervention."""
from p4555_base import *
from robust_p4555 import AUDIT
def run(d,store):
    a=read(D/'balanced/local/input.json')['items'];n=len(a)
    f=field('dose');sim=f['sim'][-n:];score=f['score'][-n:,...,:11].astype(float)
    gap=center(score[:,:,:,0]-score[:,:,:,1]).mean(1)
    loss=sq(gap-gap[:,:,:1]);rows=[];stable=[]
    for record in table('robust','plants'):
        key=record['code'];adj=[(i,v['code'].index(key))for i,v in enumerate(a)if key in v['code']]
        p=[j for j,h in adj];j,h=adj[0];gold=a[j]['gold'][h]
        require(len(adj)==int(record['opponents'])and all(a[t]['gold'][k]==gold and a[t]['names'][k]==a[j]['names'][h] for t,k in adj),'id')
        if len(p)<3:continue
        q=sim[p,3:,:];selected=bool((q>0).all());top=classify(score[j,:,:,h,0])
        require(selected==all(record[s]=='1'for s in ['hs12','hs16','hs20']),'eligibility')
        row=dict(code=key,scientific=a[j]['names'][h][0],common=a[j]['names'][h][1],family=a[j]['family'],genus=a[j]['genus'],
            opponents=len(p),subjects=[a[t]['code'][1-k]for t,k in adj],pairs=p,stable=int(selected),
            minEmb=float(sim[p,0].min()),minCos=float(q.min()),maxCos=float(q.max()),gold=gold,top=top.tolist(),hit=int((top==gold).sum()))
        for l,arm in [('quarter',4),('unit',6)]:
            y=loss[p];w=score49(y[...,arm+1]-y[...,arm])
            row.update({l+'W':float(w.mean()),l+'Better':float((y[...,arm]<y[...,1]).mean()),l+'All':int((w==1).all()and (y[...,arm]<y[...,1]).all())})
        rows.append(row)
        if selected:stable.append(row)
    for name,v in [('eligible',rows),('candidates',stable)]:
        check41(d,name+'.csv',v,store)
        print(name,len(v),len(set(x['genus']for x in v)),Counter(x['hit']for x in v),sum(x['quarterAll']for x in v),sum(x['unitAll']for x in v))
if __name__=='__main__':
    require(sha(D/'final.json')==AUDIT,'parent')
    p=protocol('candidates',dict(SPEC,main=AUDIT,extra="Post hoc discovery for next phase. At least three opponents, normalized name contrast cosine positive in every available pair and both prefix frames for hs12/16/20. No answer label in nomination. Report natural four cues and whether both variant receivers beat cut and reversed across every opponent, prefix averaged. This is not many-way identification. Pair outcomes shared by two endpoints."),[],['balanced','dose','robust'])
    for name in ['candidates_p4555.py','robust_p4555.py']:p['code'][name]=sha(HERE/name)
    calc(p,run)
