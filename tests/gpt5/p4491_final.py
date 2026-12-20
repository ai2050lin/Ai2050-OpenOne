"""Recompute corrected paired errors and verify semantic arm indices for every row."""
from p4491_base import *
import p4491_matched as m,p4491_verify as v,p4473_verify as audit
def main():
    disk(BASE);m.prior()
    prev=read(BASE/'audit.json')
    need(file_sha(HERE/'p4491_verify.py')==prev['script'],'prior audit')
    for mod in (v.joint,v.rounding,v.factor,v.transfer):
        ix=prev['stages'][mod.ROOT.name]
        need(ix==audit.stage(mod),'changed '+mod.ROOT.name)
    stage=audit.stage(m)
    _,q,s=m.design()
    need(s==read(m.D/'selection.json'),'options')
    report,tab,summary=m.score(q,s,False)
    need(report==read(m.D/'conclusion.json') and tab==lines(m.D),'corrected')
    src.write_csv(m.D/'cases.csv',tab);src.write_csv(m.D/'pairs.csv',summary)
    indices=np.load(m.D/'donors.npy')
    rows=q['cases'][DEV:]
    n=0
    for j,r in enumerate(rows):
        a,b0,c=[rows[k] for k in indices[j]]
        need(r['taxon']==a['taxon']!=b0['taxon']==c['taxon'] and
             a['name']==c['name']!=r['name']==b0['name'] and
             r['genus']==c['genus'] and r['field']==a['field']==c['field']==b0['field'] and
             r['noun']==tab[j]['name'] and a['noun']==tab[j]['alias'] and c['noun']==tab[j]['rival'],'name')
        n+=1
    raw=np.load(v.factor.D/'scores.npz');fore=np.load(v.transfer.D/'forecasts.npz')
    k=0
    for mode in raw.files:
        y=v.col(raw[mode])
        def diff(arm):return y[:,v.factor.idx(arm)]-y[:,2]
        left,right=diff('otherN'),diff('aliasN')
        advantage=((left+right)*(left-right)).sum(1)
        v.near(advantage,[r[mode] for r in tab])
        for i,frame in enumerate(FRAMES):
            sl=slice(i*680,(i+1)*680)
            z=report[frame][mode]
            for key,x in fore.items():
                ties=(abs(advantage[sl])<1e-12)|(abs(x[sl])<1e-12)
                votes=np.where(ties,.5,(advantage[sl]*x[sl]>0).astype(float))
                v.near(votes.mean(),z['scores'][key][0]);k+=1
            for metric,fn in [('record',lambda x:x),('interaction',v.I)]:
                values=read(v.factor.D/'conclusion.json')[frame][mode]
                for arm in ['aliasN','otherN','neighborN']:
                    v.near(v.rr(fn(y[sl,1]-y[sl,2]),fn(y[sl,1]-y[sl,v.factor.idx(arm)])),values[arm][metric][0])
    obj=dict(stages=dict(**prev['stages'],matched=stage),source=m.AUD,scope=prev['scope'],
        counts=dict(**prev['counts'],matched=k,donors=n),bytes=prev['bytes']+stage['bytes'],
        superseded='Use matched instead of transfer. factor/neighborN is same form, otherN matched alternate form.',
        script=file_sha(HERE/'p4491_final.py'))
    dest=BASE/'complete.json'
    if not dest.exists():save(dest,obj)
    need(read(dest)==obj,'final')
    print(parent.now(),obj['counts'],obj['bytes'],file_sha(dest))
if __name__=='__main__':main()
