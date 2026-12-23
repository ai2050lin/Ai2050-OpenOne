"""P4559 frozen re-questioning of prior successes. No outcome from the new frames used."""
from p4559_base import *
from p4540_base import meta
from p4558_materials import old53
from tokenizers import Tokenizer
PREFIX=['This entry in a botanical field guide focuses on the '+word+' of the following plant.\nSpecies\n' for word in ('flowers','leaves')]
PAST={'pairs':'c6d0cfe99b81f1d717312d49f69451db3a58d78f664f0229f59ffa43a063eed1','behavior':'d21301d554b04ae8f35a6a9bb355eccb85f5b0b6fbcfc18dae7f5da2347fd16b'}
def roster():
    p,q,m=meta()
    require(p['snapshot']==read(D/'middle/offline_plan.json')['snapshot'],'model')
    for k,h in PAST.items():require(sha(BASE/'p4534'/k/'local/panel.npz')==h,k)
    s=np.load(BASE/'p4534/behavior/local/panel.npz')['obs']
    keep=(classify(s[...,:11])==m['gold'][:,None,None]).all((1,2))
    bank,hist=old53();f=p58.field('names','scores')
    a=f['prior']&f['all6'][:,0]
    keyed={}
    for i in np.flatnonzero(keep):
        c=q[int(m['U'][i,0,0])]['code']
        require(c not in keyed and not m['cue'][i],'old')
        keyed[c]=dict(code=c,genus=str(m['gen'][i]),family=str(m['family'][i]),gold=int(m['gold'][i]),
            names=m['names'][i].tolist(),source=int(i),third=False)
    for j in np.flatnonzero(a):
        v=bank[j];c=v['code']
        r=keyed.setdefault(c,dict(code=c,genus=v['genus'],family=v['family'],gold=v['gold'],names=v['names'][::2],source=-1))
        require(r['names']==v['names'][::2]and all(v[k]==r[k]for k in ['gold','genus','family']),'owner')
        r['third']=True;r['names'].append(v['names'][1]);r['bank']=int(j)
    require((int(keep.sum()),int(a.sum()),len(keyed))==(334,63,359),'select')
    subjects=list(keyed.values())
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    ids=lambda x:tok.encode(x,add_special_tokens=False).ids
    rows=[];post=doc()['post']
    for i,r in enumerate(subjects):
        r['start']=len(rows)
        for j,name in enumerate(r['names']):
            h=ids(name);u=18+len(h)
            for f,pre in enumerate(PREFIX):
                z=ids(pre+name+post)
                require(len(ids(pre))==18 and z==ids(pre)+h+ids(post)and 19<=u<=34 and len(z)==u+7,'span')
                rows.append(dict(ids=z,pos=[0,0,0,0,18,u-1,u,u+6],owner=i,form=j,frame=f))
    for h,r in enumerate(rows):
        i,j,f=r['owner'],r['form'],r['frame'];s=subjects[i]
        donorform=1 if j==0 else 0
        own=s['start']+2*donorform+f
        options=[b['start']+2*donorform+f for b in subjects if b['genus']==s['genus']and b['code']!=s['code']and b['gold']==s['gold']]
        alt=min(options,key=lambda ix:(abs(len(rows[own]['ids'])-len(rows[ix]['ids'])),(ix-h)%len(rows))) if options else own
        require(rows[own]['form']!=j and rows[own]['owner']==i and rows[alt]['form']==donorform,'alias')
        r.update(alias=own,sham=alt,eligible=bool(options),equal=alt!=own and len(rows[own]['ids'])==len(rows[alt]['ids']))
    return dict(subjects=subjects,rows=rows,prefix=PREFIX,post=post)
def run(d,store):
    x=roster()
    if store:save(d/'bank.json',x)
    else:require(read(d/'bank.json')==x,'panel')
    print(len(x['rows']),Counter((r['eligible'],r['equal'])for r in x['rows']))
if __name__=='__main__':
    calc(protocol('roster',dict(SPEC,scope='Exposed P4534 334 old 4/4 and P4558 63 old 12/12 positives only. New focus pair. Selection-biased. Source histories overlap in 38. No held or external test.',sources=PAST,prefix=PREFIX),['roster'],['middle']),run)
