"""Controlled natural behavior ledger, endpoint specificity and full row indexing."""
from p4715_behavior import *
import json
def summarize(tag):
    base=verify15('cal',tag)
    v=dict(np.load(base/'natural.npz'))
    d=read(R/(tag+'.json'));g=read(R/'groups.json')
    target=np.array([r['target']for r in d['main'][N*8:N*16]]).reshape(N,8)
    single=v['single'][N:].argmax(-1)
    a=single[np.arange(N)[:,None],target,0];b=single[np.arange(N)[:,None],1-target,0]
    stable=(single[:,:,0]==single[:,:,1]).all(1);diff=stable&(a[:,0]!=b[:,0])
    name,ordname=v['name'][N:].argmax(-1).transpose(2,0,1)==target
    direct,ordinal=v['controls'][N:].argmax(-1).transpose(2,0,1)
    color=v['label'][N:2*N].argmax(-1)
    ID=name.all(1);OD=ordname.all(1);D=(direct==a).all(1)
    bothIdentity=ID&OD
    L=((color==a).sum(1)>(color==b).sum(1))
    O=((ordinal==a).sum(1)>(ordinal==b).sum(1))
    z={'funnel':{},'position':{}}
    for key,sel in [('different',diff),('direct',D&diff),('letter',D&diff&ID),('both',D&diff&bothIdentity),('strict',D&diff&bothIdentity&L&O),
                    ('letterOnlyGate',D&diff&ID&L),('ordinalOnlyGate',D&diff&OD&O),('perfectJoint',diff&D&bothIdentity&(color==a).all(1)&(ordinal==a).all(1))]:
        z['funnel'][key]=int(sel.sum())
    assert z['funnel']['strict']==read(R/f'{tag}_behavior.json')['test']['strict']
    for j,(k,u)in enumerate([('letter',color),('ordinal',ordinal)]):
        w=name if j==0 else ordname
        v0=(u==a).astype(float)
        z['position'][k]={}
        for h,columns in {'first':[0,3,4,7],'second':[1,2,5,6],'Afirst':[0,1,4,5],'Bfirst':[2,3,6,7]}.items():
            z['position'][k][h]=dict(identity=mean(w[diff][:,columns]),color=mean(v0[diff][:,columns]))
        z['position'][k]['nameVsDirect']=mean((v0-(direct==a))[diff])
        z['position'][k]['wrongNameRightColor']=int(((~w)&(u==a))[diff].sum())
    z['pairedNameAdv']=mean((name.astype(float)-ordname)[diff])
    z['pairedColorAdv']=mean(((color==a).astype(float)-(ordinal==a))[diff])
    z['samePairCount']=int((stable&~diff).sum())
    z['sameBoth']=int(((color==a).all(1)&(ordinal==a).all(1)&stable&~diff).sum())
    print(tag,z['funnel'],np.round(z['pairedNameAdv'],3),np.round(z['pairedColorAdv'],3))
    write(R/f'{tag}_funnel.json',z)
    qualified=set(np.flatnonzero(diff&D&bothIdentity&L&O))
    with (R/(tag+'_cases.jsonl')).open('w',encoding='utf8')as fp:
        for h,r in enumerate(d['main'][:16*N]):
            j,i=divmod(h,8)
            row=dict(main=h,model=tag,pair=j,names=g[j],train=j<N,condition=i,order=r['rev'],swap=r['swap'],target=r['target'],
                 text=r['text'],ids=r['ids'],label=v['label'][j,i].tolist(),
                 contrasts=[x['text']for x in d['ctrl'][4*h:4*h+4]],direct=v['controls'][j,i,0].tolist(),
                 ordinal=v['controls'][j,i,1].tolist(),name=v['name'][j,i].tolist(),
                 single=v['single'][j].argmax(-1).tolist(),strict=bool(j>=N and j-N in qualified),
                 armIndex=[j%N,r['rev']]if not r['swap'] else None)
            fp.write(json.dumps(row)+'\n')
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:summarize(tag)
