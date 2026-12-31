"""Exploratory replication of the two actual P4788 lexical rivalries. No filtering on the model answer."""
from p4789_results import *
def targets(tag):
    p,doc,tk,d,tr=fetch(tag);g=grid(records(tag));out=[];summary=[]
    labels=list(doc['labels']);S=tr['labels0'].astype(float)
    for a,b in [('flower','plant'),('furniture','data')]:
        for w in [a,b]:assert tk.encode(' '+w,add_special_tokens=False).ids==[doc['labels'][w]]
        m=S[:,labels.index(a)]-S[:,labels.index(b)]
        for (i,f),entries in g.items():
            if 'off'not in entries:continue
            y=entries['raw'];o=entries['off'];c=entries['active']
            def get(k):
                return float(m[entries[k]['case']])if k in entries else None
            raw=get('raw');ko=get('off');ctrl=get('active')
            out.append(dict(a=a,b=b,row=i,form=f,group=rows[i]['group'],reference=rows[i]['value'],name=rows[i]['name'],prompt=y['prompt'],
                         winner=y['top'],raw=raw,off=ko,control=ctrl,offTop=o['top'],controlTop=c['top'],fullHit=y['status']=='hit',
                         rawPair={y['top'].strip(),y['rival'].strip()}=={a,b},removed=raw-ko,controlRemoved=raw-ctrl,net=ctrl-ko,
                         self=get('self'),peer=get('peer'),wrong=get('wrong'),flip=get('flip')))
        for f in [0,1]:
            for s in ['target','background','otherTarget']:
                ix=[x for x in out if x['a']==a and x['form']==f and x['group']=='fresh'and (
                    x['reference']==a if s=='target'else x['reference']not in ('flower','furniture') if s=='background'else x['reference']in ('flower','furniture')and x['reference']!=a)]
                summary.append(dict(a=a,b=b,form=f,subset=s,n=len(ix),
                    pos=sum(x['removed']>0 for x in ix),aboveControl=sum(x['net']>0 for x in ix),
                    rawPair=sum(x['rawPair']for x in ix),
                    firstA=sum(x['winner'].strip()==a for x in ix),
                    actualSwitch=[x['row']for x in ix if x['winner'].strip()==a and x['offTop'].strip()==b],
                    **{k:float(np.median([x[k]for x in ix]))for k in ('removed','controlRemoved','net')}))
    save(atlas/(tag+'_targets.csv'),out);write(atlas/(tag+'_targets.json'),summary)
    for x in summary:
        if not x['form']or x['subset']=='target':print(tag,x['a'],x['form'],x['subset'],x['n'],x['pos'],x['aboveControl'],x['firstA'],x['rawPair'],x['actualSwitch'],*[round(x[k],3)for k in ['removed','controlRemoved','net']])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:targets(tag)
