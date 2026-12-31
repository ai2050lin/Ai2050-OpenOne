"""Audit actual per-piece name V and relative functions without treating the observed gradients as predictions."""
from p4796_stats import *
def load():
    rows=[json.loads(x)for x in (folder/'case_results.jsonl').read_text('utf8').splitlines()]
    ret=collections.defaultdict(dict)
    for x in rows:
        if 'case'in x:ret[x['case']][x['arm']]=x
    return ret
def analyze(stage='route'):
    g=load();d=read(R/'test.json')
    with np.load(R/stage/'trace.npz')as f:h={k:f[k]for k in f}
    origin=np.load(R/stage/'origin.npz');mask=origin['mask']
    pieces=np.zeros((len(mask),mask.shape[1],128),np.float32)
    pieces[mask]=origin['pieces'].sum(0)
    specs=[];summary=[];choices=[]
    for i,v in g.items():
        a=v['natural']
        if not a['valid']or not a['full']:continue
        sid=a['seq'];loc=d['refs'].index(sid);ix=d['spans'][sid]
        for k in ('natural','only'):
            z=v[k]['row'];sel=h['selection'][z];part=h['sharedV'][z]
            assert np.max(abs(sel@pieces[loc]-part))<.01
            for j,head in enumerate(d['route']['heads']):
                for t in ix:choices.append(dict(case=i,seq=sid,entity=a['root'],slot=a['slot'],form=a['form'],arm=k,head=head,pos=t,token=d['seq'][sid][t],prob=sel[j,t],vNorm=np.linalg.norm(pieces[loc,t]),readNorm=np.linalg.norm(part[j])))
        if a['slot']=='skin':
            other=g[i+1]['natural']
            if not other['valid']:continue
            sid2=other['seq'];loc2=d['refs'].index(sid2)
            assert ix==d['spans'][sid2] and d['seq'][sid][:ix[-1]+1]==d['seq'][sid2][:ix[-1]+1]
            e=abs(pieces[loc,ix]-pieces[loc2,ix]).max()
            for k in ('natural','only'):
                s1=h['selection'][v[k]['row']];s2=h['selection'][g[i+1][k]['row']]
                y1=h['sharedV'][v[k]['row']];y2=h['sharedV'][g[i+1][k]['row']]
                specs.append(dict(arm=k,case=i,seq=sid,root=a['root'],form=a['form'],distinct=a['target']!=other['target'],vDiff=e,attnChange=abs(s1-s2).sum(1).mean(),writeRatio=np.linalg.norm(y2-y1)/max(1e-9,np.linalg.norm(y1)),**{'dmH'+str(head):s2[j].sum()-s1[j].sum()for j,head in enumerate(d['route']['heads'])}))
    save(atlas/'sameprefix.csv',specs);save(atlas/'pieces.csv',choices)
    sources=list(csv.DictReader((atlas/'sources.csv').open(encoding='utf-8-sig')))
    for k in ('natural','only'):
        v=[x for x in specs if x['arm']==k]
        sel=[x for x in sources if x['arm']==k and g[int(x['case'])][k]['full']and g[int(x['case'])][k]['valid']]
        shares={col:float(np.mean([float(x[col])for x in sel]))for col in sel[0]if col.endswith('Share')}
        assert abs(sum(shares.values())-1)<.001
        summary.append(dict(arm=k,n=len(v),maxV=float(max(x['vDiff']for x in v)),meanMass=float(np.mean([x['attnChange']for x in v])),medianDelta=float(np.median([x['writeRatio']for x in v])),shares=shares))
    print(summary)
    write(folder/'readout.json',summary)
if __name__=='__main__':analyze(*sys.argv[1:])
