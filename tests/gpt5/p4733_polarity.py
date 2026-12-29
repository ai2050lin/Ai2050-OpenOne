"""Exploratory signed response test, using the previous phase's fixed column minima."""
from p4733_score import *
def signed(tag):
    p=prev/f'{tag}_units.csv'
    assert sha(p)==read(prev/'final.json')['sha256'][str(p.relative_to(ROOT))]
    units=list(csv.DictReader(p.open(encoding='utf8')))[:3]
    d=R/tag;u=np.load(d/'routes.npz');f=np.load(d/'forecast.npz')
    t=np.load(d/'scores.npz')['logits'].astype(float)
    z=u['prod'][0,:,:3];gu=u['gu'][0]
    assert [int(x['unit'])for x in units]==u['ix'][:3].tolist()
    rows=read(R/f'{tag}.json')['rows']
    out=dict(source=sha(p),units=units)
    for key,sl in [('plant',slice(0,800)),('food',slice(800,1056)),('anchor',slice(1056,1060))]:
        records=[]
        for j,unit in enumerate(units):
            target=vocab.index(unit['min_column'])
            x=t[1<<j,sl]-t[0,sl]
            y=x[:,target]-np.delete(x,target,1).mean(1)
            v=z[sl,j];g=gu[sl,j];up=gu[sl,3+j]
            records.append(dict(target=unit['min_column'],n=len(y),down=int((y<0).sum()),mean=float(y.mean()),gate_positive=int((g>0).sum()),up_agree=int((up*y>0).sum()),z_agree=int((v*y>0).sum()),r=float(np.corrcoef(v,y)[0,1]),pred={k:int((y*f[k][sl,j]>0).sum()) for k in ('mean','h0','h8','h14')},median_ratio=float(np.median(y/v))))
        out[key]=records
    write(R/f'{tag}_polarity.json',out)
    print(tag,[(k,[(v['target'],v['gate_positive'],v['z_agree'],v['down'],list(v['pred'].values()))for v in out[k]]) for k in ('plant','food')])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:signed(tag)
