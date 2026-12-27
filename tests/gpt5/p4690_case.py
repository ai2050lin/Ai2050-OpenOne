"""One fixed shellfish example; the intervention also uses the new wording."""
from p4690_objects import *
def sample(tag):
    pred,cat,y,ref,z=predictions(tag)
    rows=read(B/f'{tag}_test.json')
    example=60
    j=364
    assert rows[j]['obj']=='fresh clam'
    a=pred[14]['joint'][example,:,0]
    result=dict(original=rows[360],changed=rows[j],classes=list(groups),scores={})
    for key,v in [('start',y[example,0,0]),('end',y[example,2,0]),('initialEstimate',a[0]),
                  ('incrementEstimate',a[2]),('endEstimate',a[0]+a[2])]:
        result['scores'][key]=v.tolist()
        print(tag,key,' '.join(f'{colors[i]}={v[i]:.4f}'for i in v.argsort()[-3:][::-1]))
    result['raw']=[z['base'][i].tolist()for i in [360,364]]
    direction=unit((ref-ref.mean(0))[5,2,0])
    result['axis']=direction.tolist()
    result['drops']={}
    for arm,v in z.items():
        result['drops'][arm]=float((y[example,2,0]-center(v[j]))@direction)
    print(result['drops'])
    result['classesByLayer']={}
    with np.load(B/tag[0]/'forecast.npz')as archive:
        for k in levels:
            sim=(archive[f'{k}_0_0_sim'][example]+archive[f'{k}_0_1_sim'][example])/2
            result['classesByLayer'][k]=sim.tolist()
    write(B/f'{tag}_case.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:]or models:sample(tag)
