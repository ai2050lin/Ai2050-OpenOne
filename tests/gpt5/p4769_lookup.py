"""python tests/gpt5/p4769_lookup.py 492 clean 0 primary"""
from p4769_panel import *
def lookup(row,arm='clean',stage=0,panel='primary'):
    assert panel in ('primary','calibration') and 0<=stage<=3
    with (R/'case_results.jsonl').open(encoding='utf8')as fp:
        r=next(z for z in map(json.loads,fp)if z['panel']==panel and z['row']==row)
    p=R/('main' if panel=='primary' else 'calib')
    h=r['readoutRow']*4+stage;train=r['train']
    a=np.load(p/('train.npz'if train else 'scores.npz'))
    j=read(p/'audit.json')['arms'].index(arm)
    if train:assert j==0
    data={k:a[k][h if train else (h,j)].tolist() for k in ['m','lp','logits','top','category','options']}
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    data['pieces']=[tk.decode([v],skip_special_tokens=False)for v in data['top']]
    s=np.load(p/('sourceTrain.npz'if train else 'source.npz'))
    flow=s['mass'][h]
    ids=r['ids']+[220,16,13][:stage]
    source=[(int(v),tk.decode([v],skip_special_tokens=False),reg,float(att))for v,reg,att in zip(ids,r['regions']+[0]*stage,s['attention'][h])]
    if train:units={}
    else:
        z=a['z']
        vec=z[j if j<10 else 2 if arm.startswith('via')else 0,h].copy()
        groups=read(R/'main/lock.json')['groups']
        for col,u in enumerate(a['units']):
            if j in range(10,20)and u in groups[j-10]:vec[col]=0
            if arm=='pair'and u in groups[-1]:vec[col]=0
            if arm=='stageBack'and u in groups[8]and u not in groups[stage]:vec[col]=0
            if arm in ['via','viaCtrl']and u in groups[8+int(arm=='viaCtrl')]:vec[col]=z[0,h,col]
        units={str(u):float(v)for u,v in zip(a['units'],vec)}
    return dict(row=row,text=r['text'],truth=r['truth'],prefix=tk.decode(ids),arm=arm,stage=stage,out=data,
                appliedZ=units,cleanMass=flow.tolist(),tokens=source,free={k:tk.decode(v,skip_special_tokens=False)for k,v in r['decode'].items()})
if __name__=='__main__':print(json.dumps(lookup(int(sys.argv[1]),sys.argv[2]if len(sys.argv)>2 else 'clean',int(sys.argv[3])if len(sys.argv)>3 else 0,sys.argv[4]if len(sys.argv)>4 else 'primary'),ensure_ascii=False,indent=1))
