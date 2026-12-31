"""Unnormalized direct direction of native Down writes vs actual effect after three blocks.
Exploratory, no claim of a per-unit causal estimate. Does not use these scores to reselect units."""
from p4789_results import *
def part(folder,name,indices=None):
    file=folder/read(folder/'model.safetensors.index.json')['weight_map'][name]
    with file.open('rb') as h:
        n=int.from_bytes(h.read(8),'little')
        spec=json.loads(h.read(n))[name]
    assert spec['dtype']=='BF16'
    data=np.memmap(file,mode='r',offset=8+n+spec['data_offsets'][0],shape=tuple(spec['shape']),dtype='<u2')
    if indices is not None:data=data[indices]
    return (data.astype(np.uint32)<<16).view('<f4').astype(float)
def routes(tag):
    p,doc,tk,d,tr=fetch(tag);g=grid(records(tag));folder=MODELS[tag]
    norm=part(folder,'model.norm.weight')
    keep=tr['keep'].tolist();w=read_down(tag,keep)
    z=tr['z0'][2]
    atlas.mkdir(exist_ok=True,parents=True);out=[];agg=[]
    # Actual top pair of the unaltered answer, selected only after collection.
    for (i,f),ar in g.items():
        if 'off'not in ar:continue
        raw=ar['raw'];j=i*2+f
        v=part(folder,'lm_head.weight',[raw['trace']['tokens'][0],raw['trace']['rival'][0][0]])
        direction=(v[0]-v[1])*norm
        projections=z[j]*(direction@w)
        for name,arm,sel in [('shared','off',doc['shared']),('control','active',doc['ctrl'])]:
            idx=[keep.index(u)for u in sel];val=projections[idx]
            strongest=int(np.argmax(abs(val)))
            h=ar[arm];direct=val.sum()*(h['scale']if name=='control'else 1)
            out.append(dict(row=i,form=f,group=raw['group'],name=raw['name'],prompt=raw['prompt'],kind=name,term=raw['top'],
               second=raw['rival'],rawGap=raw['rawMargin'],after=h['pairedMargin'],effect=h['drop'],topAfter=h['top'],
               directNumerator=direct,agree=int(h['drop']*direct>0),contributors=json.dumps(dict(zip(sel,val.tolist()))),
               largest=sel[strongest],leadingTerm=val[strongest],sumAbs=abs(val).sum(),
               cancellation=1-abs(sum(val))/max(1e-9,abs(val).sum())))
    save(atlas/f'{tag}_readout.csv',out)
    for k in ['shared','control']:
        for group in ['fresh','poly']:
            for f in (0,1):
                a=[v for v in out if v['kind']==k and v['group']==group and v['form']==f]
                b=[v for v in a if abs(v['effect'])>.01]
                agg.append(dict(kind=k,group=group,form=f,n=len(a),agree=sum(v['agree']for v in a),
                     valid=len(b),validAgree=sum(v['agree']for v in b),medianCancel=float(np.median([v['cancellation']for v in a]))))
    write(atlas/f'{tag}_readout.json',agg)
    print(tag,'alignment',agg[0],agg[4])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:routes(tag)
