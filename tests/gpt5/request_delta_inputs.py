"""Read paired states at their actual token positions in the archived native tensors."""
import numpy as np
from request_delta_history import D,EARLY,NATIVE,read,save,file_sha

def extract():
    table=read(D/'material.json')['table'];ids=sorted(table);meta=read(EARLY/'capture.json')['provenance']
    where={v:(k,a) for k,t in table.items() for a,v in t['cases'].items()}
    src=read(D/'history.json')['parents'][NATIVE.name]
    with np.load(EARLY/'early-fields.npz') as f:
        old_names=f['ids'].tolist();pre=f['pre'];name=f['state']
    cache={};checked=0;index={}
    for n,sha in read(NATIVE/'native.json')['files'].items():
        assert file_sha(NATIVE/n)==src['files'][n]==sha
        with np.load(NATIVE/n) as z:
            for j,key in enumerate(z['ids'].tolist()):
                if key not in where:continue
                k,a=where[key];i=old_names.index(k);q=table[k];pos=meta[key]
                assert pos['row']==j and pos['file']==n and pos['sites']==q['site'] and pos['run']==src['run']
                assert np.array_equal(z['after20'][j,0],pre[i]) and np.array_equal(z['after20'][j,1],name[i]);checked+=2*len(pre[i])
                cache[k,a]=z['after20'][j,3].copy()
                index[key]=dict(source=n,row=j,slot=3,site=q['site'][-1],token=q['end_token'],run=src['run'],sha=sha)
    assert len(cache)==2*len(ids)==208
    np.savez_compressed(D/'paired-fields.npz',ids=ids,**{a:np.stack([cache[k,a] for k in ids]) for a in ('color','shape')})
    save(D/'capture.json',dict(pairs=len(ids),early_coordinate_checks=checked,index=index,sha=file_sha(D/'paired-fields.npz')))
    print('Exact early coordinates',checked,'paired B20 end positions',len(ids),flush=True)
