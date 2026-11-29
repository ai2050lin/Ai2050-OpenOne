"""Extract only fixed upstream sites; check paired causal prefixes before fitting."""
import numpy as np
from early_fine_history import D,NATIVE,read,save,file_sha,checked_dir
from unaided_colour_memory import lines

def extract():
    checked_dir(D,512*2**20,operation='核对物名原始状态')
    table=read(D/'material.json')['table'];ordered=sorted(table)
    sources={q['case_id']:q for q in lines(NATIVE/'questions.jsonl')}
    cases={v:(k,a) for k,t in table.items() for a,v in t['cases'].items()};samples={};where={}
    seal=read(D/'history.json')['parents'][NATIVE.name];files=read(NATIVE/'native.json')['files']
    print('Early field hashes, prefixes and coordinates 0 /',len(cases),flush=True)
    for name,sha in files.items():
        assert seal['files'][name]==file_sha(NATIVE/name)==sha
        with np.load(NATIVE/name,allow_pickle=False) as z:
            for j,c in enumerate(z['ids'].tolist()):
                if c not in cases:continue
                q=sources[c];assert q['sites'][1]==q['span'][-1] and q['sites'][0]==q['span'][0]-1
                key,arm=cases[c]
                samples[key,arm]=dict(state=z['after20'][j,1].copy(),pre=z['after20'][j,0].copy(),last=z['embed'][j,1].copy(),avg=z['span_mean'][j].copy())
                where[c]=dict(file=name,row=j,sha=sha,run=seal['run'],sites=q['sites'],span=q['span'],changed=q['changed_position'])
    assert len(samples)==len(cases)
    failures=[]
    for k in ordered:
        a,b=[samples[k,x] for x in ('color','shape')]
        for f in a:
            if not np.array_equal(a[f],b[f]):failures.append([k,f])
    save(D/'capture.json',dict(native_receipt=seal['receipt'],prefix_pairs=len(ordered),read_fields=len(samples),failures=failures,provenance=where))
    assert not failures,failures[:3]
    np.savez_compressed(D/'early-fields.npz',ids=ordered,**{f:np.stack([samples[k,'color'][f] for k in ordered]) for f in ('state','pre','last','avg')})
    print('Verified identical paired states',len(ordered),'/',len(ordered),'across four source fields',flush=True)
