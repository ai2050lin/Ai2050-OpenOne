"""Check each same-question 3D input against its exact native archive slice."""
from pathlib import Path
import json
import numpy as np


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]


def run():
    root=Path(__file__).resolve().parents[1]/'gpt5/result/no_report_native_colour_order_v1'
    loc=json.loads((root/'run-location.json').read_text())
    info=json.loads((Path(loc['record'])/'review.json').read_text(encoding='utf8'))
    folder=Path(info['scratch'])
    raw=rows(folder/'case_results.jsonl')
    pairs=rows(folder/'matched-pairs.jsonl')
    entry={s['case_id']:s for s in raw}
    index={s['arms'][0]:s for s in pairs}
    index.update({s['arms'][1]:s for s in pairs})
    checked=0
    def value(bits):
        return (bits.astype(np.uint32)<<16).view(np.float32)
    for path in sorted(folder.glob('fields-*.npz')):
        with np.load(path,allow_pickle=False) as z:
            ids=z['ids'].tolist()
            hs=z['hs']
            assert hs.shape==(len(ids),41,4,5120)
            m=z['b38_G_U_A']
            assert m.shape==(len(ids),3,17408)
            sites=z['sites']
            logits=z['logits']
            for i,cid in enumerate(ids):
                r=entry[cid];pair=index[cid];j=pair['arms'].index(cid)
                assert pair['state_files'][j]==[path.name,i] and list(sites[i])==pair['sites']==r['sites']
                assert pair['prompts'][j]==r['prompt']
                obs=pair['observed'][j];x=value(logits[i])
                assert x.argmax()==obs['top'] and x[obs['top']]==obs['top_logit']
                x[obs['top']]=-np.inf
                assert x.argmax()==obs['runner'] and x[obs['runner']]==obs['runner_logit']
                for u,v in pair['b38'].items():
                    assert value(m[i,:,int(u)]).tolist()==v[r['variant']]
                if r['variant']=='swapped':
                    assert ids[i-1]==r['base'] and np.array_equal(hs[i,:,:2],hs[i-1,:,:2])
                    rms=np.sqrt(np.mean((value(hs[i])-value(hs[i-1]))**2,axis=-1))
                    np.testing.assert_array_equal(rms,np.array(pair['hs_rms']))
                    checked+=1
    assert len(raw)==192 and checked==len(pairs)==96
    result=dict(raw_questions=len(raw),all_pairs_verified=checked,boundaries=41,sites=4,hidden_width=5120,
                mlp_width=17408,plotted_units=8,source_slices=24)
    (root/'field-check.json').write_text(json.dumps(result),encoding='utf8')
    print(result)


if __name__=='__main__':
    run()
