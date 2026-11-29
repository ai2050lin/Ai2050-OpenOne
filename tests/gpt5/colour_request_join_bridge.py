"""Recover the older four exact copper-sulfate rows explicitly referenced by Phase 3216."""
from colour_request_join import OUT,BASE,ROOT,Client,read,save,lines,write_lines,file_sha
from colour_request_join_score import val16
from jersey_country import MODEL
from collections import Counter
import numpy as np
import sys

def recover(token):
    fields=['embed','before20','write20','after20','after39']
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    hist=read(OUT/'history.json')['records'];m=hist['3216'];w=ROOT/m['folder']
    assert file_sha(w/'old-source.json')==m['files']['old-source.json']
    src=read(w/'old-source.json');ack=read(BASE/'crystal_identity_salts_v1/discovery/closeout.json')
    assert ack['run']==src['run'] and ack['receipt']==src['receipt']
    receipt=Client(token_file=token).request('/runs/'+src['run']+'/receipt?verify=true')
    assert receipt['readback_verified'] and not receipt['missing_core_roles'] and receipt['receipt_sha256']==src['receipt']
    folder=ROOT/ack['work'];files={r['name']:r['sha256'] for r in receipt['artifacts']}
    for n,sha in src['files'].items():assert file_sha(folder/n)==files[n]==sha
    sel=read(ROOT/hist['3530']['folder']/'open-family-index.json')['sources']['crystal_component_cross_v1']['examples']
    cases=lines(OUT/'case_results.jsonl');primary=[r for r in cases if r['source']!='3215']
    missing={r['case_id'] for r in sel}-{r['source_id'] for r in primary if r['source']=='3216'}
    assert missing=={'copper/'+m+'/'+str(i) for m in ('name','formula') for i in range(2)}
    qs={q['case_id']:q for q in lines(folder/'questions.jsonl') if q['case_id'] in missing}
    rs={r['case_id']:r for r in lines(folder/'case_results.jsonl') if r['case_id'] in missing}
    alias={r['case_id']:r for r in lines(w/'case_results.jsonl') if r['case_id'] in missing}
    cells=[]
    for n,q in qs.items():
        r=rs[n];rr=alias[n];assert rr['source']==n and all(r[k]==rr[k] for k in ('hit','output','generated_ids','eos','file','row'))
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        assert r['eos'] and r['hit'] and tok.decode(r['generated_ids'][:-1]).strip()==r['output'].strip()=='Blue'
        with np.load(folder/r['file'],allow_pickle=False) as a:
            i=r['row'];assert a['ids'][i]==n
            raw={f:val16(a[f][i][:,[0,1257,5119]]) for f in fields}
        cells.append(dict(case_id='3215/'+n,source_id=n,run=src['run'],source='3215',shard=r['file'],row=i,name=q['value'],subject=q['obj'],family=q['family_id'],
            attr='color',frame=q['frame'],part='single intact crystal',sites=q['sites'],tokens=[q['input_ids'][j] for j in q['sites']],input_ids=q['input_ids'],
            span=[q['sites'][1]],prompt=q['prompt'],answer=r['output'],generated_ids=r['generated_ids'],eos=True,reference='blue',raw=raw,hit=True,
            missing='原题归于 3215；同一题在 3216 被引用。缺同前缀其他属性对照。'))
    assert len(cells)==4
    ident=lines(OUT/'identity-crosswalk.jsonl');forks=lines(OUT/'request-forks.jsonl');forknames={r['name'].casefold() for r in forks}
    assert not {r['name'].casefold() for r in cells}&forknames
    summary=read(OUT/'conclusion.json')
    sha=file_sha(OUT/'case_results.jsonl') if len(primary)==len(cases) else read(OUT/'source-recovery.json')['primary_rows_sha256']
    save(OUT/'source-recovery.json',dict(source=src,review=receipt['evidence_status'],primary_rows_sha256=sha,
         direct_rows=summary['rows'],unique_inputs=len({tuple(r['input_ids']) for r in primary+cells}),recovered_rows=[r['case_id'] for r in cells],
         joinable_recovered=0,formal_pairs=summary['pairs_upper_bound'],all_rows=len(primary)+len(cells),shared_origin=['3215','3216'],
         lineage='Phase 3216 archived its own fresh inputs and separately cited four earlier true copper-sulfate inputs. Keep the 3215 run, file and row as physical origin. No second independent observation.'))
    write_lines(OUT/'case_results.jsonl',primary+cells)
    print('Recovered 4 exact rows. Checked upstream receipt and native BF16 coordinates.',flush=True)

if __name__=='__main__':recover(sys.argv[1])
