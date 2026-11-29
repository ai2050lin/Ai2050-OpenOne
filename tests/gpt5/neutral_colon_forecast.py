"""Seal the unused-family forecasts without reading any holdout target record."""
import json
from pathlib import Path
from neutral_colon_second import D,read,rows,write_rows,save,file_sha
from neutral_colon_score import predict
PUBLIC=('case_id','category','token_length','plural','normalized','family','other_scores')

def run():
    qs=rows(D/'questions.jsonl')
    discovery={q['case_id'] for q in qs if q['split']=='discovery'}
    train=[]
    with (D/'case_results.jsonl').open('rb') as stream:
        for line in stream:
            # All records begin with the canonical case_id field; never parse heldout rows here.
            assert line.startswith(b'{"case_id":"')
            cid=line.split(b'"',4)[3].decode('utf8')
            if cid in discovery:
                r=json.loads(line)
                if r['measured']:train.append({k:r[k] for k in (*PUBLIC,'actual_class')})
    forecasts=[]
    for q in qs:
        if q['split']=='holdout':
            obj={k:q[k] for k in PUBLIC}
            forecasts.append(dict(case_id=q['case_id'],forecast=predict(obj,train) if train else None))
    file=D/'blind-forecasts.jsonl'
    if file.exists():assert rows(file)==forecasts
    else:write_rows(file,forecasts)
    save(D/'forecast-seal.json',dict(sha256=file_sha(file),train=len(train),predictions=len(forecasts),inputs=PUBLIC,
         rule_sha=read(D/'protocol.json')['analysis']['scoring_sha256'],holdout_targets_read=False))
    print('Frozen',len(forecasts),'predictions from',len(train),'discovery outcomes.')
if __name__=='__main__':run()
