"""Deduplicate the proposed same-family, across-wording contrast before the next registered run."""
from pathlib import Path
from urllib.parse import urlencode
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests/gpt5'))
from flower_name_native_transfer import BASE,D,Client,save,read

if __name__=='__main__':
    client=Client(token_file=sys.argv[1]);checks=[]
    for key,val in [('method','flower-genus-cross-frame.v1'),('q','相同植物'),('q','换种加词'),('q','属名'),('q','问法交叉')]:
        hit=client.request('/runs?'+urlencode({key:val,'limit':35}))
        checks.append(dict(query=[key,val],total=hit['total'],matches=[dict(run=r['id'],title=r.get('title') or (r.get('plan') or {}).get('title'),method=r.get('method_version'),state=r.get('state')) for r in hit['items']]))
    prior=[]
    for loc in (BASE/'work.json',BASE/'source-screen/work.json',D/'work.json'):
        run=read(loc)['run'];ack=client.request('/runs/'+run+'/receipt?verify=true');assert ack['readback_verified'] and not ack['missing_core_roles']
        prior.append(dict(run=run,manifest=ack['manifest_sha256'],evidence=ack['evidence_status']))
    save(D/'next-frame-history.json',dict(queries=checks,parents=prior,value='Three prior cohorts used different pairs of frames. Compare all cohorts within identical frames, and each real quartet across exactly the same six frames. Reuse 576 exposures, at most 1152 unmeasured pairings. Distinguish naming preference, correct colour and naming-format effects. No re-opening the failed original gate; evidence for a specific new population requires fresh independent entities and wordings.'))
    print([(q['query'],q['total']) for q in checks],flush=True)
