"""Verify archived vocabulary aliases and compare every displayed B39 value with its raw source."""
from base64 import b64decode
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import sys
from urllib.error import URLError
from urllib.request import Request
import numpy as np

root=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path.insert(0,str(root/'tests/gpt5'))
import yellow_output_account as s
from c022_b28_b38_preflight import check_sealed


def main():
    loc=s.read(s.OUT/'run-location.json');record=Path(loc['record']);work=Path(s.read(record/'review.json')['scratch'])
    original=s.read(record/'server-receipt.json');run=loc['run_id'];spec=s.read(record/'protocol.json')['analysis']['selection']
    queries={q['prompt']:q for q in s.lines(work/'questions.jsonl')}
    aliases={q['case_id']:queries[q['prompt']]['case_id'] for q in s.lines(s.FULL/'questions.jsonl')
             if q.get('prompt') in queries and q['input_ids']==queries[q['prompt']]['input_ids']}
    raw=s.prior_a({q['case_id'] for q in queries.values()})
    html=(work/'yellow-3d.html').read_text(encoding='utf8')
    payload=json.loads(html.split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
    verified=[]
    with np.load(work/'boundaries.npz') as b,np.load(work/'all-b39-writes.npz') as u:
        ids=b['ids'].tolist();assert ids==u['ids'].tolist()==[r['case_id'] for r in payload['rows']]
        for i,c in enumerate(ids):
            assert b64decode(payload['activation_bytes'][i])==raw[c].astype('<u2').tobytes()
            assert b64decode(payload['contribution_bytes'][i])==u['logit_contribution'][i].astype('<f8').tobytes()
        for file,sha in spec['parents']['old_vocab']['files'].items():
            assert s.file_sha(s.FULL/file)==sha
            if not file.endswith('.npz'):continue
            with np.load(s.FULL/file) as z:
                for i,archive_id in enumerate(z['ids'].tolist()):
                    if archive_id not in aliases:continue
                    c=aliases[archive_id];j=ids.index(c);ref=z['clean'][i]
                    assert np.array_equal(ref[b['token_ids']],b['logits'][j])
                    assert s.decode(ref).argmax()==payload['rows'][j]['target']
                    verified.append(dict(archive_id=archive_id,case_id=c,prior_file=file,first_token_equal=True,individual_colour_logits_equal=len(b['token_ids'])))
    assert len(verified)==len(aliases)==4
    name='cross-archive-replay-audit.json';s.save(work/name,dict(prior_rows=verified,displayed_native_activations=174080,displayed_direct_writes=174080,
        note='Prior VG and CoDa IDs differ. Alignment uses exact prompt and entire tokenizer ID sequence. These are corroborations of already-open prompts, not new samples.'))
    script=Path(__file__).resolve();shutil.copyfile(script,work/script.name)
    cli=s.Client(s.CENTER,token_file=s.TOKEN_FILE);center=s.Center(s.CENTER,s.TOKEN_FILE);s.assert_closed(center)
    current=cli.request('/runs/'+run+'/receipt?verify=true')
    if current['manifest_sha256']==original['manifest_sha256']:
        manifest=s.read(work/'archive-files.json')
        manifest['files'] += [dict(path=n,role='reproducibility',retention='core') for n in (name,script.name)]
        s.save(work/'audit-revision-manifest.json',manifest)
        current=cli.submit(run,work/'audit-revision-manifest.json','completed','原始结果完整保留。按原题与 token 序列另复核四道跨来源色词原始分数，并核对 3D 中所有末层单元的原生激活及写入。',original['manifest_sha256'])
    signed={a['name']:a['sha256'] for a in current['artifacts']}
    assert all(signed[a['name']]==a['sha256'] for a in original['artifacts']) and all(signed[n]==s.file_sha(work/n) for n in (name,script.name))
    center.request('/api/test-archive/runs/'+run,public=True,expected=401)
    center.request('/api/test-archive/objects/'+signed['boundaries.npz'],public=True,expected=401)
    ranges=0
    for a in current['artifacts']:
        f=work/a['name'];assert s.file_sha(f)==a['sha256'] and f.stat().st_size==a['size']
        with f.open('rb') as stream:
            for k in range(0,a['size'],512<<10):
                expected=stream.read(512<<10);end=k+len(expected)-1
                req=Request(s.CENTER.rstrip('/')+'/api/test-archive/objects/'+a['sha256'],headers={**cli.auth,'Range':f'bytes={k}-{end}','Accept-Encoding':'identity'})
                for attempt in range(3):
                    try:
                        with cli.http.open(req,timeout=40) as resp:
                            if resp.status==206:assert resp.headers['Content-Range']==f"bytes {k}-{end}/{a['size']}" and resp.read(len(expected)+1)==expected
                            else:assert resp.status==200 and resp.read(a['size']+1)==f.read_bytes()
                        break
                    except (TimeoutError,URLError,IncompleteRead):
                        if attempt==2:raise
                ranges+=1
                if ranges%10==0:print('Verified private ranges:',ranges,flush=True)
    check_sealed(center);center.request('/api/test-archive/runs/c022-goodfire-b28-real-gu-120-v1-independent',expected=404)
    s.save(s.OUT/'readback.json',dict(run_id=run,receipt_sha256=current['receipt_sha256'],all_objects_read_back=True,verified_ranges=ranges,
        objects=list(signed),anonymous_status=401,old_confirmations_and_v3_sealed=True,external_participation=False))
    s.save(s.OUT/'server-receipt.json',current)
    for n in ('case_results.jsonl','conclusion.json','boundaries.npz','all-b39-writes.npz','identity.json','yellow-3d.html','browser-check.json',name):
        if not (s.OUT/n).exists():os.link(work/n,s.OUT/n)
    print('Corroborated',len(verified),'same prompts, verified',len(signed),'private artifacts.',flush=True)


if __name__=='__main__':main()
