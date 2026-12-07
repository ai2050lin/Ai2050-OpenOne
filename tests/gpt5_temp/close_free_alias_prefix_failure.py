"""Complete a failed run's technical record while preserving its first manifest and status."""
import numpy as np
import free_red_white_alias_onset as run
from green_source_shape_technical import readback

loc=run.read(run.OUT/'run-location.json')
work=run.Path(run.read(run.Path(loc['record'])/'review.json')['scratch'])
rec=run.read(work/'server-receipt.json')
qs=run.lines(work/'questions.jsonl')
with np.load(work/'native.npz',allow_pickle=False) as z:
    field=run.base.organ.unpack(z['hs'][:,:,0])
ix={(q['part'],q['frame'],q['mode']):i for i,q in enumerate(qs)}
checks=[]
for (p,k,m),i in ix.items():
    if m!='latin':continue
    j=ix[p,k,'common'];a,b=qs[i],qs[j]
    prefix=lambda q:q['input_ids'][:q['sites'][0]+1]
    assert prefix(a)==prefix(b)
    delta=field[j]-field[i]
    paths=np.flatnonzero(np.max(abs(delta),axis=1)>0).tolist()
    checks.append(dict(part=p,frame=k,ids=[a['case_id'],b['case_id']],same_prefix=True,
       input_lengths=[len(a['input_ids']),len(b['input_ids'])],different_boundaries=paths,max_abs=float(abs(delta).max())))
run.write_questions(work/'case_results.jsonl',checks)
run.save(work/'conclusion.json',dict(status='failed',reason='Unequal left padding at the same prefix. All four prefix comparisons differed despite identical real tokens. Threshold unchanged; no colour inference or held scoring.',
                                    checks=checks,gpu_worker_seconds=29.6,readable_raw=True))
manifest=run.read(work/'archive-files.json')
manifest['files'] += [dict(path=n,role=r,retention='core') for n,r in [('case_results.jsonl','case_results'),('conclusion.json','results')]]
run.save(work/'failure-manifest.json',manifest)
c=run.Client(run.CENTER,token_file=run.TOKEN_FILE)
run.assert_closed(run.Center(run.CENTER,run.TOKEN_FILE))
receipt=c.submit(loc['run_id'],work/'failure-manifest.json','failed','技术门失败：相同的物名前缀在不同左填充位置未逐位相等；已保留八题原场，未进行科学评分。',parent_manifest_sha=rec['manifest_sha256'])
run.save(run.OUT/'technical-failure-receipt.json',receipt)
readback(run.Center(run.CENTER,run.TOKEN_FILE),run.OUT,loc['run_id'],receipt)
print('Verified failed run',len(receipt['artifacts']))
