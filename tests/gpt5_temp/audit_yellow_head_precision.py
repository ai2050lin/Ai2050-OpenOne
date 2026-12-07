"""Describe the original numerical gate failures and mark the replay without changing that verdict."""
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
import yellow_layer_account as s


def main():
    loc=s.read(s.OUT/'run-location.json');record=Path(loc['record']);run=loc['run_id'];work=Path(s.read(record/'review.json')['scratch'])
    original=s.read(record/'server-receipt.json');summary=s.read(work/'conclusion.json')
    assert not summary['technical_passed'] and s.read(work/'identity.json')['passed']
    html=(work/'heads-3d.html').read_text(encoding='utf8')
    data=json.loads(html.split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
    with np.load(work/'incoming-heads.npz') as n,np.load(work/'head-writes.npz') as h:
        ids=n['ids'].tolist();heads=s.old.decode(n['head_channels']);observed=s.old.decode(n['attention_output']);rows=h['ids'].tolist()
        wr=h['contribution'];rv=h['rivals'].tolist()
    for i,r in enumerate(data):
        assert r['case_id']==rows[i] and r['rival']==rv[i]
        assert np.array_equal(r['head_values'],heads[ids.index(rows[i])]) and np.array_equal(r['channel_contributions'],wr[i])
    w=s.old.weights('model.layers.39.self_attn.o_proj.weight')
    x=heads.reshape(len(ids),-1);pred=x@w.T;delta=np.abs(pred-observed)
    tol=np.exp2(np.maximum(-126,np.floor(np.log2(np.maximum(np.abs(observed),2.**-126))))-7)+1e-6
    bad=[]
    for i,j in zip(*np.where(delta>tol)):
        prod=x[i]*w[j];con=np.abs(prod).sum()/max(abs(pred[i,j]),np.finfo(float).tiny)
        bad.append(dict(case_id=ids[i],coordinate=int(j),native=float(observed[i,j]),fp64=float(pred[i,j]),absolute_error=float(delta[i,j]),
            limit=float(tol[i,j]),error_over_limit=float(delta[i,j]/tol[i,j]),absolute_product_sum=float(np.abs(prod).sum()),cancellation_ratio=float(con)))
    assert len(bad)==summary['vector_reconstruction']['out_of_tolerance']
    note=dict(criterion='One local BF16 ULP plus 1e-6 per coordinate. Frozen gate fails if ANY coordinate exceeds it.',
        tested_coordinates=observed.size,failures=bad,affected_cases=len({r['case_id'] for r in bad}),
        displayed_native_channel_values_verified=heads.size,displayed_contrast_channel_products_verified=wr.size,
        interpretation='The failing coordinates show cancellation. The numeric backend cause has not been identified; no relaxed threshold or causal conclusion.')
    s.save(work/'precision-audit.json',note)
    title='黄色分差 · B39 注意力与入层残差'
    banner=f'<aside role="status"><strong>技术门未通过</strong>　原题与归档逐位吻合。注意力输出的 {observed.size:,} 个坐标中有 {len(bad)} 个超出冻结容差。逐头贡献供复核；本轮两项机制判断均未过门。</aside>'
    labelled=html.replace(f'<h1>{title}</h1>',f'<h1>{title}</h1>'+banner)
    assert labelled.replace(banner,'',1)==html and labelled.count(banner)==1
    (work/'heads-audited-3d.html').write_text(labelled,encoding='utf8')
    print('Observed gates:',len(bad),'out of',observed.size,'in',note['affected_cases'],'prompts.',flush=True)
    if sys.argv[1]=='prepare':return
    assert sys.argv[1]=='archive'
    rb=s.read(s.OUT/'readback.json')
    assert rb['all_objects_read_back'] and rb['receipt_sha256'] in (original['receipt_sha256'],s.read(work/'server-receipt.json')['receipt_sha256'])
    cli=s.Client(s.CENTER,token_file=s.TOKEN_FILE);center=s.Center(s.CENTER,s.TOKEN_FILE);s.assert_closed(center)
    path=Path(__file__).resolve();shutil.copyfile(path,work/path.name)
    extra={'precision-audit.json':'reproducibility','heads-audited-3d.html':'derived',path.name:'reproducibility'}
    current=cli.request('/runs/'+run+'/receipt?verify=true')
    if current['manifest_sha256']==original['manifest_sha256']:
        manifest=s.read(work/'archive-files.json')
        manifest['files'] += [dict(path=n,role=role,retention='core') for n,role in extra.items()]
        s.save(work/'gate-audit-manifest.json',manifest)
        current=cli.submit(run,work/'gate-audit-manifest.json','completed','原题身份复核通过。逐坐标数值门未过，两项机制判断均未通过；保留全部超差坐标并提供明确标出未过门原因的同题三维视图。',original['manifest_sha256'])
    signed={a['name']:a for a in current['artifacts']}
    assert all(signed[a['name']]==a for a in original['artifacts']) and set(signed)=={a['name'] for a in original['artifacts']}|set(extra)
    center.request('/api/test-archive/runs/'+run,public=True,expected=401)
    center.request('/api/test-archive/objects/'+signed['heads-audited-3d.html']['sha256'],public=True,expected=401)
    for k in extra:
        a=signed[k];p=work/k;assert s.file_sha(p)==a['sha256'] and p.stat().st_size==a['size']
        with p.open('rb') as f:
            for start in range(0,a['size'],512<<10):
                part=f.read(512<<10);end=start+len(part)-1
                req=Request(s.CENTER.rstrip('/')+'/api/test-archive/objects/'+a['sha256'],headers={**cli.auth,'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
                for attempt in range(3):
                    try:
                        with cli.http.open(req,timeout=45) as resp:
                            if resp.status==206:assert resp.headers['Content-Range']==f"bytes {start}-{end}/{a['size']}" and resp.read(len(part)+1)==part
                            else:assert resp.status==200 and resp.read(a['size']+1)==p.read_bytes()
                        break
                    except (TimeoutError,URLError,IncompleteRead):
                        if attempt==2:raise
    s.save(s.OUT/'audit-readback.json',dict(run_id=run,receipt_sha256=current['receipt_sha256'],original_verified_receipt=original['receipt_sha256'],
        original_objects_preserved=len(original['artifacts']),new_objects_read_back=list(extra),total_objects=len(signed),anonymous_status=401))
    s.save(s.OUT/'audited-server-receipt.json',current)
    for n in ('precision-audit.json','heads-audited-3d.html'):
        if not (s.OUT/n).exists():os.link(work/n,s.OUT/n)
    print('Verified original receipt and three additional private artifacts.',flush=True)


if __name__=='__main__':main()
