"""Make the identical archived 528-case parent available on the current private center."""
from pathlib import Path
from green_source_shape_technical import CENTER, TOKEN_FILE, Client, Center, assert_closed, checked_dir, digest, file_sha, read, save, readback

base=Path(__file__).resolve().parents[1]/'gpt5/result'
src=base/'routine-work/run-30n_y8il'
out=base/'plant_organ_colour_communities_v1/parent'
checked_dir(out,2**20,operation='旧花果测量逐件补档')
cli=Client(CENTER,token_file=TOKEN_FILE)
center=Center(CENTER,TOKEN_FILE)
assert_closed(center)
old=read(src/'server-receipt.json')
rid=old['run_id']
plan=read(src/'protocol.json')
manifest=src/'summary-files.json'
items=read(manifest)['files']
assert old['readback_verified'] and old['archive_state']=='server_verified'
assert old['receipt_sha256']==digest({k:v for k,v in old.items() if k not in ('readback_verified','receipt_sha256')})
assert {a['name'] for a in old['artifacts']}=={i['path'] for i in items}
assert all(file_sha(src/a['name'])==a['sha256'] and (src/a['name']).stat().st_size==a['size'] for a in old['artifacts'])
check=cli.preflight(plan)
save(out/'preflight.json',check)
try:
    live=cli.request('/runs/'+rid+'/receipt?verify=true')
except RuntimeError as exc:
    if not str(exc).startswith('archive HTTP 404 at /runs/'+rid+'/receipt;'):
        raise
    state=cli.request('/runs?method='+plan['analysis']['method_version']+'&limit=100')
    if not any(row['id']==rid for row in state['items']):
        reg=cli.start(check,rid,'new_acquisition','历史数据补档：相同原始运行 ID、原始方案与逐件哈希，无新采集或独立复现。')
        save(out/'registration.json',reg)
    live=cli.submit(rid,manifest,'completed','Historical byte-identical import of the original open 528-case measurement. One acquisition only.')
assert {(a['name'],a['size'],a['sha256']) for a in live['artifacts']}=={(a['name'],a['size'],a['sha256']) for a in old['artifacts']}
save(out/'server-receipt.json',live)
save(out/'provenance.json',dict(run_id=rid,original_receipt=old['receipt_sha256'],current_receipt=live['receipt_sha256'],same_artifact_count=len(items),new_model_runs=0))
readback(center,out,rid,live)
print(rid,live['receipt_sha256'],flush=True)
