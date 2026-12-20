"""P4443. Verify the exact bytes and union of retained files. No model or analysis.
prepare is local only. submit is an explicit, same-ID recovery after centre recovery.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy.test_archive_client import Client, digest, file_sha, save
from deploy.storage_policy import check_write
from tools.archive_backlog import local_outcome, sync

BASE = ROOT/'tests/gpt5/result'
OUT = BASE/'p4443'
WORK = BASE/'routine-work'
IDS = {'p4440': ('run-ha0p98yt','routine-run-ha0p98yt-1797613840603485300'),
       'p4439': ('run-7be320jc','routine-run-7be320jc-1797612291516226400')}
MANIFEST = 'archive-p4443-union.json'

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def need(value, reason):
    if not value:
        raise ValueError(reason)

def freeze(p, value):
    if not p.exists():
        save(p, value)
    need(read(p)==value, 'frozen metadata mismatch '+p.name)

def union(a, b):
    entries = {}
    for group in (a,b):
        seen = set()
        for entry in group:
            name = entry['path']
            need(name not in seen and name not in ('','.','..') and
                 not any(c in name for c in '/\\:') and entry['retention'] in ('core','important'),
                 'invalid or duplicate filename')
            need(entries.get(name,entry)==entry, 'conflicting artifact role')
            entries[name]=entry
            seen.add(name)
    return list(entries.values())

def receipt_ok(r, rid, plan, manifest):
    body = {k:v for k,v in r.items() if k not in ('readback_verified','receipt_sha256')}
    need(r['run_id']==rid and r['plan_sha256']==plan and r['manifest_sha256']==manifest
         and r['archive_state']=='server_verified' and r['readback_verified'] is True
         and not r['missing_core_roles'] and digest(body)==r['receipt_sha256'], 'unverified receipt')

def inventory(tag):
    short,rid = IDS[tag]
    root = WORK/short
    record = BASE/'routine'/short
    review=read(record/'review.json')
    need(review['server_run_id']==rid and local_outcome(review)==('completed',True), 'original status')
    check_write(root, 2**20)
    core=read(root/'archive-files.json')['files']
    if tag=='p4440':
        prior=read(BASE/'p4440/local-check.json')
        need(prior['run']==rid and len(core)==9 and prior['records']==248,'parent id')
        hashes=prior['sha256'].copy()
        need(set(hashes)=={x['path'] for x in core} and hashes['protocol.json']==prior['plan'],'core identity')
        need(file_sha(root/'local-fields.json')==hashes['local-fields.json'],'field index changed')
        fields=read(root/'local-fields.json')['files']
        need(len(fields)==14 and sum(x['bytes'] for x in fields)==prior['bytes'],'native inventory')
        extra=[dict(path=x['name'],role='native_field',retention='important') for x in fields]
        hashes.update({x['name']:x['sha256'] for x in fields})
        parent=None
        old=set()
    else:
        prior=read(BASE/'p4439/pending.json')
        bounded=read(record/'bounded-receipt.json')
        index=read(root/'native-index.json')
        need(file_sha(root/'archive-files.json')==index['original_manifest'] and
             index['run']==prior['run']==rid and prior['core_receipt']==bounded['receipt_sha256'],'partial id')
        parent=prior['parent_manifest_sha']
        receipt_ok(bounded,rid,index['originals']['protocol.json']['sha256'],parent)
        hashes={k:v['sha256'] for k,v in index['originals'].items()}
        old=set()
        extra=[]
        for f in bounded['artifacts']:
            name=f['name']
            need(f['availability']=='uploaded' and hashes.get(name,f['sha256'])==f['sha256'],'partial hash')
            hashes[name]=f['sha256']
            old.add(name)
            extra.append(dict(path=name,role=f['role'],retention=f['retention']))
        need(set(hashes)-old==set(prior['deferred']), 'unexpected outstanding files')
    entries=union(core,extra)
    need(set(hashes)=={x['path'] for x in entries} and len(entries)==(23 if tag=='p4440' else 16),'union mismatch')
    artifacts=[]
    for f in entries:
        k=f['path']
        p=root/k
        need(p.resolve(strict=True).parent==root.resolve() and not p.is_symlink() and
             p.is_file() and file_sha(p)==hashes[k],'missing or changed '+k)
        artifacts.append(dict(name=k,sha256=hashes[k],role=f['role'],retention=f['retention'],
                              availability='uploaded',size=p.stat().st_size))
    spec=dict(schema='research_test_files.v1',files=entries)
    meta=dict(run=rid,plan=hashes['protocol.json'],prior=parent,complete=digest(spec),
              artifacts=artifacts,unconfirmed_bytes=sum(x['size'] for x in artifacts if x['name'] not in old))
    return root,record,spec,meta

def final_for(tag,meta):
    return dict(status='completed',artifacts=meta['artifacts'],
                summary='P4443 retained-file recovery of '+tag+' under its original run ID. '
                        'Original scientific result in conclusion.json. No new observations. No cleanup.')

def decide(run,meta,final):
    need(run['id']==meta['run'] and run['plan_sha']==meta['plan'] and digest(run['plan'])==meta['plan'],
         'remote run or plan mismatch')
    if not run['final']:
        need(not meta['prior'] and run['state']=='running','expected registered run')
        return 'finalize'
    need(run['state']==run['final']['status']=='completed','state changed')
    if digest(run['final'])==digest(final):
        return 'verify'
    need(digest(run['final'])==meta['prior'],'parent revision changed, review first')
    need(all(v in meta['artifacts'] for v in run['final']['artifacts']),'would lose prior artifacts')
    return 'revision'

def restore(tag,client):
    root,record,spec,meta=inventory(tag)
    path=root/MANIFEST
    need(read(path)==spec and read(OUT/(tag+'-inventory.json'))==meta,'prepare mismatch')
    rid=meta['run']
    run=client.request('/runs/'+rid)
    final=final_for(tag,meta)
    action=decide(run,meta,final)
    def receipt():
        return client.request('/runs/'+rid+'/receipt?verify=true')
    if action=='revision':
        receipt_ok(receipt(),rid,meta['plan'],meta['prior'])
    if action!='verify':
        client.submit(rid,path,'completed',final['summary'],meta['prior'] or '')
    r=receipt()
    receipt_ok(r,rid,meta['plan'],digest(final))
    need(r['artifacts']==meta['artifacts'],'server inventory changed')
    save(root/'server-receipt.json',r)
    sync(record,read(record/'review.json'),r)
    save(OUT/(tag+'-readback.json'),r)
    print(rid,action,r['manifest_sha256'],r['archive_state'],r['readback_verified'],flush=True)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('action', choices=['prepare','submit'])
    a.add_argument('--only',choices=IDS)
    a.add_argument('--token-file',type=Path)
    args=a.parse_args()
    check_write(OUT,8*2**20)
    if args.action=='prepare':
        for tag in IDS:
            root,_,spec,meta=inventory(tag)
            freeze(root/MANIFEST,spec)
            freeze(OUT/(tag+'-inventory.json'),meta)
            print(tag,len(spec['files']),meta['unconfirmed_bytes'],meta['complete'],flush=True)
    else:
        need(args.only in IDS,'one original ID per invocation')
        restore(args.only,Client(token_file=args.token_file))
if __name__=='__main__':
    main()
