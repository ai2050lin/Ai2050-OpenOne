"""P4448 user-authorized local replay of the two frozen CPU analyses only.
Separate pending-review files. No credentials, GPU, centre calls or fabricated receipts.
Never use this as a general alternative to preflight or to the official runner.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
import sys
from pathlib import Path
import time, json, shutil, traceback, gzip
from datetime import datetime
import p4443_transfer as transfer
import p4441_local as parent
import p4443_restore as storage
from p4443_restore import read, save, digest, file_sha, check_write, need

BASE=storage.BASE/'p4448'
ROOT=BASE/'pending'
SCRIPT=Path(__file__).resolve()
RULE='6b434f45e154cc066dfe5185f2b31b802df64d4929a21b05f46410fc7adc8730'
PLAN='626e0f90179d8966740330e996c1ef435945125da2efd319070767c394191b25'

def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def provenance():
    rule=read(transfer.FIXED)
    plan=read(parent.OUT/'analysis.plan.json')
    need(file_sha(transfer.FIXED)==digest(rule)==RULE and file_sha(parent.OUT/'analysis.plan.json')==digest(plan)==PLAN,
         'changed frozen analysis')
    need(transfer.design()==rule and parent.design()==plan,'environment, script or protocol drift')
    inputs=[]
    for tag,path,ref in zip(('p4440','p4439',None),(transfer.C,transfer.A,transfer.B),rule['sources'],strict=True):
        if tag:
            root,_,spec,meta=storage.inventory(tag)
            need(root==path and meta==read(storage.OUT/(tag+'-inventory.json')) and spec==read(path/storage.MANIFEST)
                 and digest(storage.final_for(tag,meta))==ref['manifest'] and meta['run']==ref['run'],'original identity')
            files=meta['artifacts']
            local=file_sha(path/storage.MANIFEST)
            state='local_originals_pending_complete_readback'
        else:
            prior=read(path/'server-receipt.json')
            storage.receipt_ok(prior,ref['run'],ref['plan'],ref['manifest'])
            files=prior['artifacts']
            local=file_sha(path/'server-receipt.json')
            state='cached_server_receipt_previously_verified'
        selected={r['name']:r['sha256'] for r in files if r['availability']=='uploaded'}
        names=['protocol.json','questions.json']+({'p4440':['local-fields.json','pilot_native.npz','panel_native.npz'],
                 'p4439':['read-compact.npz'],None:['primary.npz']}[tag])
        need(selected['protocol.json']==ref['plan'] and all(file_sha(path/n)==selected[n] for n in names),
             'source file checksum mismatch')
        inputs.append(dict(run=ref['run'],manifest=local,manifest_scope=state,relative_root=path.relative_to(storage.ROOT).as_posix(),
                           hashes={k:selected[k] for k in names}))
    return plan,rule,inputs

def contents(folder):
    return {x.name:dict(bytes=x.stat().st_size,sha256=file_sha(x)) for x in sorted(folder.iterdir())
            if x.is_file() and x.name!='local-index.json'}

def replay(key,plan,rule,refs):
    first=key=='p4441'
    limit,total=(1800,180) if first else (900,60)
    out=ROOT/key
    need(not out.exists(),'do not repeat a previous attempt')
    check_write(out,256*2**20)
    out.mkdir()
    start=time.monotonic()
    def progress(n):
        progress.last=time.monotonic()
        elapsed=progress.last-start
        line=f'{stamp()} {key} {n}/{total} elapsed={elapsed:.2f}s ETA={elapsed*(total-n)/max(1,n):.2f}s'
        print(line,flush=True)
        with (out/'output.log').open('a',encoding='utf8') as f:
            print(line,file=f,flush=True)
        check_write(out,32*2**20)
        if elapsed>limit:
            raise TimeoutError('original CPU budget reached')
    state='failed'
    report={}
    before=transfer.D
    try:
        progress(0)
        save(out/('analysis.plan.json' if first else 'transfer.rule.json'),plan if first else rule)
        meta=dict(started=stamp(),scope='local CPU only under one-time user exception. Awaiting centre checks. Not registered.',
                  preflight_id=None,run_id=None,source_hashes=refs,manifest=refs[0]['manifest'],
                  manifest_scope='local P4440 union file hash, NOT a centre finalization',
                  files={k.name:file_sha(k) for k in [SCRIPT,*transfer.CODE]},runtime=transfer.runtime_identity())
        if not first:
            transfer.D=ROOT/'p4441'
            idx=read(transfer.D/'local-index.json')
            need(idx['state']=='completed' and idx['files']==contents(transfer.D),'changed P4441 pending result')
            meta['local_p4441_index']=file_sha(transfer.D/'local-index.json')
        save(out/'reproducibility.json',meta)
        if first:
            shutil.copyfile(parent.SOURCE/'questions.json',out/'questions.json')
            need(file_sha(out/'questions.json')==refs[0]['hashes']['questions.json'],'question copy')
            report=parent.audit(out,plan,progress)
        else:
            report=transfer.audit(out,progress,refs)
        need(report['completed']==total,'missing results')
        with gzip.open(out/'case_results.jsonl.gz','rt',encoding='utf8') as f:
            need(sum(1 for _ in f)==(180 if first else 60*1048),'incomplete case rows')
        if not first:
            with gzip.open(out/'directions.jsonl.gz','rt',encoding='utf8') as f:
                need(sum(1 for _ in f)==60,'incomplete directions')
        state='completed'
    except BaseException as err:
        if isinstance(err,(KeyboardInterrupt,TimeoutError)):state='interrupted'
        report={'error':traceback.format_exc()}
        raise
    finally:
        transfer.D=before
        report.update(local_only=True,scientific_review='pending',centre_registered=False)
        save(out/'conclusion.json',report)
        save(out/'local-index.json',dict(finished=stamp(),state=state,scope='unregistered local preview',files=contents(out)))
    print(key,state,report,flush=True)

def main():
    need(sys.argv[1:]==['--one-time-authorized-cpu'],'requires specific user authorization')
    check_write(ROOT,512*2**20)
    need(not ROOT.exists() and not transfer.D.exists() and not (transfer.OUT/'transfer').exists(),'existing results')
    p,r,refs=provenance()
    ROOT.mkdir(parents=True)
    for k in [SCRIPT,*transfer.CODE]:
        shutil.copyfile(k,ROOT/k.name)
    save(ROOT/'inputs.json',dict(authorization='P4448 only, local CPU review of P4441 and P4443, server preflight HTTP 507',
        inputs=refs,scope='no registration, no GPU, no model edits, no new fit beyond frozen analyses',
        plans=dict(p4441=PLAN,p4443=RULE),source_hashes={k.name:file_sha(k) for k in [SCRIPT,*transfer.CODE]}))
    replay('p4441',p,r,refs)
    replay('p4443',p,r,refs)
    need(provenance()==(p,r,refs),'changed sources')
    save(ROOT/'local-index.json',dict(files=contents(ROOT),finished=stamp(),scope='unregistered local preview',
         children={n:file_sha(ROOT/n/'local-index.json') for n in ('p4441','p4443')}))

if __name__=='__main__':
    main()
