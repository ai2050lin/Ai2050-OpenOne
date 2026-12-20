"""Submit a bounded recovery package after HTTP 507; retain full originals and original manifest."""
from p4429_prepare import HERE,read,check_write,file_sha,save
from deploy.test_archive_client import Client
import numpy as np,sys
from pathlib import Path
def main():
    run='run-7be320jc'
    work=HERE/'result/routine-work'/run
    rec=HERE/'result/routine'/run
    base=HERE/'result/p4439'
    check_write(work,64*2**20)
    review=read(rec/'review.json')
    sid=review['server_run_id']
    assert review['returncode']==0 and sid=='routine-run-7be320jc-1797612291516226400'
    assert '507' in review['archive_error']
    client=Client(token_file=Path(sys.argv[1]))
    state=client.request('/runs/'+sid)
    assert not state.get('final')
    manifest=read(work/'archive-files.json')
    index={a['path']:dict(size=(work/a['path']).stat().st_size,sha256=file_sha(work/a['path'])) for a in manifest['files']}
    # Array slicing is only for retention. No derived scientific quantities.
    with np.load(work/'read.npz') as z:
        np.savez_compressed(work/'read-compact.npz',**{k:z[k] for k in z.files if k not in ('final','b39')})
    core=manifest['files'][:9]
    assert [a['path'] for a in core[-2:]]==['states_00.npz','states_08.npz']
    later=[a['path'] for a in manifest['files'][9:]]
    summary='Partial transfer following HTTP 507. Execution completed. Core, states 0..15 and compact observations only. Full original manifest pending, local originals retained. No cleanup or science promotion.'
    save(work/'native-index.json',dict(run=sid,originals=index,deferred=later,scope=summary,
          fields='read-compact.npz preserves all read.npz keys except final and b39',
          original_manifest=file_sha(work/'archive-files.json')))
    files=core+[dict(path='native-index.json',role='reproducibility',retention='important'),
                dict(path='read-compact.npz',role='native_field',retention='important')]
    path=work/'archive-bounded.json'
    save(path,dict(schema=manifest['schema'],files=files))
    receipt=client.submit(sid,path,'completed',summary)
    assert receipt['archive_state']=='server_verified' and receipt['readback_verified']
    save(work/'server-receipt.json',receipt)
    save(rec/'bounded-receipt.json',receipt)
    save(base/'pending.json',dict(run=sid,core_receipt=receipt['receipt_sha256'],parent_manifest_sha=receipt['manifest_sha256'],
                  complete_manifest=str((work/'archive-files.json').relative_to(HERE)),deferred=later,scope=summary))
    print('Bounded receipt verified',sid,[(z,index[z]['size']) for z in later])
if __name__=='__main__':main()
