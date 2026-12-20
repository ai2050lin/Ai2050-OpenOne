"""Offline display only. Package verified arrays without selecting, sorting or averaging coordinates."""
import json,base64,zlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from deploy.test_archive_client import file_sha
from deploy.storage_policy import check_write
OUT=ROOT/'tests/gpt5/result/p4429'
def encode(arr):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(arr,dtype='<f4').tobytes(),1)).decode('ascii')
def pack(tag):
    folder=OUT/(tag+'-heat')
    rc=json.loads((folder/'server-receipt.json').read_text(encoding='utf8'))
    assert rc['readback_verified'] and rc['archive_state']=='server_verified'
    for file in ('map.npz','example.npz','conclusion.json'):
        assert next(i['sha256'] for i in rc['artifacts'] if i['name']==file)==file_sha(folder/file)
    c=json.loads((folder/'conclusion.json').read_text(encoding='utf8'))
    with np.load(folder/'map.npz') as z, np.load(folder/'example.npz') as ex:
        bank={}
        raw=(ex['raw'].astype(np.uint32)<<16).view(np.float32)
        for j,T in enumerate([raw,z['mean'],z['contrast'][:,1],z['contrast'][:,0],z['zcontrast'][:,1],z['zcontrast'][:,0]]):
            for p in range(6):
                a=T[:,p,:]
                bank[f'{j}-{p}']=encode(a)
        for j,a in enumerate([z['select'],z['vo_read'],ex['prob'][:,:,0],ex['prob'][:,:,1]]):
            bank[f'{j+6}-0']=encode(a)
        return dict(shape=c['shape'],heads=z['select'].shape[1],pick=c['top_select'],data=bank,run=rc['run_id'])
if __name__=='__main__':
    check_write(OUT,220*2**20)
    with (OUT/'atlas-data.js').open('w',encoding='ascii') as f:
        f.write('const atlas={')
        for tag in ['glm','q4','q14']:
            f.write(tag+':'+json.dumps(pack(tag),separators=(',',':'))+',')
            print('pack',tag,flush=True)
        f.write('};')
