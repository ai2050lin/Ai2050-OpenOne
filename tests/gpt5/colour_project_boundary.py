"""Read only approved original rows and verify the native last-block endpoints."""
from collections import defaultdict
from zipfile import ZipFile
import hashlib
import math
import numpy as np
import torch
from safetensors import safe_open
from colour_write_gain import OUT,RAW,read,save,file_sha
from colour_community_fields import MODEL,bits
from epithet_wording_repeat import WORK,RECT_WORK,ARC,RECT

def weights(plan):
    from shared.dist_protocol.natural_register_runner import snapshot
    snap=snapshot(MODEL);assert snap==plan['acquisition']['model_snapshot']
    name='model.layers.39.mlp.down_proj.weight'
    mapping=read(MODEL/'model.safetensors.index.json')['weight_map']
    assert 'model.layers.39.mlp.down_proj.bias' not in mapping
    with safe_open(MODEL/mapping[name],framework='pt',device='cpu') as source:
        t=source.get_tensor(name)
    assert t.dtype==torch.bfloat16 and tuple(t.shape)==(5120,17408)
    ident=dict(snapshot=snap,tensor=name,shape=list(t.shape),dtype='bfloat16',bias=False,
        tensor_sha256=hashlib.sha256(memoryview(t.view(torch.uint16).numpy()).cast('B')).hexdigest(),shard=mapping[name])
    return t.to(torch.float64).numpy(),ident

def selected_rows(z,member,req,out=None,native=None):
    with z.open(member+'.npy') as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        start=f.tell();stride=math.prod(shape[1:])*dtype.itemsize
        assert not fortran
        if member!='ids':assert dtype==np.uint16 and shape[1:]==((17408,) if member=='a' else (5120,))
        for row,i,key in sorted(req):
            assert 0<=row<shape[0]
            f.seek(start+row*stride);v=np.frombuffer(f.read(stride),dtype=dtype)
            if member=='ids':assert str(v[0])==key
            elif member=='a':assert np.array_equal(v,native[i])
            else:out[i]=v

def measure(cases,ids,native,W):
    h=read(OUT/'history.json')['parents']
    src={h[d.name]['run']:(w,h[d.name]) for d,w in [(ARC,WORK),(RECT,RECT_WORK)]}
    req=defaultdict(list)
    for i,k in enumerate(ids):
        r=cases[k]['original'];req[r['run'],r['file']].append((r['row'],i,r['source_case']))
    manifest=read(RAW/'sources.json')['shards'];assert len(req)==len(manifest)
    post=np.empty((len(ids),5120),'u2');y=np.empty_like(post)
    for shard in manifest:
        rid,n=shard['run'],shard['file'];w,parent=src[rid];rs=req[rid,n]
        assert len(rs)==shard['selected'] and file_sha(w/n)==parent['files'][n]==shard['source_sha']
        with ZipFile(w/n) as zipfile:
            for member in ('ids','a','post','y'):
                selected_rows(zipfile,member,rs,{'post':post,'y':y}.get(member),native)
    np.savez_compressed(OUT/'native-endpoints.npz',ids=ids,post=post,y=y)
    per=[];replay=lambda a:torch.from_numpy(a).to(torch.bfloat16).float().numpy()
    for first in range(0,len(ids),96):
        sl=slice(first,first+96);pa,ya=bits(post[sl]),bits(y[sl])
        wa=bits(native[sl]).astype('f8')@W.T
        yhat=replay(pa+replay(wa));ey=yhat.astype('f8')-ya
        diff=ya.astype('f8')-pa
        for j,k in enumerate(ids[sl]):
            per.append(dict(case=k,equal=int(np.count_nonzero(ey[j]==0)),max_abs=float(max(abs(ey[j]))),
                relative=float(np.linalg.norm(ey[j])/np.linalg.norm(ya[j])),
                observed_write_norm=float(np.linalg.norm(diff[j])),unrounded_write_norm=float(np.linalg.norm(wa[j])),
                response_difference_rmse=float(np.linalg.norm(wa[j]-diff[j])/np.sqrt(5120))))
    exact=sum(q['equal'] for q in per);worst=max(per,key=lambda q:q['relative'])
    return per,dict(endpoints=len(ids),coordinates=post.size,equal=exact,all_equal=sum(q['equal']==5120 for q in per),
        max_abs=max(q['max_abs'] for q in per),max_relative=worst['relative'],worst=worst['case'],
        passed=bool(len(ids)==1152 and exact/post.size>=.999 and worst['relative']<=.001),
        direct_down_hook=False,missing='原运行保存了加法前后 BF16 残差及下投影输入；下投影输出在 BF16 加法之前的独立钩子值未保存。')
