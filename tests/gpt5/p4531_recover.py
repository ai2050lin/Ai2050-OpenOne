"""Read-only recovery of three NPY 1.0 files with numpy-scalar shape repr."""
import p4524_base
from p4531_capture import *
FAILED31=N31;N31=R31/'recovered'
def arr31(key):
    path=D31/(key+'.npy')
    if key not in ('span0','span12','span20'):return np.load(path,mmap_mode='r')
    with path.open('rb')as h:head=h.read(128)
    expected=b"{'descr': '<u2', 'fortran_order': False, 'shape': (np.int64(47980), 5120), }"
    need(head[:10]==bytes.fromhex('934e554d505901007600') and head[10:].strip()==expected,'header')
    need(path.stat().st_size==128+47980*5120*2,'exact size')
    return np.memmap(path,mode='r',offset=128,shape=(47980,5120),dtype='<u2')
def raw31():
    ix=read(D31/'index.json');p=read(FAILED31/'offline_plan.json')
    need(ix['state']=='failed'and 'malformed node or string' in ix['error'] and '47980' in ix['error'],'specific failure')
    need(digest(p)==ix['plan']==file_sha(FAILED31/'offline_plan.json')and p['parent']==HASH31 and
          all(file_sha(HERE/k)==v for k,v in p['code'].items()) and p['inputs']=={'material':check31(M31)},'plan')
    need(ix['files']==src.inventory(D31),'files')
    return file_sha(D31/'index.json')
def recover31(q,log):
    receipt=raw31();m=sites31();docs=docs31();offsets=offsets31(docs)
    r=read(D31/'replay.json');rt=read(D31/'runtime.json')
    need(read(FAILED31/'offline_plan.json')['snapshot']==q['snapshot'] and rt['offline']and rt['runtime']==b.runtime_identity()and rt['plan']==file_sha(FAILED31/'offline_plan.json'),'identity')
    need(len(r['states'])==35 and r['count']==8208 and r['anchors']==786 and offsets[-1]==47980,'field')
    ori=m['origin'];anchors=panel28(M30)['used'];cases=[];rows=[]
    for l,h in enumerate(r['states']):
        ref=fetch30(ori,l)
        need(hashlib.sha256(ref.tobytes()).hexdigest()==h,'old states')
        if l in STATES31:
            span=arr31(f'span{l}')
            need(np.array_equal(span[offsets[1:]-1],ref[:,0]),'span')
            for j in range(0,len(span),512):need(np.isfinite(B17(span[j:j+512])).all(),'numeric')
            if l==0:
                ids=np.concatenate([v['ids'][v['start']:v['pos'][0]+1]for v in docs])
                _,idx,inv=np.unique(ids,return_index=True,return_inverse=True)
                for j in range(0,len(span),512):need(np.array_equal(span[j:j+512],span[idx[inv[j:j+512]]]),'token')
        cases.append(dict(layer=l,digest=h,prompts=len(docs),positions=4))
        if l%5==0:log('h'+str(l),l+1,39)
    for l in HEADS31+GATES31:
        for k in (['head']if l in HEADS31 else ['gate','up','z']):
            x=arr31(f'b{l}_{k}')
            need(x.shape==(8208,5120 if k=='head'else 17408)and x.dtype==np.uint16,'shape')
            anchor=l!=20 and k in ('head','z')
            if anchor:need(np.array_equal(x[anchors],blocks30(l)[0][k]),'old native')
            for j in range(0,len(x),512):need(np.isfinite(B17(x[j:j+512])).all(),'numeric')
            rows.append(dict(layer=l,site=k,width=x.shape[1],rows=len(x),overlap=len(anchors) if anchor else 0))
        log('B'+str(l),35+list(HEADS31+GATES31).index(l)+1,39)
    return dict(receipt=receipt,prompts=len(docs),tokens=int(offsets[-1]),boundaries=35,positions=4,anchors=len(anchors),
        limit='Original run failed at post-write span NPY header parsing. Payload unchanged. Exact allow-listed header and lengths only. No GPU rerun, no blind samples or causal estimates.'),cases,rows
if __name__=='__main__':
    stage31(N31,recover31,dict(failed=file_sha(D31/'index.json'),decision='Accept only intact replay, verified old states and anchor outputs plus exact payload lengths and span endpoints. Read-only. Never execute array header.'),[M31],['p4531_capture.py'])
