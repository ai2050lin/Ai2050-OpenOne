"""P4466. Collect only missing B34 gate products at valid prefix positions."""
import os,hashlib,time,csv,traceback
import p4465_predict as prev
import p4465_tangent as tangent
from p4465_predict import (np,m,r,u,j,c,a,src,host,cap,Path,need,parent,HERE,save,file_sha,read,check_write,
    validate_plan,runtime_identity,digest,GpuLease,color,f64,rms,HUES)
BASE=prev.BASE.parent/'p4466'
ROOT=BASE/'keys'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
REF='dca1d8456e70480a0136f49f8c770dfdfddda33a4158d85b0b4d6b4fc1d53ab7'
NINE=j.NINE
RULE=('P4466 development only. Reuse all P4464/65 Qwen input, final products and full hs34. Fill '
 'missing 17408 product vectors of nonfinal tokens at block 34 only; no resampling, no decoder or new '
 'question. Verify final vectors, all valid 9998 values and hs35 with original native artifacts. '
 'Index exact native BF16 nonfinal rows by identical values only, map every occurrence. '
 'Recover 23 same-colour same-part P4464 pairs unchanged for subsequent local screening. '
 'No edit, no label-based selection except old stability and pair labels. No response fit on this step. '
 'CUDA SDPA BF16 seed4440 pad64 batch8, max 900s, disk 7GiB, host>=9GiB GPU>=12GiB.')
def pairs(q):
    sel=j.panel(q)
    rows=q['cases']
    endpoints=[]
    for k in range(0,len(sel['indices']),2):
        if sel['groups'][k]!='species':continue
        b,d=sel['indices'][k:k+2]
        x,y=rows[b],rows[d]
        if x['name']!='common' or x['order']!='NP' or x['form']!=0:continue
        need(x['field']==y['field'] and x['gold']==y['gold']!=7 and b%16<2 and d%16<2,'equal')
        endpoints.extend([b,d])
    need(len(set(endpoints))==len(endpoints)==46,'pairs')
    families=sorted(set(rows[i]['family'] for i in endpoints))
    guards=[i for i,x in enumerate(rows) if x['family'] not in families]
    return dict(endpoints=endpoints,families=families,guards=guards)
def design():
    need(file_sha(prev.BASE/'checks.json')==REF and read(prev.BASE/'checks.json')['verified'],'checks')
    q=c.prior();sel=pairs(q)
    pl=m.base_plan(__file__,[Path(prev.__file__),Path(tangent.__file__),Path(r.__file__),Path(u.__file__),Path(j.__file__)],
        'P4466 双名称地址筛查所缺的 B34 非末位乘积','检查局部修改在物名、部位及全部前缀上的外溢。',
        '已存完整输入足够精确复原 B34 的激活，补足原先缺少的前缀键。',
        '只运行 B34，输入用上轮保存的原生精度全前缀，按精确值去重并保留所有出现索引。',
        '同一前缀可能存在批形和位置差异，禁止按文本盲合并。',RULE,'p4466-keys',2048,q,sel,
        dict(layers=[34,35],readouts=['answer','noun'],batch=8,pad=64,targets=['B34/U9998'],
        boundary='B34 MLP pre-down, all valid positions. Native replay only.'),dict(prior=REF,pairs=digest(sel)))
    pl['acquisition']['inputs_sha256']=digest([x['ids'] for x in q['cases']])
    pl['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(pl)
    return pl,q,sel
def verify_data():
    prev.verify_data()
    idx=read(prev.D/'index.json')
    need(file_sha(prev.D/'index.json')==read(prev.BASE/'verification.json')['runs']['p4465_predict']['index']
         and idx['files']==src.inventory(prev.D),'prior')
    host.reviewed(read(prev.PLAN),prev.ROOT,read(prev.PF)['preflight_id'])
def run(q,s):
    os.environ.update(CUDA_CACHE_DISABLE='1',USE_PYTORCH_KERNEL_CACHE='0')
    import torch as t
    t.manual_seed(4440)
    rows=q['cases']
    full=prev.cohort(q)
    y=u.source('B34','product')
    before=np.load(prev.D/'natural35.npy',mmap_mode='r')
    with np.load(prev.D/'origin.npz') as f:anchor=f['z']
    ix=np.full((2048,64),-1,np.int32)
    ids={}
    count=0
    with t.no_grad():
        old,net,log=tangent.startup(q,D,900)
        with net.block(34) as layer,(D/'prefix.u16').open('xb') as dest:
            captures=[]
            def hook(_,args):captures.append(old.bits(args[0]))
            with layer.mlp.down_proj.register_forward_pre_hook(hook):
                for n in range(0,2048,256):
                    hs=t.from_numpy(tangent.full34(full,range(n,n+256))).view(t.bfloat16).cuda()
                    for i,x in enumerate(hs.split(8)):
                        k=n+8*i
                        b=slice(k,k+8)
                        _,mask,rot,_=old.inputs(net,rows[b])
                        post=old.apply(layer,x,mask,rot)
                        need(np.array_equal(old.bits(post),before[b]),'hs35')
                        z=captures.pop()
                        need(np.array_equal(z[:,-1],y[b]) and np.array_equal(z[:,:,9998],anchor[b]),'products')
                        for j0,item in enumerate(rows[b]):
                            for p0 in range(64-len(item['ids']),63):
                                val=z[j0,p0]
                                key=hashlib.sha256(val).digest()
                                if key not in ids:
                                    ids[key]=len(ids)
                                    dest.write(val.tobytes())
                                ix[k+j0,p0]=ids[key];count+=1
                    log('B34',n+256,2048)
        np.save(D/'prefix_map.npy',ix,allow_pickle=False)
        save(D/'counts.json',dict(occurrences=count,unique=len(ids),reused_last=len(y),positions=count+len(y)))
        log('done',2048,2048)
def prefix():
    n=read(D/'counts.json')['unique']
    return np.memmap(D/'prefix.u16',dtype=np.uint16,mode='r',shape=(n,17408))
def score(q,s,first):
    out=read(D/'counts.json')
    z=prefix()
    ix=np.load(D/'prefix_map.npy')
    need(z.nbytes==(D/'prefix.u16').stat().st_size and len(np.unique(ix))==len(z)+1,'unique')
    with np.load(prev.D/'origin.npz') as f:anchor=f['z']
    table=[]
    for i,x in enumerate(q['cases']):
        vals=ix[i][ix[i]>=0]
        need(len(vals)==len(x['ids'])-1 and np.array_equal(z[vals,9998],anchor[i,-len(x['ids']):-1]),'anchor')
        table.append(dict(case_id=x['case_id'],name=x['name'],symbol=x['symbol'],family=x['family'],field=x['field'],
                          prefix=len(vals),first=int(vals[0]),last=int(vals[-1])))
    need(sum(x['prefix'] for x in table)==out['occurrences'],'occurrences')
    return dict(**out,pairs=len(s['endpoints'])//2,guard_rows=len(s['guards']),target_families=len(s['families'])),table,[]
def main(args):
    if args.action=='check':BASE.mkdir(exist_ok=True)
    prev.run_main(args,ROOT,design,run,score,verify_data,7)
if __name__=='__main__':main(src.arguments())
