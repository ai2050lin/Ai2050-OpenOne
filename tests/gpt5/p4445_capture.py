"""P4445. Passive capture for the two pending P4440 runs. No new prompts.
The --archive-plan entry is tests/gpt5/run_routine_test.py, not this module.
Imports have no access to models, GPUs, prompts or observed fields.
"""
from contextlib import contextmanager,ExitStack
import json
import os
from pathlib import Path
import shutil
import numpy as np

SOURCES={
    'crossed':('p4440_phrase.py','e9f08524388725a19db8e35f903c3995f6e79032543c311374125db954469763',
               '82f3f2990dffb58d88bb87f5098b3de431952e02b73355f963030a9f555675f2'),
    'path':('p4440_path.py','d46194c2cf74e9c14eece99044e0d26dcac6b86bb69cbbb49d096cbb2aa8b1ef',
            'bfc556002aafc8a65fe129461f73e2b721f57d08cc88c3797f636f4464ab3dc1')
}
PARENT='routine-run-ha0p98yt-1797613840603485300'
PARENT_MANIFEST='c354fa29043f53952cc55d30f5797fbe35f35148b6c0e7469a8c2f9a4ec0cf9f'
FEATURES=('gate','up','product')
RESIDUAL=('post','input','write','output')
LAYERS=(34,39)
HIDDEN=5120
MID=17408

def require(value,why):
    if not value:
        raise ValueError(why)

def identity(stage,cfg,cases):
    require(len(cfg['units'])==len(set(cfg['units']))==51 and
            all(isinstance(k,int) and 0<=k<MID for k in cfg['units']),'unit IDs')
    ids=[r['case_id'] for r in cases]
    require(len(set(ids))==len(ids) and all(r['pos'][-1]==len(r['ids'])-1 for r in cases),
            'ambiguous row IDs or answer location')
    if stage=='crossed':
        require(len(ids)==168,'crossed panel')
        return ids,['natural'],8
    a=cfg['arms']
    require(stage=='path' and len(ids)==24 and len(a)==len(set(a))==17
            and a[0]=='sham' and a[-1]=='repeat','masked arms')
    return ids,list(a),4

def raw_bytes(rows,arms):
    return 2*rows*arms*(len(RESIDUAL)*2*HIDDEN+len(FEATURES)*(51+MID))

def as_float(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32)

def to_bits(x):
    # Reference IEEE binary32 to BF16 round-nearest-even for finite values.
    u=np.asarray(x,dtype=np.float32).view(np.uint32)
    return ((u+np.uint32(0x7fff)+((u>>16)&1))>>16).astype(np.uint16)

def verify(values):
    require(set(values)==set(FEATURES+RESIDUAL),'missing or extra field')
    for key,value in values.items():
        require(value.dtype==np.uint16 and value.ndim==3 and np.isfinite(as_float(value)).all(),
                'invalid BF16 field '+key)
    for fields in (FEATURES,RESIDUAL):
        require(len({values[k].shape for k in fields})==1,'misaligned fields')
    require(values['post'].shape[:2]==values['gate'].shape[:2],'different arm/row layout')
    with np.errstate(invalid='raise',over='raise'):
        product=to_bits(as_float(values['gate'])*as_float(values['up']))
        output=to_bits(as_float(values['post'])+as_float(values['write']))
    for key,v in [('product',product),('output',output)]:
        require(np.array_equal(v,values[key]),'BF16 replay mismatch '+key)
    if values['post'].shape[0]>1:
        for key,x in values.items():
            require(np.array_equal(x[0],x[-1]),'sham/repeat mismatch '+key)

class Capture:
    """Install on actual module boundaries. Never replace any output."""
    def __init__(self,ids,arms,batch,units,hidden=HIDDEN,mid=MID):
        self.ids=list(ids)
        self.arms=list(arms)
        self.batch=batch
        self.units=list(units) if units is not None else None
        self.hidden=hidden
        self.mid=mid
        self.parts={k:[] for k in FEATURES+RESIDUAL}
        require(len(set(ids))==len(ids)>0 and len(set(arms))==len(arms)>0 and
                batch>0 and len(ids)%batch==0,'layout')
        if self.units is not None:
            require(len(set(self.units))==len(self.units)>0 and
                    all(0<=u<mid for u in self.units),'unit layout')

    def collect(self,k,tensor):
        import torch
        width=self.mid if k in FEATURES else self.hidden
        require(tensor.dtype==torch.bfloat16 and tensor.ndim==3 and tensor.shape[1]>=1 and
                tensor.shape[0]==len(self.arms)*self.batch and tensor.shape[2]==width,'capture shape '+k)
        # Last position is valid under the parent's fixed right alignment.
        x=tensor.detach()[:,-1,:]
        if self.units is not None and k in FEATURES:
            x=x[:,self.units]
        a=x.contiguous().view(torch.uint16).cpu().numpy().copy()
        self.parts[k].append(a.reshape(len(self.arms),self.batch,-1))

    @contextmanager
    def hooks(self,layer):
        def norm(mod,args,y):
            self.collect('post',args[0])
            self.collect('input',y)
        def act(mod,args,y):
            self.collect('gate',y)
        def up(mod,args,y):
            self.collect('up',y)
        def down(mod,args,y):
            self.collect('product',args[0])
            self.collect('write',y)
        def after(mod,args,y):
            self.collect('output',y)
        with ExitStack() as stack:
            for obj,fn in ((layer.post_attention_layernorm,norm),(layer.mlp.act_fn,act),
                           (layer.mlp.up_proj,up),(layer.mlp.down_proj,down),(layer,after)):
                stack.callback(obj.register_forward_hook(fn).remove)
            yield

    def finish(self):
        require(all(len(p)==len(self.ids)//self.batch for p in self.parts.values()),'missing or repeated forward')
        values={k:np.concatenate(v,axis=1) for k,v in self.parts.items()}
        verify(values)
        return values

def write_block(work,level,cap,save,sha):
    name=f'gate_b{level}.npz'
    data=cap.finish()
    dest=work/name
    with dest.open('xb') as f:
        np.savez_compressed(f,**data)
    with np.load(dest,allow_pickle=False) as back:
        require(set(back.files)==set(data) and all(np.array_equal(back[k],a) for k,a in data.items()),
                'field serialization drift')
    index=dict(path=name,sha256=sha(dest),bytes=dest.stat().st_size,raw_bytes=sum(x.nbytes for x in data.values()),
               shapes={k:list(x.shape) for k,x in data.items()},block=level,
               units='all' if cap.units is None else cap.units)
    save(work/f'gate_b{level}.json',dict(**index,case_ids=cap.ids,arms=cap.arms))
    return index

def crosscheck(work):
    # Independent parent hooks: down input at B34, then the last answer after B39.
    with np.load(work/'crossed_native.npz',allow_pickle=False) as p, \
            np.load(work/'gate_b34.npz',allow_pickle=False) as c:
        require(np.array_equal(p['b34'],c['product'][0]),'B34 product order mismatch')
    with np.load(work/'crossed_states_40.npz',allow_pickle=False) as p, \
            np.load(work/'gate_b39.npz',allow_pickle=False) as c:
        require(np.array_equal(p['states'][0,:,-1],c['output'][0]),'B39 answer order mismatch')

def verified_parent(parent,inventory):
    from deploy.test_archive_client import digest
    body={k:v for k,v in parent.items() if k not in ('readback_verified','receipt_sha256')}
    require(parent['run_id']==PARENT==inventory['run'] and parent['manifest_sha256']==PARENT_MANIFEST and
            parent['plan_sha256']==inventory['plan'] and parent['artifacts']==inventory['artifacts'] and
            digest(body)==parent['receipt_sha256'] and not parent['missing_core_roles'] and
            parent['archive_state']=='server_verified' and parent['readback_verified'] is True,
            'P4440 full readback required')

def validate_entry(protocol,check,review,stage,script,questions,work):
    from deploy.test_archive_client import digest,file_sha
    src,code,q=SOURCES[stage]
    require(check['plan_sha256']==digest(protocol) and check['preflight_id'] and
            review['archive_state']=='pending' and review['server_run_id'].startswith('routine-'+work.name+'-')
            and Path(review['scratch']).resolve()==work,'requires registered run')
    require(protocol['entrypoint_sha256']==file_sha(script)==review['sha256']['script'] and
            file_sha(questions)==q==protocol['questions_file_sha256']==review['sha256']['questions'],
            'immutable input mismatch')
    require(protocol['acquisition']['capture']['p4445']['parent_code']==code and
            protocol['acquisition']['capture']['p4445']['parent_script']==src,'parent entrypoint')
    return src,code

def run():
    from deploy.test_archive_client import ROOT,save,file_sha
    from deploy.storage_policy import check_write
    from shared.dist_protocol.mechanism_trace import GpuLease
    from tools.provenance import provenance
    import importlib.util
    def read(p):
        return json.loads(p.read_text(encoding='utf8'))
    here=ROOT/'tests/gpt5'
    work=Path(os.environ['AI2050_TEST_WORK_DIR']).resolve(strict=True)
    questions=Path(os.environ['AI2050_TEST_QUESTIONS']).resolve(strict=True)
    record=questions.parent
    require(__debug__ and work==Path.cwd().resolve() and Path(__file__).resolve()==record/'test.py',
            'routine runner only, asserts required')
    check_write(work,4*2**30)
    protocol=read(record/'protocol.json')
    check=read(record/'preflight.json')
    review=read(record/'review.json')
    q=read(questions)
    cfg=q['design']
    stage=cfg['stage']
    src,code=validate_entry(protocol,check,review,stage,record/'test.py',questions,work)
    parent=read(here/'result/p4443/p4440-readback.json')
    verified_parent(parent,read(here/'result/p4443/p4440-inventory.json'))
    require(file_sha(here/src)==code,'original test changed')
    ids,names,batch=identity(stage,cfg,q['cases'])
    report_files=[]
    def include(name,role='native_field'):
        report_files.append(dict(path=name,role=role,retention='important'))
        save(work/'artifacts.json',dict(schema='research_test_files.v1',files=report_files))
    shutil.copyfile(here/src,work/src)
    require(file_sha(work/src)==code,'copied entrypoint changed')
    include(src,'script')
    spec=importlib.util.spec_from_file_location('frozen_p4440',work/src)
    base=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    import torch
    base.t=torch
    records=[]
    class Stream(base.Stream):
        @contextmanager
        def block(self,level):
            with super().block(level) as layer:
                if level not in LAYERS:
                    yield layer
                    return
                cap=Capture(ids,names,batch,cfg['units'] if level==34 else None)
                with cap.hooks(layer):
                    yield layer
                check_write(work,512*2**20)
                item=write_block(work,level,cap,save,file_sha)
                records.append(item)
                include(item['path'])
                include(f'gate_b{level}.json','reproducibility')
                base.log('captured',len(records),2)
    with GpuLease(),torch.inference_mode():
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>11*2**30,'insufficient free CUDA memory')
        base.log('start',0,1)
        torch.manual_seed(4440)
        engine=Stream(q['snapshot'])
        require(engine.cfg.model_type=='qwen3' and engine.width==HIDDEN and engine.cfg.intermediate_size==MID
                and engine.H==40 and len(engine.layers)==40,'unexpected architecture')
        report,files=base.evaluate(engine,q['cases'],cfg)
        for k in files:
            include(k)
        if stage=='crossed':
            crosscheck(work)
            for field in read(work/'local-fields.json')['files']:
                path=work/field['name']
                require(path.resolve().parent==work and file_sha(path)==field['sha256'],'legacy fields drift')
                include(field['name'])
        require([r['block'] for r in records]==list(LAYERS) and
                sum(r['raw_bytes'] for r in records)==raw_bytes(len(ids),len(names)),'missing captures')
        report['p4445_capture']=dict(stage=stage,passive=True,records=records,
                order='arm,case,coordinate at last non-padding answer cue; raw uint16 BF16 codes',
                limits='Exposed. No weight change, unique-address inference or restored model. No pooling across stages.')
        report['provenance']=provenance(model_path=ROOT/'models/hf/Qwen3-14B',seed=4440,tool='p4445_capture')
        save(work/'conclusion.json',report)
        base.log('done',1,1)

if __name__=='__main__':
    run()
