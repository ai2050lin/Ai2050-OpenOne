"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4706_panel import *
from research_models import run_serial
from pathlib import Path
import traceback
def main(tag):
    check_write(R,5<<30)
    old.verify(R/'seal.json')
    s.tag=tag;s.folder=MODELS[tag]
    s.out=R/tag[0]
    doc=read(R/f'{tag}.json')
    assert doc['model']==describe(tag)
    s.cols=doc['colors']
    s.index=read(s.folder/'model.safetensors.index.json')['weight_map']
    with s.GpuLease():
        s.out.mkdir()
        t.manual_seed(4706);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4706,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            s.init_scores()
            checkers={}
            run(doc['train']+doc['rows'],'test',checkers,0,29,doc)
            calibration(doc['cal'])
            for i in range(3):
                run([r for r in doc['three'] if r['fam']==i],'tri'+str(i),checkers,34+22*i,22,doc)
            write(s.out/'audit.json',checkers)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise

from p4703_run import step,energy
import importlib

from p4706_predict import forecast
from p4705_run import equal,norm6,roi
@t.no_grad()
def calibration(rows):
    x,p=runner.inputs([r['ids']for r in rows])
    n=len(s.net.model.layers)
    for i in range(n):
        with s.layers(i)as(block,):
            x=block(x,position_embeddings=s.rot,use_cache=False)
        if i%8==0:s.log('cal B'+str(i),29+i*5//n)
    np.save(s.out/'cal.npy',array(s.score(x,p)))

def binary(base,pending,alt,errors,k):
    raw=pending['S']-base
    length=t.minimum(norm6(raw),norm6(pending['U']-base))
    twin=ar(len(base))^2
    m=t.minimum(length,length[twin])
    orig=equal(raw,length,errors)
    paired=equal(raw,m,errors)
    stats=t.stack([length,m,norm6(paired),norm6(raw),norm6(alt-base),
           (paired*paired[twin]).flatten(1).sum(1)],1)
    values=dict(base=base,goal=alt)
    for code,d in [('S',orig),('A',paired),('B',paired[twin])]:
        for sign,a in [('p',1),('m',-1)]:values[code+sign]=base+.10*a*d
    return values,stats

def features(x,k,ii,nm,slot,doc,errors):
    pos=t.cat((nm,slot[:,:1]-1,slot),1)
    z=t.nn.functional.normalize(x[ii[:,None],pos],dim=-1)
    z=t.cat((z,z[:,:2]-z[:,2:4]),1).transpose(0,1)
    grams=array(z[:,:512]@z.transpose(1,2))
    ids=np.array([r['index']for r in doc['train']])
    prev=np.load(prev04/s.tag[0]/f'gram{k}.npy',mmap_mode='r')
    check(errors,'gram',grams[:11,:,:512]-prev[:,ids][:,:,ids])
    np.save(s.out/f'g{k}.npy',grams)
@t.no_grad()
def run(rows,track,errors,begin,span,doc):
    tri=track!='test';n=len(rows)
    x,p=runner.inputs([r['ids']for r in rows])
    ii=ar(n)
    if tri:
        assert n==1152
        nm=gpu([r['loc'] for r in rows])
        nm=(nm[:,:,None]+ar(2)).flatten(1)
        alt=ii//3*3+(ii+1)%3
        rev=ii//3*3+(ii+2)%3
        modes=['V','inv']
        plans=modes+['base','goal','back']
    else:
        assert n==1024
        nm=t.cat([gpu([r[name]for r in rows])[:,None]+ar(2)for name in ('lo','reflo')],1)
        alt=ii^1
        modes=['S','U']
        plans=['base','goal']+[k+a for k in 'SAB' for a in 'pm']
    slot=p[:,None]-9+ar(6);last=p[:,None]-3+ar(4)
    pos=nm[:,:2],slot
    tail=last,ar(s.W)[None,None,None,:]<=last[:,None,:,None],tuple(v[0,last]for v in s.rot)
    mids={a:x[ii[:,None],slot]for a in modes}
    depth=len(s.net.model.layers)
    assert depth==describe(s.tag)['blocks']
    trace=[]
    s.log(track,begin)
    for k in range(depth):
        if k%8==0:check_write(R,3<<30)
        if not tri and k in (0,8,14):features(x,k,ii,nm,slot,doc,errors)
        if k==14 and not tri:
            forecast(s.tag,doc,s.out)
            s.log('forecast_locked',10)
            x=x[512:].clone();p=p[512:];n=512;ii=ar(n);alt=ii^1
            slot=slot[512:];last=last[512:];nm=nm[512:]
            pos=nm[:,:2],slot
            tail=last,ar(s.W)[None,None,None,:]<=last[:,None,:,None],tuple(v[0,last]for v in s.rot)
            mids={key:h[512:].clone()for key,h in mids.items()}
        if k==14:out={key:x[ii[:,None],last]for key in plans}
        with s.layers(k)as(block,):
            att=block.self_attn
            assert att.o_proj.bias is None
            if k>=14:
                pending={code:att.v_proj(block.input_layernorm(h)).view(n,6,-1,att.head_dim)for code,h in mids.items()}
            mem=[]
            batch=96 if tri else 64
            for st in range(0,n,batch):
                sl=slice(st,st+batch);part=x[sl];cache=Cache()
                z=[]
                handle=att.register_forward_hook(lambda mod,args,out:z.append(out[0][:,-10:-4].clone()))
                try:new=block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False)
                finally:handle.remove()
                mem.append(cache.full)
                if tri or n==512 or st>=512:roi(block,part,cache.full,nm[sl],slot[sl],z[0],errors,mids,st,tri)
                part.copy_(new)
            kv=tuple(t.cat(v)for v in zip(*mem))
            del mem,cache
            if k>=14:
                base=kv[1].transpose(1,2)[ii[:,None],slot]
                if tri:
                    vals=dict(pending,base=base,goal=base[alt],back=base[rev])
                else:
                    vals,stats=binary(base,pending,base[alt],errors,k)
                    trace.append(array(stats))
                for code in plans:step(block,kv,ii,out[code],tail,pos,'none',vals[code])
                del pending,vals
            del kv
        if k%2==1:s.log(track+' B'+str(k),begin+int(span*(k+1)/depth))
    data={a:array(last_score(h[:,-1]))for a,h in out.items()}
    data['natural']=array(s.score(x,p))
    check(errors,'base',data['base']-data['natural'])
    if not tri:data['trace']=np.stack(trace)
    assert all(np.isfinite(v).all()for v in data.values())
    np.savez(s.out/f'{track}.npz',**data)

if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
