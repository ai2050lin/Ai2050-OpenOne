"""Shared-worker, one GPU lease per model. Suffix interventions use the same natural prefix cache."""
from p4693_run import runner,s,t,ar,Cache,array,psutil,last_score,check,gpu,norm,resize,instrument,advance
from p4703_panel import *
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
        t.manual_seed(4703);t.set_float32_matmul_precision('highest')
        s.start=time.time()
        write(s.out/'plan.json',dict(tag=tag,start=time.strftime('%F %T'),seed=4703,seal=sha(R/'seal.json'),gpu=t.cuda.get_device_name(),torch=t.__version__,python=sys.version,transformers=s.tr.__version__,offline=True))
        s.log('init',0)
        try:
            cfg=s.tr.AutoConfig.from_pretrained(s.folder,local_files_only=True)
            with t.device('meta'):s.net=s.tr.AutoModelForCausalLM.from_config(cfg,dtype=t.float32,attn_implementation='sdpa').eval().requires_grad_(False)
            s.H=cfg.hidden_size
            run(doc)
            s.log('complete',100)
            write(s.out/'done.json',{f.name:sha(f)for f in s.out.iterdir()if f.is_file()})
        except Exception:
            (s.out/'error.log').write_text(traceback.format_exc(),'utf8')
            raise
class Local:
    # Changes the visibility of the two name tokens only for the query block under study.
    def __init__(self,kv,i,at,name,mode,v6=None,mid=None):
        self.kv,self.i,self.at,self.name=kv,i,at,name
        self.mode,self.v6,self.mid=mode,v6,mid
    def update(self,k,v,*args,**kwargs):
        self.v=v.transpose(1,2)
        ans=[]
        r=ar(len(self.i))[:,None]
        for dim,(orig,new)in enumerate(zip(self.kv,(k,v))):
            buf=orig[self.i]
            h=buf.transpose(1,2)
            if self.mode in ('both',('K','V')[dim]):
                h[r,self.name]=orig.transpose(1,2)[(self.i^1)[:,None],self.name]
            if dim and self.v6 is not None:h[r,self.mid]=self.v6
            h[r,self.at]=new.transpose(1,2)
            ans.append(buf)
        return tuple(ans)

def step(block,kv,rec,states,span,pos,mode,values=None,save=False):
    slot,mask,rot=span;name,six=pos
    outs=[]
    for st in range(0,len(rec),128):
        sl=slice(st,min(st+128,len(rec)))
        i=rec[sl];z=states[sl]
        cache=Local(kv,i,slot[sl],name[sl],mode,None if values is None else values[sl],six[sl])
        new=block(z,position_embeddings=tuple(v[sl]for v in rot),attention_mask=mask[sl],past_key_values=cache,use_cache=False)
        z.copy_(new)
        if save:outs.append(cache.v)
    if save:return t.cat(outs)
def energy(v):return v.square().flatten(1).sum(1)
def matched(v,ref):
    g=(energy(ref)/energy(v).clamp_min(1e-20)).sqrt()
    return v*g[:,None,None,None]
def cross(v,w):return (v*w).flatten(1).sum(1)
@t.no_grad()
def run(doc):
    rows=doc['rows'];n=len(rows)
    s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    rec=ar(n)[::2]
    name=gpu([r['lo']for r in rows])[rec,None]+ar(2)
    six=p[rec,None]-9+ar(6);last=p[rec,None]-3+ar(4)
    pos=(name,six)
    def info(a):return a,ar(s.W)[None,None,None,:]<=a[:,None,:,None],tuple(v[0,a]for v in s.rot)
    first=info(six);tail=info(last)
    depth=len(s.net.model.layers);errors={}
    assert depth==describe(s.tag)['blocks']
    paths={'from0':(0,'both'),'from8':(8,'both'),'from14':(14,'both'),'kOnly':(0,'K'),'vOnly':(0,'V')}
    # D changes only the name cache seen by the suffix. I changes only the regenerated V.
    plans={'baseReplay':(0,'native'),'direct':(1,'native'),
           'indirect':(0,'from0'),'joint':(1,'from0'),
           'naturalSix':(0,'natural'),'naturalPair':(1,'natural'),
           'late8':(0,'from8'),'late14':(0,'from14'),
           'key':(0,'kOnly'),'value':(0,'vOnly'),
           'wrong':(0,'matched'),'wrongJoint':(1,'matched'),
           'opposite':(0,'opposite'),'otherCueNorm':(0,'rescaled')}
    mids={};out={};records={};s.log('start',1)
    rel=ar(len(rec));alt=rel^1;wrong=(rel+32)%len(rec)
    for k in range(depth):
        if k in (0,8,14,26):
            check_write(R,2<<30)
            for label,(start,mode) in paths.items():
                if start==k:mids[label]=x[rec[:,None],six]
        # Technical negative control: pristine six-slot independent replay on one complete group.
        if k==0:replay=x[rec[:32,None],six[:32]]
        if k==14:out={key:x[rec[:,None],last]for key in plans}
        with s.layers(k) as (block,):
            mem=[]
            for st in range(0,n,32):
                part=x[st:st+32];cache=Cache()
                part.copy_(block(part,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                mem.append(cache.full)
            kv=tuple(t.cat(v)for v in zip(*mem))
            del mem,cache
            base=kv[1].transpose(1,2)[rec[:,None],six]
            natural=kv[1].transpose(1,2)[(rec^1)[:,None],six]
            clean=step(block,kv,rec[:32],replay,first,pos,'none',save=True)
            check(errors,'sixReplay',array((clean-base[:32])/(1+base[:32].abs())))
            ref=x[rec[:32,None],six[:32]]
            check(errors,'sixState',array((replay-ref)/(1+ref.abs())))
            vals={'native':base,'natural':natural}
            obs={}
            for label,state in mids.items():
                value=step(block,kv,rec,state,first,pos,paths[label][1],save=True)
                vals[label]=value
                if k==paths[label][0]:
                    check(errors,'noInstantV',array((value-base)/(1+base.abs())))
                delta=value-base
                true=natural-base
                obs[label]=array(t.stack([energy(delta),energy(true),cross(delta,true),cross(delta,delta[alt])],-1))
            records[str(k)]=obs
            if k>=14:
                delta=vals['from0']-base
                vals['matched']=base+matched(delta[wrong],delta)
                vals['opposite']=base+delta[alt]
                vals['rescaled']=base+matched(delta[alt],delta)
                for z in ['matched','rescaled']:
                    check(errors,'equalPower',array((energy(vals[z]-base)-energy(delta))/(energy(delta)+1e-8)),.005)
                for label,(direct,source) in plans.items():
                    step(block,kv,rec,out[label],tail,pos,'both'if direct else 'none',vals[source])
                ref=x[rec[:,None],last]
                check(errors,'replay',array((out['baseReplay']-ref)/(1+ref.abs())))
            del kv,vals,base,natural,clean,delta,true,value
        s.log('B'+str(k),int(1+96*(k+1)/depth))
    arr={key:array(last_score(v[:,-1]))for key,v in out.items()}
    arr['base']=array(s.score(x,p))
    check(errors,'end',arr['baseReplay']-arr['base'][::2])
    prev=np.load(prev02/s.tag[0]/'arms.npz')
    check(errors,'oldBase',arr['base']-prev['base'][2048:])
    check(errors,'oldS',arr['naturalSix']-prev['otherSix'])
    assert all(np.isfinite(v).all()for v in arr.values())
    np.savez(s.out/'arms.npz',**arr)
    np.savez(s.out/'trace.npz',**{a+'_'+b:v for a,d in records.items()for b,v in d.items()})
    write(s.out/'audit.json',dict(errors=errors,n=n,plans=plans,paths=paths))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:main(sys.argv[1])
