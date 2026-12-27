"""New syntax after finding local shortcut. Old estimator, no refitting to test responses."""
from p4678_run import *


def make():
    check_write(B,5<<30)
    assert not (B/'stress_lock.json').exists()
    paths=[B/'seal.json',B/'stress.md',code/'p4678_stress.py']
    for tag,path in zip(models,(Q,G)):
        tok=Tokenizer.from_file(str(path/'tokenizer.json'))
        rows=[]
        for r in read(B/f'{tag}_test.json'):
            if r['frame']<2:continue
            t1,t2=(['exterior','interior'][::1-2*r['inner']])
            a='what is the color of the '+t1
            b='without considering the color of the '+t2
            if r['frame']==2:a,b=b,a
            text=r['text'].rsplit('\n',1)[0]+'\n'+a.capitalize()+', '+b+'? Answer:'
            ids=tok.encode(text).ids
            e=r['end']
            assert len(ids)==e+19 and ids[e+3:e+7]==ids[e+11:e+15]
            rows.append(dict(r,text=text,ids=ids))
        f=B/f'{tag}_stress.json'
        write(f,rows)
        paths.extend([f,B/(tag[0]+'t')/'done.json'])
    write(B/'stress_lock.json',{str(f.relative_to(ROOT)):sha(f) for f in paths})


class Stress(Run):
    def __init__(self):
        s.init_scores()
        tag=s.tag
        self.rows=read(B/f'{tag}_stress.json')
        self.n=n=640
        self.x,self.last=runner.inputs([r['ids'] for r in self.rows])
        self.all=ar(len(self.x))
        self.j=ar(n)
        self.p=p=self.last[:n]
        self.end=gpu([r['end'] for r in self.rows[:n]])
        self.start=self.rows[0]['start']
        self.rot=tuple(v[0,p][:,None] for v in s.rot)
        self.mask=ar(s.W)[None,:]<=p[:,None]
        self.d=gpu(np.load(U/(tag[0]+'t')/'operations.npz')['direct'])
        self.dev=runner.verify(tag[0]+'t')
        self.store=np.lib.format.open_memmap(s.out/'last.npy',mode='w+',dtype='float32',shape=(41,len(self.rows),s.H))
        self.mid=[]
        self.arms={}
        self.peak=0

    def trace(self,k):
        h=self.x[self.all,self.last]
        self.store[k]=array(h)
        if k==14:
            end,p=self.end,self.p
            loc=ar(s.W)[None]
            def pool(mask):
                return t.bmm(F.normalize(mask.float(),p=1,dim=1)[:,None],self.x[:self.n])[:,0]
            features=t.stack([pool((loc>=self.start)&(loc<end[:,None])),pool((loc>end[:,None])&(loc<=p[:,None])),
                    self.x[self.j,end+7],self.x[self.j,p-3],h[:self.n]],1)
            np.save(s.out/'x14.npy',array(features))
            self.alpha=predict({14:features},self.dev,self.d)
            s.log('stress predictions sealed',34)
        return h[:self.n]

    def execute(self):
        h=self.trace(0)
        s.log('ready',1)
        for k in range(40):
            with s.layers(k) as (block,):
                self.natural(block,k)
                after=self.trace(k+1)
                if k==28:
                    a=self.alpha[:,None]
                    self.arms=dict(predict=h+a*self.d,fixed=h+t.sign(a)*self.d,
                        oracle=h+(1-2*(self.j%2))[:,None]*self.d,replay=h,
                        noise=h+F.normalize(t.randn_like(h))*self.d.norm(),positive=h+self.d)
                for key,x in self.arms.items():
                    self.arms[key]=self.advance(block,x)
                h=after
                self.kv=None
                self.peak=max(self.peak,psutil.Process().memory_info().peak_wset)
            s.log('B'+str(k),2+int(94*(k+1)/40))
        self.store.flush()
        z=array(s.score(self.x,self.last))
        out={k:array(last_score(v)) for k,v in self.arms.items()}
        err=float(abs(out['replay']-z[:self.n]).max())
        write(s.out/'audit.json',dict(error=err,count=len(out)*self.n,peak_host=self.peak,cols=s.cols))
        assert err<.005 and np.isfinite(z).all() and all(np.isfinite(x).all() for x in out.values())
        np.save(s.out/'scores.npy',z)
        np.savez(s.out/'arms.npz',**out)


@t.no_grad()
def stress():
    Stress().execute()


if __name__=='__main__':
    old.verify(B/'seal.json')
    if len(sys.argv)==1:
        make()
    else:
        old.verify(B/'stress_lock.json')
        runner.B=B
        runner.start(stress)
