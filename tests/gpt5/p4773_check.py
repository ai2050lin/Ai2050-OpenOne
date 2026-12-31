"""Replay-independent arithmetic and per-item verification. Does not run the transformer."""
import p4773_stats as st
st.setup()
from p4773_stats import *
def verify():
    for path in R.glob('*seal.json'):
        for k,h in read(path).items():assert sha(ROOT/k)==h
    assert sha(src/'p4773_retry.py')=='31bfb28eae8414d52f713572559f66a319e72e55b4222090b360c222bc51df19'
    assert sha(M/'part0.npz')==L['source']
    train=np.load(M/'part0.npz');D=train['direct'][:,L['units']]
    for l in ['30','31']:
        ban=set()if l=='30'else set(nine+[3359,6090,1978,3024])
        grp,ctrl=L['b'+l];rank=train['rank'+l];amps=train['rms'+l]
        assert grp==[k for k in np.argsort(-rank)if k not in ban][:16]
        ban.update(grp)
        for t0,c in zip(grp,ctrl):
            assert c==next(k for k in np.argsort(abs(amps-amps[t0]))if k not in ban)
            ban.add(c)
    assert not len(tokerr)
    ref=[json.loads(v)for v in (old/'case_results.jsonl').read_text('utf8').splitlines()]
    assert (np.array([ref[r['source']]['winners'][0]for r in rr if r['task']=='replay'])==win[task=='replay',0]).all()
    stats={}
    for stage in ['main','cross','demo']:
        folder=R/stage
        for k,h in read(folder/'done.json').items():assert sha(folder/k)==h
        prefix=''if stage=='main'else stage+'_'
        lines=[json.loads(v)for v in (R/(prefix+'case_results.jsonl')).read_text('utf8').splitlines()]
        assert len(lines)==(2496 if stage=='main'else 512)
        if stage!='main':
            for i,r in enumerate(lines):
                x=r['ids'];y=lines[i^1]['ids']
                assert len(x)==len(y)==len(lines[i^2]['ids'])
                assert sum(u!=w for u,w in zip(x,y))==(1 if stage=='demo'else 2)
        for f in folder.glob('part*.npz'):
            b=int(f.stem[4:]);v=np.load(f)
            assert abs(v['proj'].sum(1)/v['preRMS']-np.c_[v['gate'][0],v['up'][0]]).max()<.001
            for tag in ['23','30']:
                assert abs(v['p'+tag].sum((1,2))-v['proj'][:,1+int(tag)*2]).max()<.001
                assert abs(v['mass'+tag].sum(2)-1).max()<.0001
            if stage=='main'and b==0:continue
            assert not len(v['changed'])and v['maxerr']<.03
            stats[str(f.relative_to(R))]=float(v['maxerr'])
            assert np.array_equal(v['ids'][:,0],v['ids'][:,1])
            ss=lines[b:b+512];tgt=tok[[voc.index(r['answer'])for r in ss]]
            assert np.array_equal([r['winners']for r in ss],v['ids'][:,:,0])
            assert np.array_equal([r['correct']for r in ss],v['ids'][:,:,0]==tgt[:,None])
            z=v['z'];p=v['predict'];G=v['gate'];U=v['up'];cfg=L['fit']
            assert abs(G/(1+np.exp(-G))*U-z[:,:,:2]).max()<.001
            assert abs((z[6]-cfg['mu'])/cfg['scale']@np.array(cfg['beta'])+cfg['average']-p).max()<1.e-5
            assert abs(D-v['direct']).max()<.00001
            assert not np.any(v['z30'][8,:,:16])and not np.any(v['z30'][9,:,16:])
            assert abs(v['z30'][10,:,:16]-v['z30'][0,:,:16]).max()<1.e-5
            y=v['option']*v['rms'][:,:,None]
            for mask,name in [(slice(0,9),'Nine'),(slice(9,25),'New'),(slice(25,41),'Ctl'),(slice(0,25),'Union')]:
                assert abs(y[:,0]-y[:,j('minus'+name)]-z[0,:,mask]@D[:,mask].T).max()<.001
                assert abs(y[:,j(name.lower())]-y[:,6]-(z[0,:,mask]-z[6,:,mask])@D[:,mask].T).max()<.001
            for name,factor in [('predict',1),('reverse',-1)]:
                assert abs(y[:,j(name)]-y[:,6]-factor*p@D[:,9:25].T).max()<.001
            assert abs(y[:,j('predictNine')]-y[:,j('nine')]-p@D[:,9:25].T).max()<.001
            right=np.array([voc.index(r['right'])for r in ss])
            e=y[:,:,0]-y[np.arange(len(ss)),:,right]
            assert abs(v['motion'][0,:,:,4].sum(1)-v['motion'][1,:,:,4].sum(1)-e[:,0]+e[:,6]).max()<.003
    print('replay and independent arithmetic passed',max(stats.values()))
def diagnostic():
    out={}
    for name,i in [('replay',idx[task=='replay']),('place',idx[task!='replay'])]:
        D=files[0]['direct'][:,9:25];right=np.array([voc.index(rr[k]['right'])for k in i]);coef=D[0]-D[right]
        pred=a['predict'][i]*coef/a['rms'][i,6,None];v=m[i,6]
        assert abs((v+pred.sum(1))*a['rms'][i,6]/a['rms'][i,j('predict')]-m[i,j('predict')]).max()<.001
        moved=sw[i,6]&~sw[i,j('predict')]
        def signs(x):return int(((x*m[i,0]>0)&(v*m[i,0]<0)&moved).sum())
        out[name]=dict(arms={h:dict(n=len(i),gold=int(ok[i,j(h)].sum()),changed=int(sw[i,j(h)].sum()),mae=float(err[i,j(h)].mean()),
            recovered=int((sw[i,6]&~sw[i,j(h)]).sum()),lost=int((~sw[i,6]&sw[i,j(h)]).sum())) for h in arms},
            recoveredPairSign=dict(total=int(moved.sum()),all=signs(v+pred.sum(1)),only7212=signs(v+pred[:,0]),
            without7212=signs(v+pred[:,1:].sum(1))),impact=abs(pred).mean(0).tolist())
        print(name,out[name]['recoveredPairSign'],out[name]['arms']['predict'])
    write(R/'diagnostic.json',out)
if __name__=='__main__':verify();diagnostic()
