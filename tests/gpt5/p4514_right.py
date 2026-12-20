"""Repair a failed negative control by making every input begin at physical column zero."""
from p4514_within import *
RIGHT=BASE14/'right';RD=RIGHT/'local'
def materials14(q):
    p,idx,m=old14(q)
    items=[];orig=[]
    for s,key in enumerate(['p4477_flower','p4478_flower','p4478_fruit','same_flower','same_fruit']):
        root=p[key.split('_')[0] if s<3 else 'p4478']
        rows=[v for v in read(root/'questions.json')['cases'] if v['stage']=='main']
        if s<3:ids=idx[key]
        else:
            lookup={(v['taxon'],v['name'],v['order']):i for i,v in enumerate(rows) if v['panel']=='same' and v['field']==key[5:]}
            ids=np.array([lookup[(r['taxon'],r['name'],a)] for r in grid14(q)['terms'] for a in ['NP','PN']])
        a=[rows[i] for i in ids];need(len(a)==680,'rows')
        need(len({tuple(v['ids'][:v['pos'][1]+1]) for v in a[1::2]})==1,'prefix')
        if s==3:need(np.array_equal(np.array([v['gold'] for v in a]).reshape(85,-1),np.tile(grid14(q)['y'][:,None],(1,8))),'same')
        items.extend(a);orig.append(np.load(root/'main_base.npz')['scores'][ids])
    need(max(len(v['ids']) for v in items)<=64 and all(v['pos'][-1]==len(v['ids'])-1 for v in items),'right')
    return items,np.concatenate(orig)
def planright(q,items):
    return dict(phase=4514,scope=SCOPE14,receipt=None,snapshot=q['snapshot'],prior=REF14,rows=digest(items),n=len(items),
       code={k:file_sha(HERE/k) for k in ['p4514_right.py','p4514_base.py','p4514_within.py','p4508_local.py','p4440_order.py','p4474_rescue.py']},
       reason='Original within failed its causal PN control before any candidate score. At hs33 on 85 pairs, identical flower prefix at different left padding produced one state per length. Right pad all 64 columns to keep physical prefix positions and causal mask identical. Same old Qwen3-14B, untouched inputs, index last real token. Save four original positions all layers for within and same controls. Full-vocab top scores used for natural behavior only.',
       source=OLD,priorControls=index14(CTRL),priorFailure=file_sha(WITHIN/'offline_plan.json'),
       spec=WITHSPEC,gate='Every PN preceding part identical within each block and every NP name shared by flower/fruit in frame 2 at all 41 layers. Clean behavior: full vocabulary top color rate >=.65 overall >=.55 per frame x name x order. Report mismatch versus old top scores; no identity claim if unstable. Same-group frame 2 revisit 69 comparisons only as a measurement sensitivity check. Never substitute for old scores.',
       budget='CUDA serial, 2700 s, 6.5 GiB additional disk check every layer, 12 GiB GPU free, 9 GiB RAM free. BF16 batch 8 with original triangular mask. P4477 diff flower, P4478 diff flower / fruit, P4478 same flower / fruit. Each 680 in genus species register order.')
def prefixes(x):
    z=x.reshape(5,85,2,2,2,4,-1)
    a=z[:,:,:,:,1,1]
    need(np.all(a==a[:,:1,:1,:1]),'same PN pre-name')
    need(np.array_equal(z[[1,3],:,:,:,0,0],z[[2,4],:,:,:,0,0]),'same NP pre-part')
def capture14(q,items):
    t,old,log=gpu_entry(RD)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        states=[];pos=[];ii=t.arange(8,device='cuda')
        for i in range(0,len(items),8):
            padded=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids']))) for v in items[i:i+8]]
            x,mask,rot,k=old.inputs(net,padded);states.append(x);pos.append(k)
        need(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'strict causal mask')
        log('ready',1,43)
        for l in range(41):
            check_write(RD,round((41-l)*140*2**20+256*2**20))
            saved=t.cat([x[ii[:,None],v] for x,v in zip(states,pos)])
            a=old.bits(saved);prefixes(a);np.save(RD/f'hs{l}.npy',a)
            if l<40:
                with net.block(l) as layer:
                    for i,v in enumerate(states):states[i]=old.apply(layer,v,mask,rot)
            if l%4==0:log('hs'+str(l),l+2,43)
        y=tr.live.base.util.logits(t,net,saved[:,-1:])[:,0]
        np.save(RD/'scores.npy',y);log('finished',43,43)
def anchors14(q,orig):
    y=np.load(RD/'scores.npy')
    need(y.shape==orig.shape==(3400,16) and np.isfinite(y).all(),'scores')
    full=grid.b.color(y,q);valid=(full>=0).reshape(5,170,2,2).mean(1)
    need(valid.min()>=.55 and (full>=0).mean()>=.65,'behavior')
    return dict(rates=valid.tolist(),overall=float((full>=0).mean()),topMatch=(y[:,11]==orig[:,11]).reshape(5,680).mean(1).tolist(),
        groupsMatch=(best14(y[:,:11])==best14(orig[:,:11])).reshape(5,680).mean(1).tolist())
def checkright(q,items,orig):
    ix=read(RD/'index.json')
    need(ix['state']=='completed' and ix['plan']==digest(planright(q,items))==file_sha(RIGHT/'offline_plan.json') and
        ix['files']==src.inventory(RD) and items==read(RD/'questions.json') and ix['anchors']==anchors14(q,orig),'integrity')
    for l in range(41):prefixes(np.load(RD/f'hs{l}.npy',mmap_mode='r'))
    return file_sha(RD/'index.json')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['local','verify']);act=ap.parse_args().action
    q=prepare14();items,orig=materials14(q);plan=planright(q,items)
    if act=='local':
        check_write(RIGHT,6656*2**20);RIGHT.mkdir();b.host.freeze(RIGHT/'offline_plan.json',plan)
        with GpuLease():
            RD.mkdir();save(RD/'questions.json',items);os.environ.update(AI2050_TEST_WORK_DIR=str(RD))
            ix=dict(start=parent.now(),state='failed',plan=digest(plan))
            try:
                capture14(q,items);ix['anchors']=anchors14(q,orig);ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(RD),end=parent.now());save(RD/'index.json',ix)
    print(parent.now(),checkright(q,items,orig),anchors14(q,orig))
if __name__=='__main__':main()
