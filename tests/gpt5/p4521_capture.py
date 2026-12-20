"""P4521 conditional completion. Right-padded BF16, verify exact anchors, no edit."""
import re
from p4521_roster import *
import p4515_order as po
G21=ROOT21/'capture';D21=G21/'local'
def layout21(q):
    a=book(O21);need(a['gate'],'coverage')
    items,qs,_,out,y=panels15(q)
    extraRows=[v for v in readcsv16(O21)if v['selected']=='True'and v['status']=='additional']
    rows=[];tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    native=read(OD/'questions.json');right=read(RD/'questions.json')
    addr={tuple(v['ids']):i for i,v in enumerate(right)}
    used={tuple(v['ids'])for v in native+read(OD/'pilot.json')+read(D16/'questions.json')+qs}
    for v in extraRows:
        i=int(v['i']);item=items[i]
        need(v['code']==item['code']and (out[i]==y[i]).all(),'selection')
        for sample in [native[0],native[2],native[4]]:
            for k,key in enumerate(['taxon','common']):
                word=item[key]
                text=sample['text'].replace(sample['taxon'],word)
                enc=tok.encode(text,add_special_tokens=False)
                spans={}
                for tag,value in [('N',word),('P','flower')]:
                    off=text.index('\n'+value+'\n')+1
                    ids=[r for r,(l,b0) in enumerate(enc.offsets) if l<off+len(value)and b0>off]
                    need(tok.decode([enc.ids[r]for r in ids]).strip()==value,'span')
                    spans[tag]=ids
                u,w=spans['N'][-1],spans['P'][-1];pos=[u,w,max(u,w)+1,len(enc.ids)-1]
                need((u<w)==(sample['order']=='NP') and pos[2]<pos[3]<64 and len(spans['P'])==1 and tok.decode(enc.ids)==text,'positions')
                need(not set(inv.HUES).intersection(re.findall('[a-z]+',text.lower())),'cue')
                reuse=addr.get(tuple(enc.ids),-1)
                if reuse>=0:need(right[reuse]['taxon']==v['taxon']and right[reuse]['pos']==pos,'reuse')
                need(tuple(enc.ids)not in used,'duplication')
                used.add(tuple(enc.ids))
                rows.append(dict(taxon=v['taxon'],code=v['code'],i=i,family=v['family'],genus=v['genus'],name=key,order=sample['order'],
                    gold=int(y[i]),text=text,ids=enc.ids,pos=pos,spans=spans,old=reuse))
                if u<w:need(qs[4*i+2+k]['ids'][:pos[2]+1]==enc.ids[:pos[2]+1],'visible')
    ids=[i for i,r in enumerate(rows)if r['old']<0]
    need(0<len(ids)<=len(rows)==6*a['additional']['n']<=1200,'count')
    return rows,ids,native[:16],qs
def start21(q,rows,ids,anchors,qs):
    t,old,log=gpu_entry(D21,1200)
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        sub=[rows[i]for i in ids]+anchors;n=len(sub);sub+=sub[:(-n)%8]
        states=[];positions=[];ii=t.arange(8,device='cuda')
        for r in range(0,len(sub),8):
            padded=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])))for v in sub[r:r+8]]
            x,mask,rot,pos=old.inputs(net,padded)
            states.append(x);positions.append(pos)
        need(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'causal')
        for l in range(41):
            if l%5==0:check_write(D21,(41-l)*n*4*5120*2+128*2**20)
            y=t.cat([x[ii[:,None],k]for x,k in zip(states,positions)])[:n]
            bits=old.bits(y)
            need(np.array_equal(bits[len(ids):],po.retrieve15(read(OD/'questions.json'),l)[:16]),'anchor hs'+str(l))
            np.save(D21/f'hs{l}.npy',bits[:len(ids)])
            if l<40:
                with net.block(l)as layer:
                    for i,v in enumerate(states):states[i]=old.apply(layer,v,mask,rot)
            if l%3==0:log('hs'+str(l),l+1,42)
        scores=po.tr.live.base.util.logits(t,net,y[:,-1:])[:,0]
        np.save(D21/'scores.npy',scores[:len(ids)])
        np.save(D21/'anchor.npy',scores[len(ids):])
        log('written',42,42)
def verify21(q,rows,ids,qs):
    need(read(D21/'questions.json')==rows and read(D21/'new.json')==ids,'identity')
    meta=read(D21/'runtime.json')
    need(meta['plan']==file_sha(G21/'offline_plan.json') and meta['offline']and meta['runtime']==b.runtime_identity(),'runtime')
    need(np.array_equal(np.load(D21/'anchor.npy')[:,:15],po.retrieve15(read(OD/'questions.json'))[:16,:15]),'anchor logits')
    si=[r['i']*4+2+int(r['name']=='common')for j,r in enumerate(rows)if j%6<2]
    for l in range(41):
        fn='hs'+str(l)+'.npy';z=po.combine15(rows,np.load(D21/fn),np.load(RD/fn,mmap_mode='r'))
        po.orderprefix15(z)
        prev=po.load15(qs,l)
        need(np.array_equal(z.reshape(-1,3,2,4,5120)[:,0,:,:3].reshape(-1,3,5120),prev[si,:3]),'NP')
    logits=po.combine15(rows,np.load(D21/'scores.npy'),np.load(RD/'scores.npy'))
    need(np.isfinite(logits).all(),'finite')
    return po.behavior15(logits,q)
def main21():
    act=sys.argv[1];need(act in ['plan','local','verify'],'action')
    q=prior21();rows,ids,anchors,qs=layout21(q)
    code=['p4521_capture.py','p4521_base.py','p4521_roster.py','p4515_order.py','p4515_screen.py','p4515_facts.py','p4508_local.py','p4440_order.py','p4469_cuda.py']
    plan=dict(phase=4521,scope=MODE15,receipt=None,parent=P20HASH,supplement=H20,
        snapshot=q['snapshot'],design=q['design'],code={k:file_sha(HERE/k) for k in code},
        inputs={O21.name:check21(O21)},assets={},
        spec=dict(conditional='P4515 screen 4/4, strict, compatible flower scope, same-color partners. Only six more forms on those without P4515 order. Exposed, no new blind claim. English flower only.',
        budget='Serial Qwen3-14B CUDA BF16 one pass all 41 boundaries, 4 positions, 12GiB GPU reserve at start, up to 2GiB disk, 1200s ceiling. No new model, pilot already passed for identical P4515 frames. No intervention.',
        gates='16 anchors bitwise hs0..40 and first 15 scores. Require identical causal positions NP and PN across suffixes. Color scope >=.55 per cell .65 mean. Count stable 10/10 and eligible same-color pairs, >=20 genera in 10 families for coverage only. No fruit claims.'),
        rows=digest(rows),anchors=digest(anchors),new=digest(ids),count=len(ids))
    print(parent.now(),act,len(rows),len(ids),digest(plan),flush=True)
    if act=='plan':return
    if act=='local':
        check_write(G21,2*2**30)
        with GpuLease():
            d,ix=begin16(G21,plan,True)
            try:
                for root in [OD,DG,RD]:files15(root,[f'hs{l}.npy'for l in range(41)])
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                save(d/'questions.json',rows);save(d/'new.json',ids)
                start21(q,rows,ids,anchors,qs)
                result=verify21(q,rows,ids,qs)
                save(d/'conclusion.json',dict(coverage=result,anchors=len(anchors),new=len(ids),all=len(rows)))
                ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G21/'offline_plan.json')==plan and verify21(q,rows,ids,qs)==book(G21)['coverage'],'plan or scores')
    print(parent.now(),check21(G21),flush=True)
if __name__=='__main__':main21()
