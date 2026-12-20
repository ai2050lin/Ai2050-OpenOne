"""Calibrate the already-qualified development panel's exact word boundary. No new material."""
import os
import p4524_base
from p4535_base import *
from p4464_score import word
from p4464_cuda import finish
G35=R35/'words'
WORD35=dict(question='Does a first color token actually close as the same single word in the exact P4534 question? Distinct from P4476-78 ending The answer is. No fresh confirmation. Only previously asked P4534 development, all qualified original 45 families. No inclusion based on correct answers. First token is frozen original greedy argmax including deterministic ties. Append in original slots, capture 2nd through 5th greedy token and end marker if any. No interventions, prompt tuning or new labels.',
  gate='At least 20 genera, 10 families original development and same P4527 format criteria on discovery (>=55% color by cell, >=65% overall); no effect on failure to qualify new independent labels. Require all original top2 and group scores cols 0..14 exact, all 41 prefix boundary states for 16 discovery samples bitwise; runtime, code, plans, inputs, heap and disk verified. Halt affected stage on mismatch. Only if first rule and complete word agree >=99% AND <1pp all-four drift may we use as a development proxy; check unique-winner ties separately. Color values lowercased trimmed before quote/EOS/newline, grey=gray, no substring. Unclosed excluded from success, always report.',
  resource='P4534 dev 3424 rows plus incomplete continuation up to 5 tokens total, right-padded 8x64 Qwen3-14B CUDA BF16, original snapshot. No new base field; preserve all 41 BF16 generated-position states. max 5000 generated positions, disk up to 3GiB incl other work, 20GiB system reserve, startup 12GiB VRAM, 9GiB RAM. <=1200s total, one serial job, no network.')
def layout35(q):
    m=panel28(M34);ix=np.flatnonzero(m['dev']);u=m['U'][ix].flatten();n=len(u)
    need(n==3424 and len(set(m['family'][ix]))==45 and len(set(m['gen'][ix]))>=20 and not set(m['family'][ix])&set(m['family'][~m['dev']]),'discovery')
    docs=docs31();rows=[docs[j] for j in u];raw=panel28(E34)['obs'][ix].reshape(n,16)
    w=winner15(raw,q).reshape(-1,2,2);rates=(w>=0).mean(0)
    need(rates.min()>=.55 and rates.mean()>=.65,'format')
    tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    for v in rows:
        need(v['ids']==tok.encode(v['text'],add_special_tokens=False).ids and v['pos'][-1]==len(v['ids'])-1<=58 and v['text'].endswith('The color is "')and 'flower' in v['text'],'case')
    seen=set()
    for name in HIST15:
        seen.update(tuple(x['ids'])for x in read(olddir(name)/'questions.json')['cases']if x['field']=='flower')
    need(not any(tuple(x['ids'])in seen for x in rows),'reuse existing continuations')
    sel=np.linspace(0,n-1,16,dtype=int)
    src=sites31()['origin'][u[sel]]
    return rows,raw,tok,sel,src,rates
def packed35(rows,seq,ids):
    return [dict(ids=rows[j]['ids']+seq[j],pos=rows[j]['pos']+[len(rows[j]['ids'])+len(seq[j])-1])for j in ids]
def run35(q,d,rows,obs,tok,sel,src):
    t,old,log=gpu_entry(d,1200)
    seq=[[int(v)]for v in obs[:,11]];total=0
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        batch=t.arange(8,device='cuda')
        for gen in range(1,5):
            ids=[j for j,s in enumerate(seq)if not finish(s,tok)]
            if not ids:break
            n=len(ids);total+=n;need(total<=5000,'budget')
            sub=packed35(rows,seq,ids)
            sub+=[sub[0]]*((-n)%8);states=[];pos=[]
            log('begin'+str(gen),0,42)
            for i in range(0,len(sub),8):
                pack=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])))for v in sub[i:i+8]]
                x,mask,rot,k=old.inputs(net,pack);states.append(x);pos.append(k)
            need(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'causal')
            if gen==1:
                start=np.searchsorted(ids,sel);need(np.array_equal(np.array(ids)[start],sel),'anchors')
            for l in range(41):
                if l%5==0:check_write(d,(41-l)*n*5120*2+512*2**20)
                y=t.cat([x[batch[:,None],k]for x,k in zip(states,pos)])[:n]
                if gen==1:
                    anchor=old.bits(y[start.tolist(),:4])
                    need(np.array_equal(anchor,fetch30(src,l)),'prefix'+str(l))
                np.save(d/f'g{gen}_hs{l}.npy',old.bits(y[:,-1]))
                if l<40:
                    with net.block(l)as layer:
                        for j,v in enumerate(states):states[j]=old.apply(layer,v,mask,rot)
                if l%3==0:log('step'+str(gen)+' hs'+str(l),l+1,42)
            if gen==1:
                replay=gpu25.po.tr.live.base.util.logits(t,net,y[:,3:4])[:,0]
                np.save(d/'replay.npy',replay)
                need(n==len(obs) and np.array_equal(replay[:,:15],obs[:,:15]),'exact replay')
            nxt=gpu25.po.tr.live.base.util.logits(t,net,y[:,4:5])[:,0]
            np.savez(d/f'g{gen}.npz',ids=np.asarray(ids),scores=nxt)
            for j,tokid in zip(ids,nxt[:,11]):seq[j].append(int(tokid))
            log('done'+str(gen),42,42)
            del states,pos,y,x
    save(d/'tokens.json',seq)
def inspect35(q,d,rows,obs,tok,rates):
    rt=read(d/'runtime.json');need(rt['runtime']==b.runtime_identity()and rt['offline']and rt['plan']==file_sha(G35/'offline_plan.json'),'runtime')
    seq=[[int(v)]for v in obs[:,11]];unique=obs[:,13]>obs[:,14]
    need(np.array_equal(np.load(d/'replay.npy')[:,:15],obs[:,:15]),'original')
    sizes=[]
    for h in range(1,5):
        ix=np.array([j for j,s in enumerate(seq)if not finish(s,tok)],int)
        if len(ix)==0:break
        with np.load(d/f'g{h}.npz')as v:
            need(np.array_equal(ix,v['ids'])and np.isfinite(v['scores']).all(),'indices')
            z=v['scores'];unique[ix]&=z[:,13]>z[:,14]
            for i,a in zip(ix,z[:,11]):seq[i].append(int(a))
        for l in range(41):
            s=np.load(d/f'g{h}_hs{l}.npy',mmap_mode='r')
            need(s.shape==(len(ix),5120) and s.dtype==np.uint16 and not np.any((s&0x7f80)==0x7f80),'BF16')
        sizes.append(len(ix))
    need(read(d/'tokens.json')==seq,'tokens')
    w=winner15(obs,q);res=[word(s,tok)for s in seq];a=np.array([v[2]for v in res])
    return dict(n=len(seq),sizes=sizes,closed=sum(int(x[1])for x in res),color=int((a>=0).sum()),first=int((w>=0).sum()),allUnique=int(unique.sum()),agreement=int((a==w).sum()),rates=rates.tolist(),
        limit='First valid-vs-valid equality includes both invalid. Report ties, invalid and word errors explicitly; strict success also requires unique full path. Development only.')
def main35():
    act=sys.argv[1];need(act in ('local','verify','plan'),'action')
    print(parent.now(),'checking',act,flush=True)
    check_write(G35,3*2**30);q=prior35()
    rows,obs,tok,sel,src,rates=layout35(q)
    p=plan35(q,__file__,dict(plan=WORD35,protocol='Additional calibration of P4534 discovery only. Separate GPU and 3GiB budget replace CPU budget for this step.',cases=digest(rows),priorScores=file_sha(E34/'local/panel.npz'),anchors=sel.tolist(),source=src.tolist()),[A35],['p4464_score.py','p4464_cuda.py','p4521_capture.py','p4530_base.py','p4508_local.py','p4440_order.py','p4469_cuda.py','p4474_rescue.py'])
    print(parent.now(),len(rows),rates.tolist(),digest(p),flush=True)
    if act=='plan':return
    if act=='local':
        with GpuLease():
            d,ix=begin16(G35,p,True)
            try:
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                save(d/'questions.json',rows)
                run35(q,d,rows,obs,tok,sel,src)
                save(d/'conclusion.json',inspect35(q,d,rows,obs,tok,rates));ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G35/'offline_plan.json')==p and read(G35/'local/questions.json')==rows and book(G35)==inspect35(q,G35/'local',rows,obs,tok,rates),'verify')
    print(parent.now(),check35(G35),book(G35),flush=True)
if __name__=='__main__':main35()
