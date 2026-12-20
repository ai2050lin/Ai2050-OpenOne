"""Supplemental observational fields, two natural alias questions per species, no interventions."""
from p4524_base import *
import p4521_capture as gpu21

def layout24(q):
    need(book(N24)['gate'],'roster criteria')
    items,qs,rows,ids,z,m,f,tr,te,lookup,extra,tok=prefix24(q)
    anchors=read(OD/'questions.json')[:16]
    aliases=[r for r in readcsv16(N24)if r['selected']=='True']
    out=[];used=set()
    for root in [OD,DG,D16,D21,RD]:
        used.update(tuple(v['ids'])for v in read(root/'questions.json'))
    used.update(tuple(v['ids'])for v in read(OD/'pilot.json'))
    for info in aliases:
        i=int(info['i']);v=items[i];noun=info['synonym']
        need(info['code']==v['code']and info['taxon']==v['taxon'] and inv.HUES[v['gold']]==info['color'],'ID')
        for form,tmp in [(1,qs[2]),(4,anchors[4])]:
            text=tmp['text'].replace(tmp['taxon'],noun)
            enc=tok.encode(text,add_special_tokens=False);span={}
            for key,word,prefix in [('N',noun,'Plant name:\n'),('P','flower','Plant part:\n')]:
                off=text.index(prefix)+len(prefix)
                ix=[j for j,(b0,e) in enumerate(enc.offsets)if e>off and b0<off+len(word)]
                need(tok.decode([enc.ids[j]for j in ix])==word,'span')
                span[key]=ix
            u,p=span['N'][-1],span['P'][-1];pos=[u,p,max(u,p)+1,len(enc.ids)-1]
            need((u<p)==(form==1) and pos[2]<pos[3]<64 and tok.decode(enc.ids)==text and len(span['P'])==1,'order')
            need(not set(re.findall('[a-z]+',text.lower()))&set(inv.HUES)and tuple(enc.ids)not in used,'cue or prior')
            used.add(tuple(enc.ids))
            out.append(dict(form=form,text=text,i=i,taxon=v['taxon'],noun=noun,code=v['code'],ids=enc.ids,
                spans=span,pos=pos,gold=int(v['gold']),line=int(info['line']),order='NP' if form==1 else 'PN'))
            need(seq24(out[-1])==tuple(tok.encode(noun,add_special_tokens=False).ids),'lexical IDs')
    need(len(out)==960 and len({v['i'] for v in out})==480,'expected')
    return out,anchors,qs

def verifygpu24(q,rows,anchors):
    rt=read(D24/'runtime.json')
    need(rt['plan']==file_sha(G24/'offline_plan.json')and rt['runtime']==b.runtime_identity() and rt['offline'],'runtime')
    need(read(D24/'questions.json')==rows and read(D24/'anchors.json')==anchors,'identity')
    for l in range(41):
        x=np.load(D24/f'hs{l}.npy',mmap_mode='r')
        need(x.shape==(960,4,5120)and x.dtype==np.uint16 and np.isfinite(B17(x)).all(),'state')
    scores=np.load(D24/'scores.npy')
    need(np.array_equal(np.load(D24/'anchor.npy')[:,:15],po.retrieve15(read(OD/'questions.json'))[:16,:15]),'logit anchors')
    need(scores.shape==(960,16)and np.isfinite(scores).all(),'score')
    w=winner15(scores,q).reshape(-1,2);rates=(w>=0).mean(0)
    return dict(count=len(rows),nativeAnchors=16,frames=list(map(float,rates)),mean=float(rates.mean()),
                scopePass=bool(rates.min()>=.55 and rates.mean()>=.65),limit='Unique top token belonging to 11 color groups. Not accuracy.')

def main24():
    act=sys.argv[1];need(act in ('plan','local','verify'),'action')
    q=prior24();check24(N24)
    rows,anchors,qs=layout24(q)
    plan=plan24(q,__file__,dict(rows=digest(rows),anchors=digest(anchors),new=len(rows),
        capture='One only. P4521 right pad 64 batch 8 BF16 CUDA Qwen3-14B. 41 boundaries x four locations plus 11 color groups and original top scores, no modifications. Require 16 exact hs anchors at all layers and first 15 logits; scope >=.55 each and >=.65 mean. Duration <=1200s, 12GiB free GPU before start. Up to 3GiB disk.',
        hypothesis='Same symbol does not imply same reading. Primary retrieval and lexical baselines per common plan, average gallery over old two NP forms, compare new NP and PN separately and jointly. Also test the six prespecified prior cases and all previously selected probes on every new name; no refitting. Assess the actual answer independently of ranking, including white/yellow baselines. Under support, keep descriptive only.'),
        [N24],['p4521_capture.py','p4515_screen.py','p4515_order.py','p4508_local.py','p4440_order.py','p4469_cuda.py'])
    print(parent.now(),act,len(rows),digest(plan),flush=True)
    if act=='plan':return
    if act=='local':
        check_write(G24,3*2**30)
        with GpuLease():
            d,ix=begin16(G24,plan,True)
            try:
                save(d/'questions.json',rows);save(d/'anchors.json',anchors)
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                files15(OD,[f'hs{l}.npy'for l in range(41)])
                files15(RD,[f'hs{l}.npy'for l in range(41)])
                # Redirect only the destination of the immutable P4521 observational routine.
                need(gpu21.D21==D21 and d.resolve()==D24.resolve(),'path')
                try:
                    gpu21.D21=d
                    gpu21.start21(q,rows,list(range(len(rows))),anchors,qs)
                finally:gpu21.D21=D21
                save(d/'conclusion.json',verifygpu24(q,rows,anchors));ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G24/'offline_plan.json')==plan and book(G24)==verifygpu24(q,rows,anchors),'verify')
    print(parent.now(),check24(G24),book(G24),flush=True)

if __name__=='__main__':main24()
