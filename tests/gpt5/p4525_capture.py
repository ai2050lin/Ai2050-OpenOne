"""Qwen3. Counterbalance the order under one identical suffix. No old field repeated except exact anchors."""
from p4525_base import *
DESIGN25=dict(panel='Use every moderate species of every variable genus (583 species, 118 genera/51 families). No sampling from outputs. Separate old 163 development species from these 583. Whole families absent from the 163 as held-family replication; all 583 fresh texts as main prospective observational panel. Strong references and full name-disjoint comparisons separately, old non-disjoint families marked. No new selection or model-dependent tuning.',
 acquisition='Qwen3-14B CUDA BF16, existing P4521 streaming runner one job, right-pad to 64, batch 8, 41 boundaries x 4 places plus next-token logits. <=1200s. 16 mandatory exact BF16 replay anchors all positions, scores columns 0:15 exact. Require PN flower position invariant per layer. Color scope both names and orders each >=55%, mean>=65%.',
 primary='Strict top-1 in the 11 recorded groups, both plants both names both orders. Also compare against optimistic single-color-per-genus oracle, and individual all-four success versus 4096 within-genus reference shuffles. Genus equals family + genus. Conditional scores z in 11 original columns, orientation D=(zA[a]-zA[b])-(zB[a]-zB[b]) positive in all four, both plants individually prefer own over paired color, both top. Equal genus weights, 4000 whole-family resamples and 4096 within-genus label shuffles. Primary orientation require advantage >=.05 over permutation mean, p<.025 in all and strong and held-family, >=20 genera/10 families. Insufficient support is descriptive. Directional only, not sufficient for editing even if positive.',
 address='Fixed cross-name retrieval on all 583. Base centered cosine by name type and order, then symmetric density correction S-(row top10 mean+column top10 mean)/2. No labels, pair, genus or identity fed to rank. Reference hs34 answer; contrast hs12 name, static end, char and token cosine under same budgets. Both opposite orders, both directions rank 1 unique with tolerance 1e-7. Pair-wise relative sum and strict equal-genus metrics vs exact global rank. Require >5pp with whole-family paired 95% lower bound >0 over matching lexical controls and raw cosine on disjoint and held-family disjoint. Unlabeled transductive geometry only, not individual query deployment.',
 power='Worst-case independent-family detectable paired signal 2.802/sqrt(F) for SD 1. Calibrate support before attribution. Repeated taxa and related pair rows not independent. Require stable >=20 mixed genera, >=10 families in stronger references for causal progression and disjoint replication. All analyses beyond primary and fixed identity forecasts exploratory, no weight writes.')
def members25():
    refs=[v for v in readcsv16(N25)if v['moderate']=='True']
    colors=defaultdict(set)
    for r in refs:colors[r['family'],r['genus']].add(r['color'])
    out=[v for v in refs if len(colors[v['family'],v['genus']])>1]
    need(len(out)==583 and stats25(out)['mixedGenera']==118 and stats25(out)['mixedFamilies']==51,'frozen cohort')
    return out
def make25(q):
    refs=members25();used,labels=history25();tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    need(inv.mat.ident()['snapshot']==q['snapshot'],'model')
    anchors=read(OD/'questions.json')[:16];tests=templates25();out=[]
    avoid=set()
    for root in [DG,OD,D16,RD,D21,D24]:
        avoid.update(tuple(r['ids'])for r in read(root/'questions.json'))
    avoid.update(tuple(v['ids'])for v in read(OD/'pilot.json'))
    for i,row in enumerate(refs):
        for key in ['taxon','alias']:
            noun=row[key]
            need(inv.mat.canon(noun) not in labels,'previous')
            for form,tmp in zip((2,4),tests):
                text=tmp['text'].replace(tmp['taxon'],noun)
                enc=tok.encode(text,add_special_tokens=False);span={}
                for k,word,prefix in [('N',noun,'Plant name:\n'),('P','flower','Plant part:\n')]:
                    off=text.index(prefix)+len(prefix)
                    ix=[j for j,(b0,e) in enumerate(enc.offsets) if e>off and b0<off+len(word)]
                    need(tok.decode([enc.ids[j]for j in ix])==word,'span')
                    span[k]=ix
                u,p=span['N'][-1],span['P'][-1];pos=[u,p,max(u,p)+1,len(enc.ids)-1]
                need((u<p)==(form==2) and pos[2]<pos[3]<64 and len(span['P'])==1 and tok.decode(enc.ids)==text,'order')
                need(text.endswith('\nThe color is "') and text not in used and tuple(enc.ids)not in avoid,'suffix or reuse')
                need(not set(inv.HUES)&set(re.findall('[a-z]+',text.lower())),'cue')
                avoid.add(tuple(enc.ids))
                v=dict(form=form,text=text,i=i,taxon=row['taxon'],noun=noun,name=key,code=row['code'],ids=enc.ids,
                    spans=span,pos=pos,gold=inv.HUES.index(row['color']),order='NP' if form==2 else 'PN')
                need(seq24(v)==tuple(tok.encode(noun,add_special_tokens=False).ids),'isolated tokenization')
                out.append(v)
            a,b0=out[-2:]
            need(len(a['ids'])==len(b0['ids']) and a['pos'][-2:]==b0['pos'][-2:],'length and boundary')
    need(len(out)==2332,'expected')
    return out,anchors
def verify25(q,rows,anchors):
    rt=read(D25/'runtime.json')
    need(rt['plan']==file_sha(G25/'offline_plan.json')and rt['runtime']==b.runtime_identity() and rt['offline'],'runtime')
    need(read(D25/'questions.json')==rows and read(D25/'anchors.json')==anchors,'identity')
    for l in range(41):
        x=np.load(D25/f'hs{l}.npy',mmap_mode='r')
        need(x.shape==(2332,4,5120)and x.dtype==np.uint16 and np.isfinite(B17(x)).all(),'state')
        need((x[1::2,1]==x[1,1]).all(),'causal PN')
    scores=np.load(D25/'scores.npy')
    need(np.array_equal(np.load(D25/'anchor.npy')[:,:15],po.retrieve15(read(OD/'questions.json'))[:16,:15]),'score replay')
    need(scores.shape==(2332,16)and np.isfinite(scores).all(),'score')
    w=winner15(scores,q).reshape(-1,2,2);rates=(w>=0).mean(0)
    return dict(n=len(rows),anchors=16,rates=rates.tolist(),mean=float(rates.mean()),scopePass=bool(rates.min()>=.55 and rates.mean()>=.65),
        limit='Format only. Suffix held fixed. No last-token cross-species access in PN at flower.')
def main25():
    act=sys.argv[1];need(act in ('plan','local','verify'),'action')
    print(parent.now(),act,'preflight',flush=True)
    q=prior25();check25(N25)
    rows,anchors=make25(q)
    plan=plan25(q,__file__,dict(rows=digest(rows),anchors=digest(anchors),new=len(rows),design=DESIGN25),
        [N25],['p4525_roster.py','p4521_capture.py','p4515_screen.py','p4515_order.py','p4508_local.py','p4440_order.py','p4469_cuda.py'])
    print(parent.now(),act,len(rows),digest(plan),flush=True)
    if act=='plan':return
    if act=='local':
        with GpuLease():
            d,ix=begin16(G25,plan,True)
            try:
                save(d/'questions.json',rows);save(d/'anchors.json',anchors)
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                for root in [OD,RD]:files15(root,[f'hs{l}.npy'for l in range(41)])
                need(gpu25.D21==D21 and d.resolve()==D25.resolve(),'path')
                try:
                    gpu25.D21=d
                    gpu25.start21(q,rows,list(range(len(rows))),anchors,None)
                finally:gpu25.D21=D21
                save(d/'conclusion.json',verify25(q,rows,anchors));ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G25/'offline_plan.json')==plan and book(G25)==verify25(q,rows,anchors),'verify')
    print(parent.now(),check25(G25),book(G25),flush=True)

if __name__=='__main__':main25()
