"""Fresh P4527 questions. P4525 encoding and validation explicitly adapted for new panel."""
import p4524_base
from p4527_base import *
DESIGN27=dict(sample='From 904 metadata-eligible rows, exclude 8 in 3 families absent from both the P4515 screen and P4525 to preserve them for later. Capture 896 in 69 other families. Exclude every P4526 development family. Separate fresh genera. Same unique token rule as P4525. Measure all-four and all-eight, and agreement of within-genus responses with references. Low-grade references cannot establish knowledge.',
 format='Templates 2,4 unchanged. P4525 replay criteria: 16 exact anchors at 41x4, first 15 score columns bitwise. Right-padded 64, BF16, batch 8. Require color scope >=.55 per name/order and >=.65 global. No edit or selection on results.',
 identity='Primary: combine lexical cosine features (binary character 2+3grams, 1grams, 4grams, token sets, terminal token, length similarities by letters and tokens, shared suffix 3) with normalized raw cosine at name12, name38, answer7, answer34, and post-cue separator34. Fixed P4526 or physical control sites, never select by evaluation. Fit one common score per edge via ridge of four-edge difference against +1 on token-disjoint common pairs among 155 development names, equal-genus and opposite orders, column RMS scaling, penalty .1. Compare plain char, richer lexical, hidden-only, combined, controls. Report pairing rate tie half and strict in both orders and unique global all 4 top1 (same order convention as P4525), no pair/genus/labels supplied to query. For progression require combined > both lexical methods by .05 with lower>0 on clean and new genus. Require correct weak pairing >.55 lower>.5 and same-color strict gain positive with lower>0. Global unique rate gain .05 lower>0 over both. Whole-family resampling. Never use weak subset alone as a comparison with defining predictor.',
 prediction='Predict original color logit vectors of unseen opposite order from single source (no alias, roster, reference or genus at runtime). Train only P4526 155 with within-genus contrast loss. Kernels for character 2+3, token, last token, suffix3, word and token lengths, plus cosine of above fixed internal sites. Mean normalized contrast kernels then favor lexical by first fitting it, adding hidden kernel ridge on residuals. Penalty 1 mean diagonal after genus contrasts. Compare same-name positive control, cross, lexical, raw, residual, discovery rotation, P4526 scalar using final source (terminal comparator) and frozen hs39 timeline where possible. Primary relative pair MSE gain vs zero-difference. Require both directions R>.10, gain>.05 lower>0 over lexical, above rotation, on clean, weak and novel genus, plus P4526 behavior/reference gates. No claim of knowledge from R.',
 guard='Run frozen 64 P4523 external selectors and P4526 ridge27/33 with frozen coefficients, no parameter intervention. Peak over 4 questions, >.10. Require precision, recall and top10 >=.9. Diagnose predicted-vs-observed worst ranks and labels. No threshold search, no actual edit.',
 support='Fresh families vs P4526 training, previously screened families vs historical materials. Require >=20 genera/10 families per conclusion, worst case family MDE 2.802/sqrt(F) SD1. New genus relative to two panels only. No valid moderate different pairs by construction per roster. No causal advancement under this limitation, check prior archives for additional source support separately.')
def members27():
    need(book(N27)['gate'],'support')
    seen=prev27()[0]
    rows=[r for r in readcsv16(N27)if r['family']in seen]
    need(len(rows)==896 and len({v['family']for v in rows})==69,'reserve')
    # Padded USDA common name fails exact token-span round trip. Do not rewrite evidence.
    bad=[r['code']for r in rows if r['alias']!=r['alias'].strip()]
    need(bad==['JUPA7'],'out-of-span')
    rows=[r for r in rows if r['code']not in bad]
    return rows
def make27(q):
    refs=members27();used,labels=history25();tok=Tokenizer.from_file(str(grid.parent.MDL/'tokenizer.json'))
    need(inv.mat.ident()['snapshot']==q['snapshot'],'model')
    labels.update(inv.mat.canon(v[k])for v in members25()for k in ("taxon","alias"))
    anchors=read(OD/'questions.json')[:16];tests=templates25();out=[]
    avoid=set()
    for root in [DG,OD,D16,RD,D21,D24,D25]:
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
    need(len(out)==3580,'expected')
    return out,anchors
def verify27(q,rows,anchors):
    rt=read(D27/'runtime.json')
    need(rt['plan']==file_sha(G27/'offline_plan.json')and rt['runtime']==b.runtime_identity() and rt['offline'],'runtime')
    need(read(D27/'questions.json')==rows and read(D27/'anchors.json')==anchors,'identity')
    for l in range(41):
        x=np.load(D27/f'hs{l}.npy',mmap_mode='r')
        need(x.shape==(3580,4,5120)and x.dtype==np.uint16 and np.isfinite(B17(x)).all(),'state')
        need((x[1::2,1]==x[1,1]).all(),'causal PN')
    scores=np.load(D27/'scores.npy')
    need(np.array_equal(np.load(D27/'anchor.npy')[:,:15],po.retrieve15(read(OD/'questions.json'))[:16,:15]),'score replay')
    need(scores.shape==(3580,16)and np.isfinite(scores).all(),'score')
    w=winner15(scores,q).reshape(-1,2,2);rates=(w>=0).mean(0)
    return dict(n=len(rows),anchors=16,rates=rates.tolist(),mean=float(rates.mean()),scopePass=bool(rates.min()>=.55 and rates.mean()>=.65),
        limit='Format only. Suffix held fixed. No last-token cross-species access in PN at flower.')
def main27():
    act=sys.argv[1];need(act in ('plan','local','verify'),'action')
    print(parent.now(),act,'preflight',flush=True)
    q=prior27();check27(N27)
    rows,anchors=make27(q)
    plan=plan27(q,__file__,dict(rows=digest(rows),anchors=digest(anchors),new=len(rows),design=DESIGN27,amendment='Pre-forward span gate excludes one of 896 (JUPA7 trailing space). Actual 895 in 69 families. No relabelling.'),
        [N27],['p4527_roster.py','p4525_roster.py','p4525_behavior.py','p4526_separation.py','p4526_warning.py','p4521_capture.py','p4515_screen.py','p4515_order.py','p4508_local.py','p4440_order.py','p4469_cuda.py'])
    print(parent.now(),act,len(rows),digest(plan),flush=True)
    if act=='plan':return
    if act=='local':
        with GpuLease():
            d,ix=begin16(G27,plan,True)
            try:
                save(d/'questions.json',rows);save(d/'anchors.json',anchors)
                os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
                for root in [OD,RD]:files15(root,[f'hs{l}.npy'for l in range(41)])
                need(gpu25.D21==D21 and d.resolve()==D27.resolve(),'path')
                try:
                    gpu25.D21=d
                    gpu25.start21(q,rows,list(range(len(rows))),anchors,None)
                finally:gpu25.D21=D21
                save(d/'conclusion.json',verify27(q,rows,anchors));ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:end16(d,ix)
    need(read(G27/'offline_plan.json')==plan and book(G27)==verify27(q,rows,anchors),'verify')
    print(parent.now(),check27(G27),book(G27),flush=True)

if __name__=='__main__':main27()
