"""Offline. Cross names by fixing the actual donor at both head boundaries."""
from p4510_trace import *
from p4496_verify import score0,eq,color
BASE11=BASE10.parent/'p4511'
R11=BASE11/'cross';D11=R11/'local'
REF10='24d98c0ac84bb04a88f72988c5d7bd2c236612d7b0af55252a846a878f682154'
SCOPE11='用户继续要求跳过中心归档。本轮继续离线，无查重、运行登记、上传或回执。'
BANK=['own','peer','ownAlias','peerAlias']
NAMES11=[k+'_'+v for k in ['both','otherFrame','B28','B30','otherPart','commonCenter','rotated'] for v in BANK]+['free','adj_peer','adj_ownAlias','adj_peerAlias']
def check11():
    plan,q=preflight();quota(BASE11)
    need(file_sha(BASE10/'audit.json')==REF10,'P4510')
    audit=read(BASE10/'audit.json')
    need(all(file_sha(HERE/k)==v for k,v in audit['code'].items()),'code')
    for name,d in [('field',D10),('trace',DT),('consistency',BASE10/'consistency'/'local')]:
        need(file_sha(d/'index.json')==audit['stages'][name]['index'],'reference '+name)
    verify10(plan);verifyt(plan)
    need(file_sha(OUT/'complete.json')==REF,'P4508')
    for m in STAGES:check07(m,read(OUT/'complete.json')['stages'][m.ROOT.name])
    return q
def rowmap(q):
    rows=testrows(q);i=np.arange(N)
    other=(i+680)%N
    order=np.array([0,2,1,3])
    ids=i[:,None]^order
    for j,r in enumerate(rows):
        u=[rows[h] for h in ids[j]]
        need(all((v['family'],v['genus'],v['field'])==(r['family'],r['genus'],r['field']) and
            (v['taxon']==r['taxon'])==(k%2==0) and (v['name']==r['name'])==(k<2) for k,v in enumerate(u)),'donor')
        need(rows[j^4]['noun']==rows[other[j]]['noun']==r['noun'] and rows[other[j]]['field']==r['field']!=rows[j^4]['field'],'controls')
    return np.stack([ids,ids[other],ids^4],axis=1)
def design11(q):
    return dict(scope=SCOPE11,phase=4511,receipt=None,offline=True,prior=REF10,probe=file_sha(probe.D/'index.json'),
        source=digest(q),snapshot=q['snapshot'],files={k:file_sha(HERE/k) for k in ['p4511_base.py','p4511_cross.py']},arms=NAMES11,
        question='Does changing the recipient or changing the two donor names cause the larger loss of cross-name consistency? Can simple changes of direction or written magnitude account for it?',
        prior_work='P4491 subtracted a within-name V component. P4506 varied suffix V. P4510 changed both sides. New target: absolute A-versus-B whole head contrast with fixed recipient and donor register independently varied.',
        protocol='Same exposed 44 families, 85 genera, 170 species, 1360 prompts, no answer colors, Qwen3-14B only. For each original recipient, clamp end B28/H6 and B30/H5 to natural endpoints from P4508 of own/peer x same/other name type. Intervene both, one, alternate donor wording or alternate organ. All unpinned states recomputed. Controls: adjacent heads, identical midpoint of all four donors and common minimum O-projected half-distance across registers per layer, and shifted equal-dose direction within head. Save B34 products for 8362,7339,15391,9998 and outputs.',
        response='Absolute donor B minus donor A, per fixed recipient. Compare recipient-name C at fixed donor and donor-name C at fixed recipient, averaged by pooling dot products and energies over both species and both fixed name types. C=2 dot/(norm2+norm2). Primary ten centered. Both frames, both precisions, both parts. 4000 paired family draws seed4475. Recipient invariance if C_R>.50, C_D<.30, C_R-C_D>.30 lower>0 in all 8 cells. Reverse for donor invariance. Require same result at shared midpoint with delivered O distance ratio [.95,1.05] per layer, cell, rotated vs matched, and >=99% nonzero. Compare C also with separate directional normalization and after deleting largest-energy family. No uniqueness claim. Adjacent and individual heads, unit, 11 colors and part swap descriptive.',
        guards='Reproduce P4510 natural and peer first 15 exactly BF16, tail from B28 <1e-4. Natural BF16 self exact. Recompute natural head outputs before replacing. FP32 clamps BF16 native donors, so free differs from self and must be separate. Report flip events consistent both precisions, stable 168 flower top changes, alias and extra flips. No claims of correctness on fruit, edits, or new lockbox.',
        resources='Single GPU 2700 s, 1096 MiB reserve with 1800 MiB project storage gate. No weight edits.')
def verify11(plan):
    ix=read(D11/'index.json')
    need(ix['files']==src.inventory(D11) and ix['state']=='completed' and ix['plan']==file_sha(R11/'offline_plan.json')==digest(plan),'index')
    return ix
def stage11(root,calc,spec):
    a=argparse.ArgumentParser();a.add_argument('action',choices=['local','verify']);first=a.parse_args().action=='local'
    q=check11();verify11(design11(q))
    plan=dict(scope=SCOPE11,receipt=None,prior=file_sha(D11/'index.json'),code=file_sha(Path(calc.__code__.co_filename)),spec=spec)
    d=root/'local'
    if first:
        root.mkdir(exist_ok=True);b.host.freeze(root/'offline_plan.json',plan);d.mkdir()
    need(read(root/'offline_plan.json')==plan,'plan')
    start=parent.now();log=cpu_log(d) if first else lambda *args:None
    with threadpool_limits(limits=3):
        r,rows,summary=calc(q,log)
        b.host.write(d,r,rows,summary,first=first)
    if first:save(d/'index.json',dict(start=start,end=parent.now(),state='completed',plan=digest(plan),files=src.inventory(d)))
    ix=read(d/'index.json')
    need(ix['files']==src.inventory(d) and ix['plan']==digest(plan),'index')
    print(parent.now(),len(rows),len(summary),file_sha(d/'index.json'))
