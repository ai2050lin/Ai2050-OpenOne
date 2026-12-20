"""Offline scope, provenance and predeclared decisions for P4513."""
from verify_p4512_specificity import *
from p4512_limits import LR
from p4512_field import finish12, combine
BASE13=BASE12.parent/'p4513';R13=BASE13/'attention';D13=R13/'local'
REF13='ea25edc1c285c72ddc0878c01c1e1ea4695e8972f46199680cae5fb2a1b98a37'
SCOPE13='按本次连续指令完全离线，不查重、不登记、不上传、不归档。'
ARM='free E25 E26 E27 PV PKV K25 K26 focus competition reunited KwithoutV K5 rest5 K1 rest1 wrong5 wrong1 queryHeld queryOnly H32 rest32 H12 rest12'.split()
ARM+=['alias_'+k for k in ARM[:8]]
def check13():
    quota(BASE13);q=check12();checkjoint(q)
    item=read(BASE12/'final.json')
    need(file_sha(BASE12/'final.json')==REF13 and item['audit']==file_sha(BASE12/'audit.json')==AUD,'prior')
    ix=read(BASE12/'audit.json')
    need(all(file_sha(HERE/f)==v for f,v in ix['code'].items()),'prior code')
    for root in [HT12,JR,LR,SR]:
        need(ix['stages'][root.name]==file_sha(root/'local'/'index.json'),'prior stages')
    need(file_sha(HERE/'verify_p4512_specificity.py')==read(ID12/'offline_plan.json')['code'] and
         file_sha(ID12/'local'/'index.json')==item['specificity'],'name source')
    need(fam(q).shape==(85,) and len(set(fam(q)))==44,'families')
    need(np.array_equal(np.load(T11/'donors.npy'),np.arange(N)[:,None]^[0,2,4,6]),'donors')
    need(np.array_equal(rowmap(q)[:,0,2:],np.load(T11/'donors.npy')[:,:2]^1),'alias')
    return q
def plan13(q):
    return dict(phase=4513,scope=SCOPE13,receipt=None,grid=digest(q),snapshot=q['snapshot'],prior=REF13,
        code={k:file_sha(HERE/k) for k in ['p4513_base.py','p4513_attention.py']},arms=ARM,
        origin='P4512 found 419 gains and 33 losses for part K given V. No prior separation of softmax terms or of donor/receiver name in E27-E25 receiver interaction. Same 1360 exposed P4512 English cases, 44 families, no blindness or fruit truth.',
        goal='At fixed V, is the K margin due to part weight, other-token competition, one block, or one head? Does alias failure persist if donor names are held fixed?',
        protocol='P4512 anchors. At E25 start, both B25 and 26 swap just part V from same species/name other organ, except KwithoutV. K25 and K26 also swap part K at that block. At each current query recompute full SDPA outputs H0 and H1 for original vs switched part K. F=P-only H1 minus P-only H0 (zero all other values); C=H1-H0-F. Add just F, just C, or F+C to H0 at each layer, BF16, allow subsequent computation. Split paths need not sum to 1 and C carries rounding residue, not a feasible softmax alone. Independently check FP32 gate formula sigmoid(q.k/sqrt(128)-logsumexp(others)). Verify normalized residual on full O-free H1-H0 <.05 for both blocks on PV and PKV paths, else limit analytic interpretation.',
        controls='Switch K subset given all P V at both layers after GQA expansion. Other-family P4512 O-ranked top 5/1, complements and cyclic +5 controls. Single B25/H32 or B26/H12 and all remaining. B26 queryHeld uses PV query with PKV residual and self KV, queryOnly uses PKV query on K26. Last eight arms pair same receiver states with opposite-name natural B28/H6 and B30/H5. Four pins per state. No change of weights.',
        gate='Primary fixed absolute donor part and recipient, D=peer minus own, T=D(PKV)-D(PV) on ten centered scores. Independent display of 11, trio and 9998. Strong if R>.50, signed lower>.50, benefit >=.10 lower>0 vs complement in all 16 cells, also vs shifted for selected head sets. 4000 paired family resamples seed4475. Report endpoint hits at 419/33 and full 2171 plus stable set separately, exact repeat controls native, tail max <1e-4. Q and KwithoutV controls descriptive.',
        names='U=(D_B-D_A) for E27 minus E25, with D always absolute donor B minus A. Compare across receiver names at fixed donor names vs across donor names at fixed receiver names. Aggregate within genus. C>.30 lower>0 all 16 for transfer, difference >=.10 lower>0 all 16 for attribution. Check species interaction cross precision C>.50 lower>0. Compare with symmetric, PKV and K gain, stable 21 subset secondary. No task beyond color.',
        budget='CUDA serial 2700s. D drive estimate <1096MiB with 1800MiB quota, progress streamed every 4 blocks or faster. Native BF16 and separately FP32 terminal tail from B28, BF16 prefixes and heads.')
def valid13(q):
    ix=read(D13/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(D13) and ix['plan']==file_sha(R13/'offline_plan.json')==digest(plan13(q)),'attention')
    return ix
def step13(root,calc,spec):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['local','verify']);first=p.parse_args().action=='local'
    q=check13();valid13(q)
    plan=dict(scope=SCOPE13,receipt=None,source=file_sha(D13/'index.json'),code=file_sha(Path(calc.__code__.co_filename)),spec=spec)
    d=root/'local'
    if first:
        root.mkdir(exist_ok=True);b.host.freeze(root/'offline_plan.json',plan);d.mkdir()
    need(read(root/'offline_plan.json')==plan,'analysis')
    start=parent.now();log=cpu_log(d) if first else lambda *args:None
    with threadpool_limits(limits=3):
        r,rows,summary=calc(q,log)
        b.host.write(d,r,rows,summary,first=first)
    if first:save(d/'index.json',dict(start=start,end=parent.now(),state='completed',plan=digest(plan),files=src.inventory(d)))
    ix=read(d/'index.json');need(ix['files']==src.inventory(d) and ix['plan']==digest(plan),'index')
    print(parent.now(),len(rows),len(summary),file_sha(d/'index.json'))
