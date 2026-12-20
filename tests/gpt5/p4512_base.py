"""Source and scope checks for P4512. Local continuation only."""
from verify_p4511_basis import *
from p4511_effects import norm
import json,traceback
BASE12=BASE11.parent/'p4512'
R12=BASE12/'field';D12=R12/'local'
REF11='c11d20b01266ceb3ae32adfa4a9405403378ade7d93b233df8aec94a1b4e248b'
SCOPE12='按本轮用户指令延续离线，跳过中心查重、登记、归档和上传。'
VAR=['V','K','PV','SV','PKV','SKV','G36','others','H32','A','M','turnA','turnM','turn36']
ARMS12=['free','E25','E26','E27']+[str(l)+'_'+s for l in [25,26] for s in VAR]
def check12():
    quota(BASE12)
    need(file_sha(BASE11/'final.json')==REF11,'P4511')
    item=read(BASE11/'final.json')
    need(file_sha(BD/'index.json')==item['basis'] and file_sha(BASE11/'terminal'/'local'/'index.json')==read(BASE11/'audit.json')['stages']['terminal']['index'],'anchor')
    need(file_sha(HERE/'verify_p4511_complete.py')==item['script'] and file_sha(BASE11/'complete.json')==item['complete'],'prior')
    q=prep();check_run(q)
    rows=testrows(q);part=np.load(probe.D/'positions.npz')['part']
    for i,v in enumerate(rows):
        p=part[i];a0=np.array(v['ids']);b0=np.array(rows[i^4]['ids'])
        need(len(a0)==len(b0) and v['spans']['P']==[p+len(a0)-64] and
          np.array_equal(np.where(a0!=b0)[0],v['spans']['P']) and p==part[i-i%8] and p<63,'causal alignment')
    return q
def plan12(q):
    return dict(phase=4512,scope=SCOPE12,receipt=None,prior=REF11,grid=digest(q),snapshot=q['snapshot'],
      scripts={f:file_sha(HERE/f) for f in ['p4512_base.py','p4512_field.py']},arms=ARMS12,
      question='For B25 and B26, isolate how changing the nonterminal part-conditioned prefix redirects a fixed other-part terminal. Can the same source explain the later donor-species by receiver-part interaction?',
      prior_work='P4503 tested preterminal V in a four-layer background. P4511 swapped whole terminal state. Neither tests the incremental causal effect with the same two absolute donor heads pinned across recipient parts.',
      design='Same exposed Qwen3-14B grid 1360. Four donors per intervention: own/peer, own/peer opposite organ. Pin both natural B28/H6 and B30/H5 from P4508, same name type and frame. Only part token differs within each recipient pair. At layer l hold E_l = other-part natural terminal. Swap preterminal K,V as indicated, current terminal self K,V always recomputed. P=part, S=after part excluding terminal. Test G3+6 (15..19,30..34), complement and H32 at P for V. A=M fixed at E_l path with new O, M=old O plus new MLP write. Rolled displacements at the corresponding boundary, measured after rounding. Store BF16 head, post-attention and MLP endpoints plus z. Free, E25, E26, E27 are pinned controls.',
      verify='Natural BF16 E_l plus other-part prefix K,V must exactly reproduce E_(l+1) at block exit. Before-part K,V identical. P4511 original, E25, E26, E27 first15 scores exact BF16; tail from B28 with native donor, native prefix, max error <1e-4. Check B34 trio and 9998. No target on name before part.',
      primary='Fixed donor organ. D=peer minus self. Target D(E_l+1)-D(E_l) at each receptor part, two frames, two donor organs, two precisions, both switch directions. 16 panels per layer. Ten centered scores. Compare V vs K, PV vs SV and PKV vs SKV against full incremental target. G36 vs other groups against PV. Test H32 descriptively. A vs M and reverse vs full, each vs rolled. Strong requires R>.5, signed lower>.5, gain>=.10 lower>0 in all cells and also vs relevant turn with RMS ratio [.95,1.05] for A,M,G36. 4000 family bootstraps 4475. Joint effect over B25..26 and whole part target separate. 11, trio and 9998 secondary. Conditional response not storage, old prompts only.',
      budget='One CUDA 2700s, target <1096MiB, check at 1800MiB; host staging of FP32 by 8 interventions per sheet. No weights changed.')
def valid12():
    ix=read(D12/'index.json')
    need(ix['state']=='completed' and ix['files']==src.inventory(D12) and ix['plan']==file_sha(R12/'offline_plan.json'),'field index')
    return ix
def stage12(root,calc,spec):
    a=argparse.ArgumentParser();a.add_argument('action',choices=['local','verify']);first=a.parse_args().action=='local'
    q=check12();need(valid12()['plan']==digest(plan12(q)),'plan')
    plan=dict(scope=SCOPE12,receipt=None,source=file_sha(D12/'index.json'),code=file_sha(Path(calc.__code__.co_filename)),spec=spec)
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
