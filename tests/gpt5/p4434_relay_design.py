"""Reset the first answer as new context or keep it in a marked same-length record."""
from p4434_design import *
A=['direct','fresh','right','stale','blank','cut_late','cut_early']
def frompilot(code,run):
    p=HERE/'result/routine-work'/run
    rec=read(p/'server-receipt.json')
    assert rec['readback_verified'] and rec['archive_state']=='server_verified'
    assert file_sha(p/'conclusion.json')==next(f['sha256'] for f in rec['artifacts'] if f['name']=='conclusion.json')
    assert read(p/'protocol.json')==read(D/(code+'_pilot1.plan.json'))
    report=read(p/'conclusion.json');assert report['gate']
    return report['selected'],rec['run_id']
def pack(t,g,fr):
    names=g['names'];x=g['init']
    base,cmd,ask=parts(g,fr)
    for op in ['ST','TS']:
        mid=move(x,op[0]);last=move(x,op[1]);y=move(x,op)
        first=base+cmd(op[0]);new=parts(g,fr,mid)[0]
        mask=parts(g,fr,'空空空')[0]
        for a in A:
            lead=first+'以下是最新情况。'
            record=base if a=='stale' else mask if a=='blank' else new
            full=first if a=='direct' else new if a=='fresh' else lead+record
            pre=full+cmd(op[1])
            for j in range(3):
                text=pre+ask(j)
                ids,idx=encode(t,text,C)
                cut=idx(len(lead)) if a not in ('direct','fresh') else 0
                m=idx(len(full)-1)
                if a.startswith('cut'):
                    assert t.decode(ids[cut:])==new+cmd(op[1])+ask(j)
                stops=[idx(u.start(1)) for u in re.finditer('「([红黄绿黑空])」',full)][-3:]
                assert len(stops)==3
                yield dict(**g,case_id=g['fid']+op+a+str(j),op=op,arm=a,role=j,text=text,ids=ids,
                  pos=[stops[g['order'].index(k)] for k in range(3)]+[m,idx(len(pre)-1),len(ids)-1],
                  cut=cut,mid=mid,gold=C.index(y[j]),wrong=C.index(last[j]))
def material(t,fr):
    rows=[]
    for g in groups():
        if g['fid'].endswith('-2'):continue
        block=list(pack(t,g,fr));assert len(block)==42
        for h in (0,21):
            for j in range(3):
                v=[block[k+j] for k in range(h+6,h+21,3)]
                assert all(b['pos']==v[0]['pos'] and b['cut']==v[0]['cut'] for b in v)
                assert all(b['ids']==v[0]['ids'] for b in v[-2:])
        rows+=block
    return rows
def freeze(code,run,v):
    fr,parent=frompilot(code,run);t=tok_for(MODELS[code]);rows=material(t,fr)
    cfg=dict(stage='relay',parent=parent,frame=fr,answers=[t.encode(c,add_special_tokens=False).ids[0] for c in C],
             arms=A,head=dict(q14=[28,21],gem=[23,3],glm=[23,10])[code],budget='single GPU <25min')
    crit=('Behavior-gated frame from discovery only. 16/32/64 clusters x two triples each, same initial map and both ST,TS. '
       'Strict four-way winners. Require both confirm and lock fresh J6 >=.5, advantage over direct >=.20 and lower bound >0. '
       'Separate predeclared history interference: fresh beats right note by >=.1 and positive lower bound, and fully blocking history '
       'from start of record also recovers >=.10 vs right with positive lower bound. Paired cluster bootstrap 3000. '
       'Blocking history only after record vs full isolation separates late reading and contextualization; compare same-length stale and unknown. '
       'Fresh is externally supplied, not automatic. Floor in intact direct excludes mechanism inference. '
       'Predict actual winners in three arms from prefix at middle layer or fixed last-only, composition and empirical single-step tables. '
       'No future activation for ridge. Prior head QK source at query diagnostic only. 48 paired flat reference comparisons, '
       'four-way agreement >=.95 and max deviation <=.75, relative state error <.03; also require fresh vs early-cut agreement >=.95 '
       'and max score deviation <=.75 (same token suffix, translated positions).')
    submit(code+'_relay'+v,'p4434_relay.py',MODELS[code],rows,cfg,'正确中间状态重新起题与历史遮挡',
       '在第二步前给出完整的新初态，和保留旧文本并重复相同记录、旧记录、空字及全层两种遮挡做配对。',
       '若旧文本干扰第二步，只做剩下一步应优于直接两步，屏蔽旧文本应使完整记录恢复。','算式复杂度、距离、覆盖、注意力扰动、词面复述和舍入。',
       crit,'New confirmation and lockbox. Discovery overlaps pilot, reused for fitting only.',
       dict(layers='all',readouts=['before second','after second','query'],boundary='scores, prefix ridge, head, native all-layer examples'),
       [file_sha(Path(__file__))])
if __name__=='__main__':freeze(*sys.argv[1:])
