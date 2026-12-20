"""P4464: input-side edit and early state engineering. No replacement or layer selection by answer."""
from collections import defaultdict
import os,traceback
import p4464_decode as c
from p4464_run import (m,a,src,host,cap,Path,need,np,parent,HERE,save,file_sha,read,check_write,
    validate_plan,runtime_identity,digest,GpuLease,color,f64,rms,margin,HUES,prev)
r=c.r
ROOT=m.ROOT/'input'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
ARMS=['plus','minus','random','wrong','earlyPlus','earlyMinus']
RULE=('Development panel only. Can changing a static input row directionally control colour across both '
 'orders? Select the last common-name token occurring exactly once in each of the eight prompts of only '
 'this name, nowhere else among all 2048 inputs. Edit all such rows simultaneously in RAM. Disjoint '
 'support means no prompt can read two changes. The rows need not be unique outside this panel! '
 'Qwen3 input/output untied. Rotate 0.5 radians preserving norm toward white-minus-brown and reverse, '
 'wrong blue-minus-green, fixed random orthogonal tangent seed 4464. Colour vectors from normalized '
 'input rows for all declared word variants. No gold or model response chooses an edit. Restore and check '
 'embedding rows after every intervention. Positive input arm over full panel: all nonusers including '
 'Latin names must match original states and full logits exactly. Equal token length noun replacements '
 'into actual alternate prompts must match exactly as wiring test only. Also add same signed BF16 '
 'input change directly after B0 for layer comparison, report measured dose and avoid new word edits. '
 'Unchanged prefixes exact. Greedy FIRST STEP ONLY for causal contrast, no claims of completed words. '
 'Primary on MAIN common names, independently by order: effect ((W-C)+ minus (W-C)-)/2 where W white '
 'max and C brown max. Subtract larger of abs(mean randomized shift), abs(mean other colour shift); '
 'require >=.25 logits net, positive family-bootstrap 95 percent lower (2000 seed 4464), '
 'positive median, >=20 families and >=64 names, natural formatting gate passed. Report also W-max '
 'nonwhite and 9998 product, equal hue, margin, hard first word losses, field contrasts; test B0 '
 'direction descriptively without declaring native storage, no persistence, no held-out confirmation. '
 'CUDA BF16 SDPA batch8 pad64 head64. >=12GiB GPU free, RAM>=9GiB, 6GiB disk and 2700s. No upload.')
def selection(q):
    rows=q['cases']
    uses=defaultdict(list)
    for i,row in enumerate(rows):
        for token in row['ids']:uses[token].append(i)
    selected={}
    for start in range(0,len(rows),16):
        r0=rows[start]
        for pos in reversed(r0['spans']['N']):
            token=r0['ids'][pos]
            if uses[token]==list(range(start,start+8)):
                need(all(row['ids'].index(token) in row['spans']['N'] for row in rows[start:start+8]),'input')
                selected[token]=uses[token]
                break
    ix=[i for sub in selected.values() for i in sub]
    need(len(ix)>=512 and len(ix)==len(set(ix)),'non-overlap')
    tags=defaultdict(list)
    for j,row in enumerate(rows[::8]):tags[len(row['spans']['N'])].append(8*j)
    pairs=[]
    for sub in tags.values():
        for i,j in zip(sub[::2],sub[1::2]):
            for x,y in [(i,j),(j,i)]:
                a0,b0=rows[x],rows[y]
                sent=a0['ids'][:]
                for aa,bb in zip(a0['spans']['N'],b0['spans']['N'],strict=True):sent[aa]=b0['ids'][bb]
                need(sent==b0['ids'] and sent!=a0['ids'],'true alternate')
                pairs.append([x,y])
    need(len(pairs)>=128,'positive control')
    return dict(tokens=list(selected),active=ix,swaps=pairs,indices=[rows[i]['ids'].index(tok) for tok,sub in selected.items() for i in sub])
def design():
    q=c.prior()
    sel=selection(q)
    p=m.base_plan(__file__,[Path(r.__file__),Path(c.__file__),HERE/'p4464_input_cuda.py',HERE/'p4464_input_score.py'],
        'P4464 单独改变物名输入行与第一层写入后比较，别名不变量与白棕偏移',
        '区分输入因果作用、跨别名访问和早期状态干预。','输入行白棕旋转在两种词序中产生可重复的定向优势。',
        '每条提示最多命中一个输入行，两种名称没有共享修改行。无命中与整段替换作精确接线对照。',
        '词形损伤、全局颜色方向、读出竞争或归一化；不推断参数存储位置。',RULE,'p4464-input',2048,q,sel,
        dict(layers=list(range(41)),readouts=['noun','answer'],arms=ARMS+['substitute'],batch=8,pad=64,
             targets=['B34/U9998'],boundary='One row per eligible name. After-B0 alternate intervention; noun and final states.'),
        dict(natural=file_sha(r.D/'index.json'),selection=digest(sel)))
    p['acquisition']['inputs_sha256']=digest([v['ids'] for v in q['cases']])
    p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,sel
def source(name,field):
    data=[]
    for key in ('pilot','main'):
        with np.load(r.D/(key+'_'+name+'.npz')) as f:data.append(f[field])
    return np.concatenate(data)
def state(l):
    return np.concatenate([np.load(r.D/f'{key}_hs{l:02d}.npy',mmap_mode='r')[:,[0,3]] for key in ('pilot','main')])
def rotations(q,sel):
    with np.load(r.D/'embeddings.npz') as f:vectors=dict(zip(f['keys'],f64(f['vectors'])))
    def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
    def centre(k):
        group=q['design']['choices'][HUES.index(k)]
        return unit(unit(np.stack([vectors[t] for t in group])).mean(0))
    x=np.stack([vectors[t] for t in sel['tokens']])
    v=unit(x)
    def tangent(a):return unit(a-v*(v*a).sum(1,keepdims=True))
    main=tangent(centre('white')-centre('brown'))
    wrong=tangent(centre('blue')-centre('green'))
    rnd=tangent(np.random.default_rng(4464).normal(size=x.shape))
    rnd=unit(rnd-main*(rnd*main).sum(1,keepdims=True))
    return x,{k:np.cos(.5)*x+np.sin(.5)*np.linalg.norm(x,axis=1,keepdims=True)*t
        for k,t in zip(ARMS[:4],[main,-main,rnd,wrong])}
def main(args):
    import p4464_input_cuda as gpu
    import p4464_input_score as sc
    check_write(ROOT,6*2**30)
    p,q,sel=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    c.verify_data()
    need(read(r.D/'main_gate.json')['passed'],'behaviour')
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            os.environ['AI2050_TEST_WORK_DIR']=str(D)
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                save(D/'selection.json',sel)
                gpu.run(q,sel)
                host.write(D,*sc.score(q,sel),first=True)
                need(design()[0]==p,'drift')
                idx['state']='completed'
            except BaseException:
                idx.update(error=traceback.format_exc())
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'run')
    if args.action=='verify':host.write(D,*sc.score(q,sel),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
