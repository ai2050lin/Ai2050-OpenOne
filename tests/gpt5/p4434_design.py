"""Fixed counterbalancing, physical slots and family split for P4434."""
from p4429_prepare import ROOT,HERE,read,file_sha,digest,save,check_write
import p4429_prepare as prep
from tokenizers import Tokenizer
import json,itertools,sys,random,re,shutil
from pathlib import Path
D=HERE/'result/p4434'
MODELS=dict(q14='Qwen3-14B',gem='gemma-3-4b-it',glm='glm4-9b-chat-hf')
C='红黄绿黑'
T='甲乙丙丁'
def tok_for(m):
    snap=read(HERE/'result/p4432'/(m+'.json'))
    check_write(D,3*2**30)
    if (D/(m+'.json')).exists():assert read(D/(m+'.json'))==snap
    else:shutil.copyfile(HERE/'result/p4432'/(m+'.json'),D/(m+'.json'))
    return Tokenizer.from_file(str(ROOT/'models/hf'/m/'tokenizer.json'))
def encode(tok,text,options):
    ts=tok.encode(text,add_special_tokens=False)
    assert tok.decode(ts.ids)==text
    bos=[2] if tok.token_to_id('<bos>')==2 else []
    for k in options:
        ids=tok.encode(k,add_special_tokens=False).ids
        assert len(ids)==1 and tok.decode(ts.ids+ids)==text+k
    def idx(p):return len(bos)+next(k for k,(a,b) in enumerate(ts.offsets) if a<=p<b)
    return bos+ts.ids,idx
def submit(tag,script,model,rows,cfg,title,principle,hyp,alts,criteria,exposure,cap,extra=None):
    prep.OUT=D
    assert len(set(r['case_id'] for r in rows))==len(rows)
    cfg.update(seed=4434,criteria=criteria)
    q=dict(snapshot=read(D/(model+'.json')),cases=rows,design=cfg)
    prep.prepare(tag,script,model,q,[],'P4434 '+tag+' '+title,principle,hyp,alts,criteria,
                 'binding-read-v3',4434,cap,exposure,'CUDA BF16 SDPA',dependencies=[file_sha(Path(__file__)),*(extra or [])])
    print('groups',len(set(x['fid'] for x in rows)),'max tokens',max(len(x['ids']) for x in rows))
ROOTS=list(dict.fromkeys('金木水火土风云雨雪雷电冰山河湖海江石泉林森枝草花叶树果春夏秋冬青蓝紫白灰银铜铁玉晶星光阳月天宇宙新东南西北上中下左右东西南北高深远近开平安和永长广成兴丰华盛明清松竹梅兰菊柳杨柏枫樱莲荷波浪沙岸湾岛港桥田园路城楼台塔门亭堂院场村镇关亭巷舍坡谷岭峰洞涧岩泉池溪河潭洲滩沙'))
F=['灯光','球','卡片','明示来源']
OPS=['I','S','T','ST','TS']
def groups():
    assert len(ROOTS)>=112
    rng=random.Random(443401)
    roots=ROOTS[:];rng.shuffle(roots)
    perm=list(itertools.permutations(C,3))
    for i,key in enumerate(roots[:112]):
        labels=list('ABCDEFGHJKLMNPQRSTUVWXYZ')
        rng.shuffle(labels)
        for j in range(3):
            order=list(range(3));rng.shuffle(order)
            output=list(range(3));rng.shuffle(output)
            name=[key+v for v in labels[3*j:3*j+3]]
            yield dict(fid=f'{i:03}-{j}',cluster=i,split='disc' if i<16 else 'confirm' if i<48 else 'lock',
               names=name,order=order,output=output,init=''.join(rng.choice(perm)))
def move(x,k):
    v=list(x)
    for u in k:
        if u=='I':continue
        a,b=(0,1) if u=='S' else (1,2)
        v[a],v[b]=v[b],v[a]
    return ''.join(v)
def parts(g,frame,init=None):
    x,y,z=g['names'];names=g['names'];init=init or g['init']
    base=['控制室里有三盏灯。','每人手里有一个彩球。','三位选手各有一张色卡。','三个盒子各装一颗彩珠。'][frame]
    base+='，'.join(['「{}」亮「{}」灯','「{}」拿着「{}」球','「{}」持「{}」卡','「{}」装「{}」珠'][frame].format(names[j],init[j]) for j in g['order'])+'。'
    def cmd(k):
        a,b,c=(x,y,z) if k=='S' else (y,z,x)
        return [f'将「{a}」和「{b}」两盏灯的颜色互换。',
                f'「{a}」和「{b}」交换了手里的球。',
                f'「{a}」与「{b}」互换色卡，「{c}」保持不变。',
                f'同时操作：「{a}」取「{b}」的珠，「{b}」取「{a}」的珠，「{c}」保留自己的珠。'][frame]
    def ask(r):
        return ['现在「{}」亮「','现在「{}」拿着「','现在「{}」持「','现在「{}」装「'][frame].format(names[r])
    return base,cmd,ask
def tests(t,g,fr):
    base,cmd,ask=parts(g,fr)
    for op in OPS:
        lead=base+''.join(cmd(k) for k in op if k!='I')
        for r in range(3):
            text=lead+ask(r);ids,idx=encode(t,text,C)
            yield dict(**g,text=text,ids=ids,pos=[idx(len(lead)-1),len(ids)-1],frame=fr,op=op,
                 role=r,gold=C.index(move(g['init'],op)[r]),case_id=g['fid']+'-'+str(fr)+op+str(r))
def pilot(code,v):
    t=tok_for(MODELS[code])
    rows=[r for g in groups() if g['split']=='disc' for fr in range(4) for r in tests(t,g,fr)]
    assert len(rows)==2880 and len(set(x for g in groups() for x in g['names']))==1008
    cfg=dict(stage='pilot',answers=[t.encode(c,add_special_tokens=False).ids[0] for c in C],frames=F,ops=OPS,budget='1 GPU, 15 min expected maximum')
    criteria=('Discovery only: 16 onset clusters of 3 triples with 4 frames. I,S,T each require at least 80 percent all 3 correct '
       'under strict four-color choice. Among passes maximize min(I,S,T), sum, then earliest; ignore two-step results at selection. '
       'If none passes, use best by same rule for measurement only, do not open natural confirmation or infer mechanism. '
       'Compare free vocab unique top1 separately. 48 independent flat anchors require >=.95 four-way argmax agreement, '
       'maximum drift <=.75, relative norm error <.03. No training. Discovery success does not count as replication.')
    submit(code+'_pilot'+v,'p4434_pilot.py',MODELS[code],rows,cfg,'新环境四色单步行为预检',
       '每组初色不同，交换对象、保持对象逐一询问。只开新首字簇的发现题，先核对初态和两种单步。',
       '至少一个句式在两种单步和初态都能稳定完成三个对象问答。','照录初态、词面顺序、任务提示、答案竞争和颜色偏好。',
       criteria,'Fresh controlled names and four formats. Discovery only. Physical and requested orders separately randomized.',
       dict(layers='all',readouts=['query'],boundary='4 scores, vocabulary top 2, BF16 anchor vectors'))
if __name__=='__main__':pilot(*sys.argv[1:])
