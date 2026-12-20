"""Fixed counterbalancing, physical slots and family split for P4433."""
from p4429_prepare import ROOT,HERE,read,file_sha,digest,save,check_write
import p4429_prepare as prep
from tokenizers import Tokenizer
import json,itertools,sys,random,re,shutil
from pathlib import Path
D=HERE/'result/p4433'
MODELS=dict(q14='Qwen3-14B',gem='gemma-3-4b-it',glm='glm4-9b-chat-hf')
C='红黄绿黑'
T='甲乙丙丁'
ROOTS='松竹兰菊星月云霞春夏秋冬日光泉石山川湖海风雪雨露柏柳梅桐晨夕晴霜'
ENDS='桥台园坊乡镇港湾亭坡村里岩岭寺洲巷街院塔阁楼舍屋苑林坞谷坡池庄泉坝门岸径滩'
def groups():
    ends=list(dict.fromkeys(ENDS))
    assert len(set(ROOTS))==len(ROOTS)==32 and len(ends)==36
    rng=random.Random(443301)
    for i,x in enumerate(ROOTS):
        words=ends.copy();rng.shuffle(words)
        pairs=list(itertools.permutations(C,2));rng.shuffle(pairs)
        for j,(old,new) in enumerate(pairs):
            names=[x+k for k in words[3*j:3*j+3]]
            tags=list(T[:3]);rng.shuffle(tags)
            yield dict(cluster=i,group=j,names=names,tags=tags,old=old,new=new,fid=f'{i:02}-{j:02}',
               split='disc' if i<6 else 'confirm' if i<16 else 'lock')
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
def cards(tok,g):
    for arm in range(-1,3):
        color=[g['new'] if arm==j else g['old'] for j in range(3)]
        base='库房里有三只箱子。'+'，'.join(f'编号「{a}」名称「{b}」的箱子是「{c}」色'
             for a,b,c in zip(g['tags'],g['names'],color))+'。'
        for mode in (['color','tag'] if arm<0 else ['color']):
            for r,w in enumerate(g['names']):
                query=f'请查看各箱的颜色。「{w}」的箱子是「' if mode=='color' else f'请查看各箱的编号。「{w}」的箱子编号为「'
                ids,idx=encode(tok,base+query,C if mode=='color' else T)
                p=[idx(x.start(1)) for x in re.finditer('是「(.)」色',base)]
                assert len(p)==3 and [tok.decode([ids[k]]) for k in p]==color
                yield {**g,'text':base+query,'ids':ids,'pos':p+[len(ids)-1],'slot':arm,'role':r,'mode':mode,
                      'case_id':g['fid']+f'/{arm}/{mode}/{r}'}
def submit(tag,script,model,rows,cfg,title,principle,hyp,alts,criteria,exposure,cap,extra=None):
    prep.OUT=D
    assert len(set(r['case_id'] for r in rows))==len(rows)
    cfg.update(seed=4433,criteria=criteria)
    q=dict(snapshot=read(D/(model+'.json')),cases=rows,design=cfg)
    prep.prepare(tag,script,model,q,[],'P4433 '+tag+' '+title,principle,hyp,alts,criteria,
                 'binding-transfer-v2',4433,cap,exposure,'CUDA BF16 SDPA',dependencies=[file_sha(Path(__file__)),*(extra or [])])
    print('groups',len(set(x['fid'] for x in rows)),'max tokens',max(len(x['ids']) for x in rows))
def unit(stage,version='1',parent=None):
    model=MODELS['q14'];tok=tok_for(model)
    rows=[r for g in groups() if stage=='unit' or g['split']=='disc' for r in cards(tok,g)]
    assert len(rows)==(5760 if stage=='unit' else 1080)
    cfg=dict(stage=stage,colors=C,tags=T,answers=[tok.encode(x,add_special_tokens=False).ids[0] for x in C+T],
         baseline='first 3 questions all correct',layer=39,unit=611,coord=4543,control=180,
         budgets='one GPU, calibrated discovery before testing other groups. Delete nothing on archive failure.')
    exposure='6 onset clusters for fitting only. Controlled names repeat no full string across split. Original 611 identified on a different material.'
    if stage=='unit':
        folder=HERE/'result/routine-work'/parent
        report=read(folder/'conclusion.json')
        rec=read(folder/'server-receipt.json')
        assert rec['readback_verified'] and rec['archive_state']=='server_verified'
        assert file_sha(folder/'conclusion.json')==next(k['sha256'] for k in rec['artifacts'] if k['name']=='conclusion.json')
        assert read(folder/'questions.json')['cases']==rows[:1080]
        assert file_sha(folder/'test.py')==file_sha(HERE/'p4433_unit.py')
        assert report['anchor_pass'] and report['selection']['controls']
        cfg.update(parent=rec['run_id'],frozen=report['selection'],primary_valid=report['calibrated'])
        exposure+=' Pilot cases replayed only for prototypes and frozen cross-check. Confirm and lock unopened at selection. If calibration fails, report diagnosis only.'
    else: assert stage=='pilot'
    criteria=('Strict unique argmax among 4. Discovery unedited triples >=.80, natural J9 >=.65 and edited target accuracy >=.70 required. '
      'Given true slot, overwrite hs[10] highest between/within quarter with discovery mean. All 12 directed old/new pairs in each cluster. '
      'Assess all three targets and all queries. Compare natural single-different, unedited and code tasks. '
      'Primary on originally readable triples: ablate 611 vs intact, and against worst of 8 controls matched on discovery RMS activity and column norm. '
      'Require increase in protected error and decrease in J9 vs intact and worst control, paired cluster resample lower bounds >0 separately on both splits. '
      'Report per-color risk and role response, discovery constant, within-prefix average and rotated activations, coordinate 4543 and matched scalar, 64 weights and rescue, FP32 final path, full-vocab KL. '
      'Specificity not inferred if natural/code also harmed or effect localized to one color. Diagnostic measures not gates. '
      '48 ordinary forward anchors, >=.95 winner agreement, <=.75 four-logit max error, relative state <.03. Bitwise restore. 3000 resamples. '
      'Power: lock has 16 onset clusters, not enough for a five-percent guarantee. Compute matched controls before opening non-discovery outcomes.')
    submit('q14_'+stage+version,'p4433_unit.py',model,rows,cfg,'末层单元与选择性',
       '同时问三个对象，比较真实改色事实与相同地址的坐标写入。末层清零及替换单元、分组处理输出列并检验非颜色问题。',
       '611 对保护已有绑定的作用能超出同幅度单元并跨颜色复现。',
       '一般颜色读出、颜色词竞争、位置、人工覆盖、精度、匹配误差和词面偏好。',criteria,exposure,
       dict(layers=[10,39,40],readouts=['color','tag','query_end'],boundary='full coordinate prototypes and down column, selected native MLP input, logits, anchored layers'))
if __name__=='__main__':unit(*sys.argv[1:])
