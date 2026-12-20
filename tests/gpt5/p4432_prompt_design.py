"""Gemma-only measurement diagnosis after zero unedited groups. Neither arm replaces the original gate."""
from p4432_design import *
def prepare(run):
    check_write(D,3*2**30)
    prep.OUT=D
    work=D.parent/'routine-work'/run
    rc=read(work/'server-receipt.json')
    assert rc['readback_verified'] and rc['archive_state']=='server_verified'
    assert digest(read(D/'gem_address1.plan.json'))==rc['plan_sha256']
    for name in ['questions.json','test.py','conclusion.json']:
        assert file_sha(work/name)==next(x['sha256'] for x in rc['artifacts'] if x['name']==name)
    assert file_sha(work/'test.py')==file_sha(HERE/'p4432_address.py')
    parent=read(work/'conclusion.json')
    assert parent['anchor_pass'] and parent['metrics']['disc']['eligible']==0
    model=MODELS['gem']
    tok=Tokenizer.from_file(str(ROOT/'models/hf'/model/'tokenizer.json'))
    ab=[read(work/'questions.json') for _ in range(2)]
    for a,b in zip(*[q['cases'] for q in ab],strict=True):
        if a['cue']!='query':continue
        for r,word in zip([a,b],['底色','代号']):
            base=r['base'];assert r['text'].startswith(base)
            txt=base+'第一步，请查看三张图卡各自的'+word+'。'+r['text'][len(base):]
            v=tok.encode(txt,add_special_tokens=False)
            assert tok.decode(v.ids)==txt and all(tok.decode(v.ids+[i])==txt+c for c,i in zip(C,ab[0]['design']['color_ids']))
            ids=[2]+v.ids
            p=r['pos'][-3]+1
            assert ids[:p]==r['ids'][:p] and ids[p+14:]==r['ids'][p:]
            r['pos'][-2]+=14;r['pos'][-1]+=14
            assert r['pos'][-1]+1==len(ids)
            r.update(text=txt,ids=ids)
        assert a['pos']==b['pos'] and sum(i!=j for i,j in zip(a['ids'],b['ids'],strict=True))==2
    for q,arm,word in zip(ab,['focus','tag'],['底色','代号']):
        cfg=q['design']
        crit=cfg['criteria']+' Post-result measurement check only. Same names, marked addresses and cue prefixes. Add exactly 14 tokens before every read query. Compare two fixed variants differing only at two consecutive token positions. Primary is fraction of correct unedited triples; secondary is strict nine after the same automatic write. Descriptive only. Count a useful calibration if both splits >=80% in the same arm. Do not reinterpret original gate. Ignore refitted final unit and scalar in this comparison.'
        cfg.update(criteria=crit,cue_control=word,parent_address=rc['run_id'])
        prep.prepare('gem_'+arm+'1','p4432_address.py',model,q,[],
            'P4432 Gemma3 同色题补充校准，等长前缀要求查看'+word,
            '固定三卡、分词、前置寻址与坐标写入，问题前加等长文本。只互换底色和代号两词。',
            '裸题初态全败可能依赖提问格式，增加一条查看指令可能恢复初态，若两种等长提示结果接近则不能归因于底色二字。',
            '命令位置、长度、词频、代号帮助绑定、问题重复、短模板和强制选择。',
            crit,'card-address-v1',4432,dict(layers=list(range(35)),readouts=['cue','colour','query_end'],
            boundary='raw BF16 and pre-query QK scores'),'All groups previously used. Diagnostic only.',
            'CUDA BF16 causal SDPA',dependencies=[file_sha(Path(__file__))])
if __name__=='__main__':prepare(sys.argv[1])
