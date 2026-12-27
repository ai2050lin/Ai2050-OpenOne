"""Restore intended new prompts on Llama. Keep old prompts and all original seals intact."""
from p4696_predict import *
import p4696_panel as panel
import p4696_stats as stats
aligned=B/'aligned'

def prepare():
    check_write(aligned,3*2**30)
    old.verify(B/'seal.json')
    old.verify(B/'llama_seal.json')
    q=read(B/'qwen.json')
    g=read(B/'glm.json')
    d=read(B/'llama.json')
    assert len(d['rows'])==len(q['rows'])==len(g['rows'])==904
    tok=Tokenizer.from_file(str(llama/'tokenizer.json'))
    bos=read(llama/'config.json')['bos_token_id']
    for row,a,b in zip(d['rows'],q['rows'],g['rows']):
        assert row['word']==a['word']==b['word']
        r=encode(tok,panel.frames[row['frame']],row['word'])
        if r['ids'][0]!=bos:
            r['ids']=[bos]+r['ids'];r['lo']+=1;r['hi']+=1
        assert row['text']!=r['text']==a['text']==b['text']
        assert 2*r['hi']-r['lo']<=len(r['ids'])-4
        assert row['ids'][row['lo']:row['hi']]==r['ids'][r['lo']:r['hi']]
        row.update(r)
    for i in range(0,904,4):
        assert len({(r['lo'],r['hi'],len(r['ids']))for r in d['rows'][i:i+4]})==1
    assert d['edges']==q['edges']==g['edges']
    aligned.mkdir()
    write(aligned/'llama.json',d)
    (aligned/'protocol.md').write_text((B/'protocol.md').read_text('utf8')+'\n'+time.strftime('%F %T')+
      ' 补测。原 llama.json 误引 P4694 问法，旧结果保留作同问对照。仅订正为与 qwen/glm 逐字相同的两新问。未改模型、训练组、算法、指标及阈值。物体已见，非独立盲测。','utf8')
    files=[B/'seal.json',B/'llama_seal.json',B/'lt/done.json',B/'l/done.json',aligned/'protocol.md',aligned/'llama.json',Path(__file__)]
    write(aligned/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    write(aligned/'llama_seal.json',read(B/'llama_seal.json'))
    print('904 aligned prompts',d['rows'][0],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='run':
        import p4696_run as worker
        if not aligned.exists():prepare()
        old.verify(aligned/'seal.json')
        old.verify(B/'seal.json')
        old.verify(B/'llama_seal.json')
        worker.B=aligned
        sys.argv[1:]=['llama','l']
        worker.start(worker.run)
    elif sys.argv[1]=='score':
        stats.B=aligned
        stats.main('llama')
