"""Admit complete equal-length quartets only. No model scores used."""
from p4696_predict import *
import p4694_panel as original
def make():
    check_write(B,2<<30)
    assert not (B/'llama_seal.json').exists()
    registry=P/'p4695/sha256.json'
    hashes=read(registry)
    meta=read(P/'p4695/meta.json')['files']
    for k,h in hashes.items():
        assert (llama/k).stat().st_size==meta[k]['size']
        if 'lfs'in meta[k]:assert h==meta[k]['lfs']['sha256']
        else:assert sha(llama/k)==h
    tok=Tokenizer.from_file(str(llama/'tokenizer.json'))
    bos=read(llama/'config.json')['bos_token_id']
    names=read(P/'p4609/qwen.json')['names']
    cols=[[tok.encode(w,add_special_tokens=False).ids for w in group]for group in names]
    cols=[[v[0]for v in group if len(v)==1]for group in cols]
    print('colors',list(map(len,cols)))
    assert all(cols) and len(set(sum(cols,[])))==len(sum(cols,[]))
    for label,folder,questions in [('lt',prev,original.frames),('llama',B,frames)]:
        rows=[];edges=[];source=[]
        for gi,obj in enumerate(read(folder/'groups.json')):
            packed=[]
            for f,template in enumerate(questions):
                rr=[encode(tok,template,word) for word in obj['words']]
                for r in rr:
                    if r['ids'][0]!=bos:
                        r['ids']=[bos]+r['ids'];r['lo']+=1;r['hi']+=1
                packed.append(rr)
            if not all(len(set((r['lo'],r['hi'],len(r['ids']))for r in rr))==1 and all(2*r['hi']-r['lo']<=len(r['ids'])-4 for r in rr)for rr in packed):continue
            q=len(source);source.append(gi)
            for f,rr in enumerate(packed):
                start=len(rows)
                for j,r in enumerate(rr):
                    rows.append(dict(r,frame=f,group=obj['group'],quartet=q,obj=4*q+j))
                    edges.extend([[start+j,start+k]for k in range(4)if j!=k])
        assert len(source)>=20
        print(label,len(source),len(rows),len(edges),rows[0])
        write(B/f'{label}.json',dict(rows=rows,edges=edges,source=source,colors=cols))
    files=[registry,B/'lt.json',B/'llama.json',Path(__file__),B/'seal.json',llama/'tokenizer.json',llama/'config.json']
    write(B/'llama_seal.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
if __name__=='__main__':make()
