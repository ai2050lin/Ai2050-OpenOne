"""Material, model and tokenizer seal. Local disk only."""
from pathlib import Path
import hashlib,json,time,sys
from deploy.storage_policy import check_write
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'tests/gpt5/result'
R=P/'p4609'
O=P/'p4604'
Q=ROOT/'models/hf/Qwen3-14B'
G=ROOT/'models/hf/glm4-9b-chat-hf'
def read(f):return json.loads(f.read_text('utf8'))
def write(f,x):f.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
def sha(f):
    with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def panel():
    check_write(R,20*2**30)
    assert not (R/'seal.json').exists()
    assert sha(O/'final.json')=='72b0dfa32d870de5bf464dc66327423eac885f0e2610a82c54f5c23b85b6c7a1'
    a=P/'p4602'
    assert sha(a/'panel.json')==read(a/'seal.json')['panel']
    for f in ['panel.json','assoc2/local/h19.npy','assoc2/local/x0.npy','assoc2/local/x8.npy','grad2/local/scores.npy','grad2/offline_plan.json']:
        assert sha(O/f)==read(O/'final.json')['files']['tests/gpt5/result/p4604/'+f]
    d=read(a/'panel.json');p=read(O/'panel.json');ids=p['indices']
    orig=read(O/'grad2/offline_plan.json')
    pair=[d['pairs'][i]for i in ids]
    assert len(set(u['family']for u in pair))==32
    rows=[u for i in ids for u in d['rows'][16*i:16*i+16]]
    qt=Tokenizer.from_file(str(Q/'tokenizer.json'))
    names=[[qt.decode([k])for k in v]for v in orig['choices']]
    for tag,folder in [('glm',G),('qwen',Q)]:
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        colors=[[tok.encode(s,add_special_tokens=False).ids for s in v]for v in names]
        assert all(len(k)==1 for v in colors for k in v)
        colors=[[k[0]for k in v]for v in colors]
        assert len(set(sum(colors,[])))==48
        def make(r):
            s=r['text'];name=s.split('\n')[-1 if 'q'not in r else -2]
            pre,post=s.rsplit('\n'+name,1)
            x=tok.encode(s).ids;start=len(tok.encode(pre+'\n').ids);end=start+len(tok.encode(name,add_special_tokens=False).ids)
            assert x==tok.encode(pre+'\n').ids+tok.encode(name,add_special_tokens=False).ids+tok.encode(post,add_special_tokens=False).ids,(tag,s)
            if tag=='qwen':assert x==r['ids'] and r['start']==start and r['end']==end
            return dict(r,ids=x,start=start,end=end)
        rr=list(map(make,rows));ne=[make(v)for i in ids for v in p['neutral'][8*i:8*i+8]]
        width=max(len(r['ids'])for r in rr+ne)
        print(tag,width,flush=True)
        write(R/(tag+'.json'),dict(rows=rr,neutral=ne,pairs=pair,ids=ids,colors=colors,names=names,width=width))
    files={}
    for folder in (G,Q):
        for f in sorted(folder.iterdir()):
            if f.suffix not in ['.json','.safetensors','.txt']:continue
            h=sha(f)
            if folder==Q:assert h==orig['snapshot']['hashes'][f.name]
            files[str(f.relative_to(ROOT))]=h
            if f.suffix=='.safetensors':print(time.strftime('%H:%M:%S'),folder.name,f.name,flush=True)
    for f in [R/'protocol.md',R/'glm.json',R/'qwen.json',Path(__file__),O/'final.json',a/'panel.json']:files[str(f.relative_to(ROOT))]=sha(f)
    write(R/'seal.json',files)
if __name__=='__main__':panel()
