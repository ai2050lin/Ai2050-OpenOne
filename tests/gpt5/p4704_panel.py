from p4703_panel import *
prev03=R
R=P/'p4704'
def prepare(tag):
    src=read(prev02/f'{tag}.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    out=[]
    sets=[set(),set()]
    for j,a in enumerate(src['rows'][::2]):
        shift=j>=1024
        text=a['text'].replace(' Focus on the ',' Look at the ') if shift else a['text']
        ids=tok.encode(text).ids
        assert len(ids)==len(a['ids']) and a['ids'][-11:]==ids[-11:]
        b=a['lo']+(8 if a['first'] else -8)
        sets[shift].update([tuple(ids[u:u+2])for u in (b,a['lo'])])
        out.append(dict(a,text=text,ids=ids,reflo=b))
    assert len(sets[0]&sets[1])==0 and list(map(len,sets))==[64,64]
    for j,a in enumerate(out):
        assert [i for i,(x,y)in enumerate(zip(a['ids'],out[j^1]['ids'])) if x!=y]==[len(a['ids'])-11]
    return dict(src,rows=out)
if __name__=='__main__':
    check_write(R,5<<30)
    R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    for tag in MODELS:
        d=prepare(tag)
        print(tag,d['rows'][1024]['text'])
        write(R/f'{tag}.json',d)
