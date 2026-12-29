from p4704_panel import *
prev04=R
R=P/'p4705'
frames=[i for i in range(32)if (i>>1).bit_count()%2==1]
def build(tag):
    src=read(prev04/f'{tag}.json')
    tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
    binary=[dict(r,index=j)for j,r in enumerate(src['rows'])if j%32 in frames]
    assert len(binary)==1024
    three=[]
    labels=['small','medium','large']
    letters=['A','B','C']
    for g,x in enumerate(read(prev02/'groups.json')[32:]):
        names=x['words']+[x['ref']]
        for mode,cues in enumerate([labels,['tiny','average','big'],letters,['X','Y','Z']]):
            for rot in range(3):
                def code(j):return (j+rot)%3
                prefix=' '.join('The '+(letters if mode==2 else labels)[code(j)]+' object is the '+name+'.'for j,name in enumerate(names))
                for j in range(3):
                    text=prefix+' Look at the '+cues[code(j)]+' object. What color is it? The answer:'
                    ids=tok.encode(text).ids
                    assert len(ids)==len(binary[0]['ids'])
                    pos=[len(ids)-33+8*q for q in range(3)]
                    for a,name in zip(pos,names):
                        assert ids[a:a+2]==tok.encode(' '+name,add_special_tokens=False).ids
                    three.append(dict(group=g,mode=mode,rot=rot,slot=j,text=text,ids=ids,loc=pos))
    for i,d in enumerate(three):
        other=three[i//3*3+(i+1)%3]
        assert [k for k,(a,b)in enumerate(zip(d['ids'],other['ids']))if a!=b]==[len(d['ids'])-11]
    return dict(rows=binary,three=three,model=src['model'],colors=src['colors'])
if __name__=='__main__':
    check_write(R,5<<30);R.mkdir(exist_ok=True)
    assert not (R/'seal.json').exists()
    for tag in MODELS:
        v=build(tag);write(R/f'{tag}.json',v)
        print(tag,v['three'][11*36+9]['text'],v['rows'][512+11*16+frames.index(15)]['text'])
