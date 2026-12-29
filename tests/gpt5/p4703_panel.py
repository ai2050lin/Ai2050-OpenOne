from p4702_panel import *
prev02=R
R=P/'p4703'
def material(tag):
    d=read(prev02/f'{tag}.json')
    rows=d['rows'][N*64:]
    assert len(rows)==2048
    for i,r in enumerate(rows):
        tok=r['ids'];other=rows[i^1]['ids']
        assert [k for k in range(len(tok))if tok[k]!=other[k]]==[r['lo'],r['lo']+1]
        assert tok[-10:]==rows[0]['ids'][-10:]
        assert rows[i^2]['chosen']!=r['chosen']
    return dict(d,rows=rows,cal=d['cal'][3*N:])
if __name__=='__main__':
    check_write(R,4<<30)
    R.mkdir(exist_ok=True)
    for tag in MODELS:
        d=material(tag)
        print(tag,len(d['rows']),d['rows'][0]['text'])
        write(R/f'{tag}.json',d)
