"""Supplement. Equal length within each entity, incongruent printed label, new places."""
from p4773_main import *
places=['','']
places[0]='''France Spain Italy Sweden Canada Brazil Peru Chile China Japan Thailand Kenya Ghana Belize Afghanistan Jordan Syria Kuwait Bhutan Maldives Benin Gabon Mauritius Brunei Liberia Togo Bahamas Suriname Eritrea Lesotho Guyana Chad'''
places[1]='''Paris London Madrid Rome Tokyo Beijing Moscow Chicago Mumbai Berlin Toronto Cairo Boston Taipei Nairobi Lima Santiago Havana Kingston Quito Ottawa Phoenix Orlando Nashville Austin Pittsburgh Sacramento Baltimore Tampa Portland Honolulu Cincinnati'''
def prepare():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    rows=[];seq=[];reg=[];cityid=read(R/'llama.json')['cols'][2][0]
    for h,bank0 in enumerate(places):
        assert len(set(bank0.split()))==32
        for slot,e in enumerate(bank0.split()):
            for order in [0,1]:
                for flip in [0,1]:
                    for ask in [0,1]:
                        w=['country','city'];label=w[h^flip]
                        question=['printed word','place category'][ask]
                        text='Choose one answer: '+' or '.join(w[::1-2*order])+f'.\nPlace: {e}\nPrinted word: {label}\nWhat is the {question}?\nAnswer:'
                        x=tk.encode(text)
                        mark=[1 if a<text.index(e)else 2 if a<text.index(e)+len(e)else 3 for a,b in x.offsets]
                        mark[max(i for i,v in enumerate(x.ids)if v in [3224,cityid])]=4
                        mark[-2:]=[5,0]
                        rows.append(dict(text=text,entity=e,slot=slot,target=w[h],answer=w[h]if ask else label,order=order,flip=flip,ask=ask,
                                         left='country',right='city',seen=e in countries.split()+cities.split()))
                        seq.append(x.ids);reg.append(mark)
    assert len(set(map(tuple,seq)))==512
    for i,a in enumerate(seq):
        assert len(a)==len(seq[i^1])==len(seq[i^2]) and a[-3:]==seq[i^1][-3:]
    print(len(rows),sum(x['seen']for x in rows)//8,rows[2],seq[2],seq[3])
    if 'check'in sys.argv:return
    assert not (R/'cross_seal.json').exists()
    write(R/'cross_input.json',dict(seq=seq,reg=reg,rows=rows))
    files=[src/'p4773_cross.py',R/'cross_input.json',R/'cross_protocol.md',R/'main/lock.json',R/'seal.json']
    write(R/'cross_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
class Cross:
    def __init__(self,d,start,n):
        self.rows=d['rows'];self.q=ar(n);self.n=n
        self.x,self.p=runner.inputs(d['seq']);self.reg=gpu([v+[0]*(s.W-len(v)) for v in d['reg']])
        self.proj=lens(None,G8)
def cross(d):
    orig.Data=Cross
    work(read(R/'cross_input.json'),0,512,read(R/'main/lock.json'))
if __name__=='__main__':
    if 'seal'in sys.argv or 'check'in sys.argv:prepare()
    else:runtime.run(cross,'cross')
