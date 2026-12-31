"""Exploratory, fixed-bag competition. Do not reselect upstream nodes."""
import p4774_main as x
from p4774_panel import *
def make():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'));d=read(R/'llama.json')
    rows=[];seq=[];reg=[]
    for f,items in [('country',C.splitlines()[16:]),('rock',K.splitlines())]:
        for n,pair in enumerate(items):
            for mode in [0,1,2]:
                labels=['paper']*3;labels[mode]='music'
                for order in range(2):
                    a,b=pair.split('|')[::1-2*order]
                    for pick in range(2):
                        key='AB'[pick];sem=int(pick==order)
                        header='Give the topic of the selected sentence. Ignore the tags.\nPossible topics include nation, stone, '+labels[0]+', food and sport.\n'
                        examples='\nA: He baked bread.\nB: We play tennis.\nSelected sentence: A\nTopic: food\nSelected sentence: B\nTopic: sport\n\n'
                        line1=f'A: {a}. (tag: {labels[1]})\n';line2=f'B: {b}. (tag: {labels[2]})\n'
                        text=header+examples+line1+line2+'Selected sentence: '+key+'\nTopic:'
                        y=tk.encode(text)
                        l=len(header+examples);m=l+len(line1);h=m+len(line2)
                        marks=[1 if b<=len(header)else 3 if l<b<=m else 2 if m<b<=h else 5 for a0,b in y.offsets]
                        assert tk.decode([y.ids[-4]])==' '+key
                        marks[-4]=4;marks[-1]=0
                        reg.append(marks);seq.append(y.ids)
                        rows.append(dict(row=len(rows),text=text,family=f,slot=n,location=mode,order=order,selected=pick,semantic=sem,
                                         answer='music'if sem else ('stone'if f=='rock'else 'nation')))
    assert len(set(map(tuple,seq)))==len(seq)==1152
    for i,v in enumerate(seq):
        assert v.count(4731)==1 and len(v)==len(seq[i^1])and sum(h!=k for h,k in zip(v,seq[i^1]))==1
        assert sorted(v)==sorted(seq[i//12*12+i%4])
    print(rows[0],len(seq[0]),max(map(len,seq)))
    if 'check'in sys.argv:return
    assert not(R/'select_seal.json').exists()
    write(R/'select_input.json',dict(seq=seq,reg=reg,rows=rows))
    files=[src/'p4774_select.py',R/'select_input.json',R/'select_protocol.md',R/'main/lock.json',R/'seal.json']
    write(R/'select_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
class Data:
    def __init__(self,d,start,n):
        start-=256;self.n=n;self.q=x.ar(n)
        self.x,self.p=x.lib.runner.inputs(d['seq'][start:start+n])
        self.reg=x.gpu([v+[0]*(x.s.W-len(v))for v in d['reg'][start:start+n]])
        self.proj=x.t.cat([x.s.load('model.layers.31.mlp.'+k+'_proj.weight',x.t.tensor(anchor))for k in ['gate','up']])*x.s.load('model.layers.31.post_attention_layernorm.weight')
    def get(self):return self.x[self.q,self.p]
def main(_):
    x.lib.Data=Data
    for i in [256,640,1024]:x.work(read(R/'select_input.json'),i,384,read(R/'main/lock.json'))
if __name__=='__main__':
    if 'check'in sys.argv or 'seal'in sys.argv:make()
    else:x.runtime.run(main,'select')
