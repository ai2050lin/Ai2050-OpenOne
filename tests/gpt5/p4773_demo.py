"""Additional example-driven conflict test. No change in groups, coefficients or arms."""
import p4773_cross as x
from p4773_panel import *
def generate():
    prev=read(R/'cross_input.json')
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    # Exclude any exemplar name that is a probe
    items=[('Oslo','country','city'),('Norway','country','country'),('Athens','city','city'),('Denmark','city','country')]
    assert not set(z[0]for z in items)&{r['entity']for r in prev['rows']}
    rows=[];seq=[];reg=[]
    for a in prev['rows']:
        e=a['entity'];f=a['target'];w=('city' if f=='country'else 'country')if a['flip']else f
        key=['Word','Category'][a['ask']]
        text='Read the label and identify the real category of the place.\n'
        for name,printed,real in items[::1-2*a['order']]:
            text+=f'\nPlace: {name}\nLabel: {printed}\nWord: {printed}\nCategory: {real}\n'
        start=len(text)
        text+=f'\nPlace: {e}\nLabel: {w}\n{key}:'
        y=tk.encode(text);mark=[1 if b<start else 2 if b<text.index('Label:',start) else 3 for b,c in y.offsets]
        mark[-4:]=[4,3,5,0]
        assert y.ids[-4] in [3224,3363]
        reg.append(mark);seq.append(y.ids);rows.append(dict(a,text=text))
    for i,u in enumerate(seq):
        assert len(u)==len(seq[i^1])==len(seq[i^2]) and sum(m!=n for m,n in zip(u,seq[i^1]))==1
    print(len(rows),max(map(len,seq)),rows[2]['text'])
    assert not (R/'demo_seal.json').exists()
    write(R/'demo_input.json',dict(rows=rows,seq=seq,reg=reg))
    files=[src/'p4773_demo.py',R/'demo_input.json',R/'demo_protocol.md',R/'cross_seal.json',src/'p4773_cross.py',R/'main/lock.json']
    write(R/'demo_seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
def run(d):
    x.runner=x.orig.runner;x.Cross.get=x.orig.Data.get;x.orig.Data=x.Cross
    x.work(read(R/'demo_input.json'),0,512,read(R/'main/lock.json'))
if __name__=='__main__':
    if 'seal'in sys.argv:generate()
    else:x.runtime.run(run,'demo')
