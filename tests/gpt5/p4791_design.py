from p4791_panel import *
U=R/'upstream'
def design(rows,upper=False):
    out=[];n=0
    for j,r in enumerate(rows):
        for f,prompt in enumerate(r['prompts']):
            arms=['raw','off','ctrl','nine','alone','plus','minus'] if not upper else ['raw','G','U','GU','match','rescue','swap']
            for a in arms:
                branch=dict(G=1,U=2,GU=3,match=4,rescue=3).get(a,0)
                out.append(dict(seq=n+branch,orig=n,row=j,form=f,arm=a,tokens=[],text='',stop=None,logit=[],lp=[],rival=[]))
            n+=5 if upper else 1
    return out
def freeze():
    check_write(R,10<<30);U.mkdir(exist_ok=True)
    rows=read(R/'panel.json');tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    for root in [R,U]:
        assert not (root/'seal.json').exists()
        if root==U:write(U/'panel.json',rows)
        doc=read(old/'glm.json');doc.update(seq=[],spans=[],groups=read(R/'groups.json'),upper=root==U)
        for r in rows:
            for text in r['prompts']:
                rep=tk.encode(text);s=text.lower().index(r['name'].lower())
                span=[j for j,(a,b)in enumerate(rep.offsets)if b>s and a<s+len(r['name'])]
                assert span
                for _ in range(5 if root==U else 1):
                    doc['seq'].append(rep.ids);doc['spans'].append(span)
        print(root,len(doc['seq']),len(design(rows,root==U)),max(map(len,doc['seq'])),set(x[-1]for x in doc['seq']))
        write(root/'glm.json',doc)
        write(root/'seal.json',{str(f.relative_to(ROOT)):sha(f)for f in [*src.glob('p4791*.py'),root/'glm.json',root/'panel.json',R/'groups.json',R/'power.json',R/'discovery/seal.json',R/'discovery/glm/done.json',R/'verified.json',R/'protocol.md']})
if __name__=='__main__':freeze()
