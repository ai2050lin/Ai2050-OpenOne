from p4798_freeze import *
from p4798_stats import groupids
def main():
    b=verified('base');d=read(R/'test.json');tk=Tokenizer.from_file(str(MODELS['glm']/'tokenizer.json'))
    fs=set(b[d['pairs'][j]]['family']for j in groupids(d,b)['primary'])
    rows=[];spans=[];seq=[]
    for i,x in enumerate(b[::2]):
        if x['food']or x['old']or x['seenFamily']or x['family']in fs or x['label']==b[2*i+1]['label']or x['form']not in [0,1]:continue
        for j in range(8):
            for a in b[2*i:2*i+2]:
                w=a['name'];part='果皮'if a['slot']=='skin'else '果肉';k=a['slot']
                text=[f'{w}：{part}颜色为',f'{w}的{part}颜色：',f'品名：{w}\n{part}颜色：',f'{w}\n{part}的颜色：',f'{w}，{part}的色泽为',f'名称：{w}\n{part}颜色通常是',f'{w} {part}颜色：',f'{w}\n{part}通常呈'][j]if x['form']==1 else [f'{w}\n{k} color:',f'Fruit: {w}\n{k.capitalize()} color:',f'Name: {w}\n{k.capitalize()} colour:',f'{w}\nColor of {k}:',f'{w}\n{k.capitalize()} color (typical):',f'{w}\nTypical color of the {k}:',f'Fruit: {w}. Its {k} is typically',f'{w} - {k} color:'][j]
                enc=tk.encode(text);lo=text.index(w);idx=[u for u,(l,r)in enumerate(enc.offsets)if r>lo and l<lo+len(w)]
                assert idx and idx[-1]<len(enc.ids)-1
                rows.append(dict(seq=len(rows),prompt=text,name=w,entity=a['entity'],form=j+10*x['form'],slot=k,label=a['label'],family=a['family'],fresh=a['fresh']))
                seq.append(enc.ids);spans.append(idx)
    assert len(set(a['prompt']for a in rows))==len(rows)and not {a['prompt']for a in rows}&{a['prompt']for a in b}
    assert not (R/'boost.json').exists()
    write(R/'more.json',dict(rows=rows,seq=seq,spans=spans,model=d['model']))
    write(R/'boost.json',links([R/'more.json',R/'supplement.md',R/'rerun.json']+[src/('p4798_'+k+'.py')for k in ['extend','additional','stats']]))
    print('Supplement',len(rows),len(set(a['family']for a in rows)))
if __name__=='__main__':main()
