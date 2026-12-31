from p4767_panel import *
prior67=R;R=P/'p4768';release=base/'p4768'
attr=['color','shape','texture']
forms=[
 ('Subject: ','Answer:',[
    (['What is its usual '+a+'?'for a in attr],['Give a short answer.','Give a numbered list.']),
    (['Name its common '+a+'.'for a in attr],['Answer in one word.','Answer with numbered items.'])]),
 ('物品：','回答:',[
    (['请说出它的'+a+'。'for a in ['颜色','形状','质地']],['请简短回答。','请编号列举。']),
    (['它通常是什么'+a+'？'for a in ['颜色','形状','质地']],['请用一句话回答。','请用编号列表回答。'])]),
 ('Tema: ','Respuesta:',[
    (['Describe su color habitual.','Describe su forma habitual.','Describe su textura.'],['Da una respuesta corta.','Da una lista numerada.']),
    (['¿De qué color es?','¿De qué forma es?','¿Qué textura tiene?'],['Responde en una palabra.','Haz una lista numerada.'])])]
def panel():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    pool=read(prior67/'rows.json')
    rows=[];ss=[];regions=[]
    # Labels span object phrase, property question, format instruction; other = fixed context.
    for train in [True,False]:
        for obj in range(128):
            if (obj%16<8)!=train:continue
            for l,(pre,end,variants)in enumerate(forms):
                w=next(z['word']for z in pool if z['concept']==obj and z['lang']==l)
                for frame,(tasks,formats)in enumerate(variants):
                    if train and frame:continue
                    group=[]
                    for a,q in enumerate(tasks):
                        for style,inst in enumerate(formats):
                            parts=[q,inst]if not frame else [inst,q]
                            text=pre+w+'\n'+(''if l==1 else ' ').join(parts)+'\n'+end
                            z=tk.encode(text);group.append((len(z.ids),z.ids[-1],text))
                            code=[3]*len(z.ids)
                            for j,v in enumerate((w,q,inst)):
                                start=len(pre)if not j else text.index(v,len(pre)+len(w))
                                for u,(i,k)in enumerate(z.offsets):
                                    if k>start and i<start+len(v):
                                        assert code[u]==3
                                        code[u]=j
                            assert all(i in code for i in range(4))and code[-1]==3
                            regions.append(code);ss.append(z.ids)
                            rows.append(dict(text=text,train=train,obj=obj,word=w,lang=l,task=a,style=style,frame=frame))
                    assert len(set(v[:2]for v in group))==1,group
    assert len(rows)==len(set(map(tuple,ss)))==3456
    assert len(set(q[-1] for q in ss))==1
    print(len(ss),max(map(len,ss)),ss[0][-1],rows[0],rows[-1])
    return rows,ss,regions
if __name__=='__main__':
    rows,seq,reg=panel()
    if 'check'in sys.argv:quit()
    R.mkdir(exist_ok=True);check_write(R,8<<30)
    doc=read(prior67/'llama.json');assert doc['model']==describe('llama')
    fp=read(prior67/'verified.json')
    for f,h in fp.items():print(f,flush=True);assert sha(ROOT/f)==h
    write(R/'verified.json',fp);write(R/'rows.json',rows);doc.update(seq=seq,reg=reg)
    write(R/'llama.json',doc)
