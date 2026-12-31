"""New named entities relative to P4769. Eight categories reused solely for negative identity check."""
from p4769_panel import *
prior69=R;R=P/'p4770';release=base/'p4770'
cities="""Lisbon Porto Barcelona Seville Valencia Bilbao Zaragoza Malaga
Milan Venice Naples Turin Florence Bologna Genoa Verona
Munich Hamburg Frankfurt Stuttgart Cologne Dresden Leipzig Bremen
Vienna Salzburg Prague Warsaw Krakow Budapest Bratislava Sofia
Oslo Bergen Stockholm Helsinki Copenhagen Amsterdam Rotterdam Brussels
Athens Istanbul Ankara Izmir Bucharest Belgrade Zagreb Ljubljana
Dublin Glasgow Edinburgh Liverpool Manchester Birmingham Bristol Leeds
Shanghai Guangzhou Shenzhen Chengdu Wuhan Nanjing Hangzhou Tianjin
Osaka Kyoto Yokohama Nagoya Seoul Busan Bangkok Hanoi
Jakarta Manila Dhaka Karachi Lahore Delhi Chennai Kolkata
Sydney Melbourne Brisbane Adelaide Auckland Wellington Montreal Vancouver
Houston Seattle Denver Dallas Atlanta Miami Philadelphia Detroit"""
countries="""Portugal Germany Poland Austria Hungary Belgium Norway Finland
Denmark Ireland Iceland Greece Romania Bulgaria Croatia Serbia
Slovenia Slovakia Albania Estonia Latvia Lithuania Ukraine Belarus
Switzerland Luxembourg Armenia Azerbaijan Kazakhstan Uzbekistan Mongolia Nepal
Bangladesh Pakistan India Indonesia Malaysia Vietnam Laos Cambodia
Philippines Myanmar Turkey Israel Iraq Iran Oman Yemen
Egypt Morocco Algeria Tunisia Libya Sudan Ethiopia Uganda
Tanzania Rwanda Nigeria Senegal Mali Niger Cameroon Zambia
Zimbabwe Angola Mozambique Namibia Botswana Madagascar Malawi Somalia
Mexico Argentina Colombia Ecuador Uruguay Paraguay Bolivia Venezuela
Panama Honduras Guatemala Nicaragua Cuba Jamaica Haiti Barbados
Australia Fiji Samoa Malta Cyprus Lebanon Qatar Bahrain"""
G8=[1978,5335,8193,7906,11541,11085,11873,10439]
labels=[['city','country'],['municipality','nation'],['A','B']]
def prepare():
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    def enc(u):return tk.encode(u,add_special_tokens=False).ids
    w=[cities.split(),countries.split()]
    assert all(len(a)==len(set(a))==96 for a in w)and not set(sum(w,[]))&set(LEX['country'].split()+LEX['city'].split())
    rng=random.Random(4770)
    for a in w:rng.shuffle(a)
    groups=read(prior69/'main/lock.json')['groups']
    assert groups[3]==G8
    old=read(prior69/'calib_input.json')['rows'][641]['text'].split('\n\n')[:2]
    rows=[];seq=[];reg=[]
    for slot in range(96):
        for c in [0,1]:
            word=w[c][slot]
            for form in ['legacy','plain','alias','code']:
                key=labels[1 if form=='alias'else 2 if form=='code'else 0]
                for rev in [0,1]:
                    for swap in [0,1]:
                        mapping=([0,1] if rng.randrange(2)==0 else[1,0])if form=='code'else[0]
                        for flip in mapping:
                            ans=key[::1 if not flip else -1]
                            choices=key if form!='code'else [ans[g]+' = '+x for g,x in enumerate(labels[0])]
                            line='Choose the category: '+' or '.join(choices[::1 if not rev else -1])+'.'
                            if form=='legacy':
                                demos=old;tail=line+'\nUse the language of the question.\nQuote: Give a short answer.\nInstruction: Give a numbered list.\nAnswer:'
                            else:
                                tail=line+('\nAnswer with the letter:'if form=='code'else '\nAnswer:')
                                demos=['Item: '+o+'\n'+tail+' '+ans[j] for j,o in enumerate(['Tokyo','Canada'])]
                            prior='\n\n'.join(demos[::1 if not swap else -1])+'\n\n'
                            text=prior+'Item: '+word+'\n'+tail
                            z=tk.encode(text);code=[0]*len(z.ids)
                            for a,(l,h) in enumerate(z.offsets):
                                if l>=len(prior) and l<text.index('\n',len(prior)):
                                    if h>len(prior)+6:code[a]=1
                            lo=text.rindex(line)
                            for a,(l,h)in enumerate(z.offsets):
                                if lo<=l<lo+len(line):code[a]=2
                            assert 1 in code and 2 in code and z.ids[-1]==25
                            assert tk.decode([v for v,h in zip(z.ids,code)if h==1]).strip()==word
                            rows.append(dict(text=text,word=word,category=c,slot=slot,obj=slot*2+c,train=slot<16,form=form,rev=rev,swap=swap,flip=flip,answer=ans[c],options=ans))
                            reg.append(code);seq.append(z.ids)
    vocab=list(dict.fromkeys([v for g in labels for v in g]+['City','Country']))
    target=[enc(' '+v)for v in vocab]
    assert all(len(a)==1 for a in target)
    assert len(seq)==len(set(map(tuple,seq)))==3840
    print(vocab,target,len(seq),max(map(len,seq)),rows[18],flush=True)
    if 'check'in sys.argv:return
    check_write(R,6<<30);R.mkdir(exist_ok=False)
    fp=read(prior69/'verified.json')
    for path,h in fp.items():print(path,flush=True);assert sha(ROOT/path)==h
    doc=read(prior69/'llama.json');assert doc['model']==describe('llama')
    write(R/'verified.json',fp);write(R/'rows.json',rows)
    write(R/'llama.json',dict(model=doc['model'],seq=seq,reg=reg,cols=target,words=vocab,groups=groups))
if __name__=='__main__':prepare()
