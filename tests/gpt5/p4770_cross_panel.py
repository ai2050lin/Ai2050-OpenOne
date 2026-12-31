"""Exploratory follow-up frozen after the first held shard. Independent names."""
from p4770_panel import *
newCities="""Edmonton Calgary Ottawa Winnipeg Halifax Saskatoon
Austin Phoenix Cleveland Nashville Memphis Baltimore Tucson Sacramento Orlando Indianapolis
Palermo Padua Antwerp Utrecht Riga Tallinn Vilnius Minsk
Jaipur Pune Ahmedabad Bengaluru Lucknow Surat Nagpur Hyderabad"""
newCountries="""Bhutan Maldives Jordan Kuwait Syria Tajikistan Turkmenistan Kyrgyzstan
Moldova Brunei Afghanistan Eritrea Mauritius Comoros Andorra Tuvalu
Liberia Benin Gabon Burundi Chad Guinea Djibouti Togo
Belize Guyana Suriname Bahamas Vanuatu Tonga Lesotho Gambia"""
def prep():
    lex=[newCities.split(),newCountries.split()]
    tk=Tokenizer.from_file(str(MODELS['llama']/'tokenizer.json'))
    old=set(LEX['city'].split()+LEX['country'].split()+cities.split()+countries.split())
    assert not set(sum(lex,[]))&old and all(len(set(g))==32 for g in lex), (set(sum(lex,[]))&old,list(map(len,lex)))
    rs=[];seq=[];reg=[]
    for slot in range(32):
        for c in range(2):
            word=lex[c][slot]
            for u in [0,1]:
                for v in [0,1]:
                    pair=[labels[u][0],labels[v][1]]
                    for rev in [0,1]:
                        line='Choose the category: '+' or '.join(pair[::1 if not rev else -1])+'.'
                        for swap in [0,1]:
                            demos=['Item: '+o+'\n'+line+'\nAnswer: '+pair[j]for j,o in enumerate(['Tokyo','Canada'])]
                            prior='\n\n'.join(demos[::1 if not swap else -1])+'\n\n'
                            text=prior+'Item: '+word+'\n'+line+'\nAnswer:'
                            z=tk.encode(text);lo=text.rindex(line)
                            code=[1 if h>len(prior)+6 and l<lo-1 else 2 if lo<=l<lo+len(line)else 0 for l,h in z.offsets]
                            assert tk.decode([t for t,i in zip(z.ids,code)if i==1]).strip()==word
                            rs.append(dict(text=text,word=word,obj=slot*2+c,category=c,slot=slot,form='cross',rev=rev,swap=swap,u=u,v=v,answer=pair[c],options=pair))
                            seq.append(z.ids);reg.append(code)
    assert len(set(map(tuple,seq)))==1024
    print(len(rs),max(map(len,seq)),rs[0])
    if 'check'in sys.argv:return
    assert not (R/'cross_seal.json').exists()
    write(R/'cross_input.json',dict(rows=rs,seq=seq,reg=reg))
    files=[src/'p4770_cross.py',Path(__file__),R/'cross_input.json',R/'cross_protocol.md',R/'seal.json',R/'main/lock.json',release/'vocabulary.json']
    write(R/'cross_seal.json',{str(k.relative_to(ROOT)):sha(k)for k in files})
if __name__=='__main__':prep()
