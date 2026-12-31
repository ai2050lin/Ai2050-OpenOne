"""Unblinded manual reading by assistant of the emitted three-token fragments. Order matches test. No imputation."""
from p4758_score import *
from collections import Counter
labels={'S':'支持目标义或兼容类属','W':'明确指向同词另一场景义','O':'偏离目标但不足以认定串义','U':'不足判断','G':'引导或格式未给出内容'}
base={"qwen":"SSOOSSOSSSUOSSOUUSUSSUSOSSOSSSSUSSUSUSUSSSSOSSUUUSSUUUSUSSUSOSUOSSUUOSSSSSSSSSSOSSSSSSSSSSUUSSSSOUOSSSSSSUUUSSUSOSSUSUSUSUSSSSSUSSSSSWUSUSUSSSSSSUUUUSSUSSSOSSSSSOSSSSOSSGSSSSSSSUUSSUSSSSSUUUUS","glm":"SUOUUSOUOOOOSSOUUSUUUUUUUSUUSUSUSOOOUSSUSWSOUUUOSUUUUSSSSSUOOSOUUSOUSSSSSUOSSOSOSUSSSSUSSUUUOUSSOUOSSOSSSUUUSSUUOUSSUUSUSSUUSSUUSSSSSUOUUSUSSSSSUUUUOSSUSSUSSSSSUOSSSSOUSSSSSUSSSUUSSUUUUSUUUUUU","llama":"SSOUSSOSUSSOSSOUUUSSSSSUUSUSSUSSSSUSUSOSSSSOSSUSUUOUUUSUSSUSSSOUOSOOSSOSSSSSSSSOSSSSSUSSSUUUOUSSUSOUSSSSSUUOSSSSSSSSSSSUSSUSSUSUSSSSSSUSUSWSSSUSSUOSOUUSUSSOSSSSSOSSSSUSSOSOSOSSSUSSSOSSSSSUUUSS"}
changes={'qwen':{182:'OOU',453:'OSO',460:'SOO'},'glm':{142:'OOO',294:'SUU',412:'SSS',430:'SUU',431:'UUU',437:'SSS',486:'UUU'},'llama':{133:'SSS',173:'SUU',341:'UOO',374:'UUU'}}
def examine(k):
    doc=read(R/f'{k}.json')
    f=read(R/k/'free.json')
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    records=[]
    for j,idx in enumerate(test.tolist()):
        texts=[tok.decode(f['tokens'][j+192*a],skip_special_tokens=False)for a in range(3)]
        first=[f['tokens'][j+192*a][0]for a in range(3)]
        marks=[v in doc['rows'][idx]['target']for v in first]
        alt=[v in doc['rows'][idx^1]['target']for v in first]
        guide=[tok.decode([v],skip_special_tokens=False).lower().strip() in ['the','an','a','another','some','very','special','general','kind','type','form','specific','particular','something','what','"','“','.',':',',','-','one','other','new']for v in first]
        flags=changes[k].get(idx,base[k][j]*3)
        assert len(flags)==3 and flags[0]==base[k][j] and all(v in labels for v in flags)
        assert (len(set(texts))>1)==(idx in changes[k]),(k,idx,texts)
        for n in range(3):
            assert all(texts[n]!=texts[l] or flags[n]==flags[l]for l in range(3))
        records.append(dict(id=idx,words=texts,status=flags,marker=marks,opposite=alt,guideFirst=guide))
    tally=[]
    for i in range(3):
        tally.append(dict(totals=dict(Counter(o['status'][i]for o in records)),
           outsideSupport=sum(o['status'][i]=='S'and not o['marker'][i]for o in records),
           guide=sum(o['guideFirst'][i]for o in records),opposite=sum(o['opposite'][i]for o in records)))
    return dict(labels=labels,counts=tally,records=records,wrongAfter=[o['id']for o in records if o['status'][:2]=='SW'],changes=[o for o in records if len(set(o['words']))>1])
if __name__=='__main__':
    for k in MODELS:
        assert len(base[k])==192
        v=examine(k);write(R/f'{k}_review.json',v)
        print(k,v['counts'],v['wrongAfter'])
