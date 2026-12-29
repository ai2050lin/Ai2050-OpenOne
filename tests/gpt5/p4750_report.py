from p4750_score import *
def tables():
    out=['# P4750 固定末位查询与后续路由','两个层位分别运行。每个受体出现两次，统计主判以同色配对为重采单位。能量是十一色55个有符号分差交互的均方。中间层仅为最终归一化与词表权重下的近似读出。']
    result={};strict=[]
    with (R/'case_results.jsonl').open('w',encoding='utf8')as dest:
        for k in MODELS:
            doc=read(R/(k+'.json'));r=read(R/(k+'_scores.json'));x=r['interaction'];ex=read(R/(k+'_extra.json'))
            strict.append(set(r['season']['strictRows']))
            result[k]=dict(passed=r['passed'],meanJ2=x['E'],dropLocal=x['remove'],dropQ=x['clamp'],
                prediction={q:w['pct']['joint']for q,w in r['forecast'].items()},identity=r['season']['strict'])
            out+=[f'## {k}','|主判子项|均值|下界|上界|','|---|---:|---:|---:|']
            for name,z in r['tests'].items():
                out.append('|'+name+'|'+'|'.join(f'{val:.6g}'for val in z)+'|')
            out+=['','A 和 B 为实际减去反事实的交互能量。C 和 D 为对照预测风险减去联合预测风险。区间为双侧99.5833%。',
                  '','|相对训练均值减误 %|零|长度|嵌入|hs8|联合|','|---|---:|---:|---:|---:|---:|']
            for name,m in r['forecast'].items():
                z=m['pct'];out.append('|'+name+'|'+'|'.join(f'{z[q]:.3f}'for q in ['zero','len','emb','h8','joint'])+'|')
                if name=='j':out.append('|先预测再相乘|'+'|'.join(f'{z[q+"Plug"]:.3f}'for q in ['zero','len','emb','h8','joint'])+'|')
            out+=['','a、v、j 分别是物名注意力变化、V 变化、头内乘积。out 计三个末端分差效应，selOut、valOut、jOut 为三项单列，pair 为同色双向 J 差。','',
                  '|单层干预|读出层|自由后续 J²|去乘积 J²|固定后续 Q 的 J²|','|---|---|---:|---:|---:|']
            for key,z in sorted(x['trace'].items()):
                out.append('|B'+key.replace('_','|B')+'|'+'|'.join(f'{p:.6f}'for p in z)+'|')
            out+=['','### 身份与跨属性','同名型错物同时换 K、V 造成损伤。真、错分别用另名型的同物或错物同时替换两路。混配按 K 在前。新增损伤仅计自然及同型错物双换均正确的受体。','',
              '|组|子集|行|受损|真救|错救|真错|错真|安全|真损|错损|真 E|错 E|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for g in ['test','color','season']:
                for key,v in r[g].items():
                    if key=='strictRows':continue
                    if not v['n']:out.append(f'|{g}|{key}|0|—|—|—|—|—|—|—|—|—|—|');continue
                    out.append(f'|{g}|{key}|'+ '|'.join(map(str,[v['n'],v['damage'],*v['rescues'][5:9],v['safe'],*v['extra'][5:7],*[round(q,6)for q in v['E'][5:7]]]))+'|')
            out+=['','test 是 P4749 同色集，color、season 为同色异季池。equal 限同名型互换等长，qual 限新问该属性全对，bothNew 限新问两属性，old 限旧两问两属性，full 二者兼有。strict 以各自 qual 或 full 再要求受体与两个异名供体均无重叠，eqStrict 另限两名供体等长。',
                  '',f"花季全池真名减错物的正确季对另一季分差变化 {ex['season']['all']['gapCI']}。按配对的探索性区间。"]
            for part,order,arms in [('train',['train'],5),('test',['test','color','season'],12)]:
                a=np.load(R/k/(part+'.npz'));y=a['logits'].reshape(2,arms,-1,15)
                top=a['tokens'][:,:,0].reshape(2,arms,-1)
                idx=0
                for g in order:
                    for j,rec in enumerate(doc[g]):
                        off=11 if g=='season'else 0
                        hit=y[:,:,idx,off:15 if off else 11].argmax(-1)+off
                        dest.write(json.dumps(dict(model=k,part=g,row=j,index=idx,text=rec['text'],source=doc[g][j^2]['name'],
                            gold=vocab[rec['gold']],winner=hit.tolist(),correct=(hit==rec['gold']).astype(int).tolist(),
                            top=top[:,:,idx].tolist(),raw=f'{k}/{part}.npz',arms=f'{k}/arms.json'),ensure_ascii=False)+'\n')
                        idx+=1
                assert idx==y.shape[2]
    result['commonStrict']=sorted(set.intersection(*strict))
    write(R/'conclusion.json',result)
    (R/'tables.md').write_text('\n'.join(out)+'\n','utf8')
if __name__=='__main__':tables()
