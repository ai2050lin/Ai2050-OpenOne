from p4749_extra import *
names=['自然','受损','物名K','物名V','物名KV','问段K','双K','物名V+问段K','物名KV+问段K','问段V','物名K+问段V','双V','物名KV+问段V','问段KV','问段KV+物名K','问段KV+物名V','全部恢复',
'真名物名V','错物物名V','真名问段V','错物问段V','真名双V','错物双V','随机双V','反向真名双V','真名双V+自身K','错物双V+自身K']
def tables():
    out=['# P4749 逐项读数','新问法每模型 259 同色对 × 两物 × 两名称。各臂与自然比较，首词命中仅指标准空格颜色 token。救回以原对后错为分母，新增损伤以原对受损仍对为分母。跨名供体只换 V 变化，末位入口统一受损（自然回放除外）。']
    cases=(R/'case_results.jsonl').open('w',encoding='utf8')
    result={};common=[];joint=[]
    for k in MODELS:
        d=read(R/(k+'.json'));s=read(R/(k+'_results.json'));u=s['new'];ext=read(R/(k+'_explore.json'))
        common.append(set(s['validPairs']));joint.append(set(s['qualifiedNames']))
        result[k]=dict(tests=u['pass'],n=u['n'],removed={names[j]:u['removed'][j]for j in [2,3,4,5,9,13,6,11,16,21,22]},
            risk=u['forecastPct'],aliasPairs=s['validPairs'],aliasDamage=s['qualified']['damage']if s['qualified']['n']else 0)
        for part in ['train','test']:
            dat=np.load(R/k/(part+'.npz'));y=dat['logits'].astype(float);tok=dat['tokens'][:,:,0]
            e=e55(y-y[0]);q=y.argmax(2)
            for i,v in enumerate(d[part]):
                gold=v['gold']
                cases.write(json.dumps(dict(model=k,split=part,index=i,text=v['text'],gold=vocab[gold],winner=q[:,i].tolist(),
                    hit=(q[:,i]==gold).astype(int).tolist(),E=e[:,i].tolist(),token=tok[:,i].tolist(),
                    raw=f'{k}/{part}.npz',arms=f'{k}/arms.json'),ensure_ascii=False)+'\n')
        out+=[f'## {k}',f'阻断使 {u["damage"]}/{u["acc"][0]} 行失去正确答案，仍对 {u["safe"]} 行。','',
              '|索引|条件|E|减误 %|恢复|新增损伤|十一色命中|首词命中|平均 KL|','|---:|---|---:|---:|---:|---:|---:|---:|---:|']
        for j,name in enumerate(names):
            out.append(f'|{j}|{name}|{u["E"][j]:.5f}|{u["removed"][j]:.2f}|{u["recovered"][j]}|{u["extra"][j]}|{u["acc"][j]}|{u["first"][j]}|{u["kl"][j]:.5f}|')
        out+=['','### 路径预测及配对区间','相对训练常数减误。同色物体间作差为追加分析，按同一名型相减，基线零差异。','',
              '|参照|已见问法 %|新问法 %|新问法同色物体间差 %|物名 K %|物名 V %|问段 K %|问段 V %|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for key,v in u['forecastPct'].items():
            out.append('|'+key+'|'+'|'.join(f'{a:.2f}'for a in [s['seenFrame']['forecastPct'][key],v,u['residualPct'][key],*[u['pathPct'][key][j-1]for j in [1,2,4,8]]])+'|')
        out+=['','每项为前一方案相对后一方案的 MSE 差，正值符合假设。双侧 99.5833% 配对区间。A 完整恢复及双 V 胜双 K，B 物名 V 胜问段 V（单加、反删），C 全局预测胜三基线，D 局部胜全局。','',
          '|子判据|平均差|下界|上界|','|---|---:|---:|---:|']
        for nm,q in u['tests'].items():out.append('|'+nm+'|'+'|'.join(f'{v:.6f}'for v in q)+'|')
        out+=['','### 跨名迁移','校准层要求旧问法一对四行全对，双名层要求该物两名两问全对，合格层要求一对八行全对，严格层再要求接收者与两个供体均无共同物名词元。cleanEq 只控制无重叠和两供体词片数相同。','',
              '|集合|行|受损|真救|错救|真损|错损|真名 E|错物 E|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name in ['new','scholar','common','cal','clean','cleanEq','dual','qualified','strict']:
            a=s[name]
            if a['n']:out.append(f'|{name}|{a["n"]}|{a["damage"]}|{a["recovered"][21]}|{a["recovered"][22]}|{a["extra"][21]}|{a["extra"][22]}|{a["E"][21]:.4f}|{a["E"][22]:.4f}|')
            else:out.append(f'|{name}|0|—|—|—|—|—|—|—|')
        out+=['','### 有符号分差交互（探索）','用两个单加臂的分差之和减去起始臂，构成无交互预测。实际联合与该预测之差为 J。以下以全阻断 E 为百分比分母，最后一列以训练均值预测 J 的误差为分母。','',
              '|局部条件|联合减误 %|加性减误 %|交互能量 %|全局预测 J 减误 %|','|---|---:|---:|---:|---:|']
        for a,v in ext.items():
            if 'actual'in v:out.append(f'|{a}|{v["actual"]:.2f}|{v["added"]:.2f}|{v["ratio"]:.2f}|{v["forecast"]["global"]:.2f}|')
        out.append('')
    cases.close()
    result.update(commonPairs=sorted(set.intersection(*common)),commonSpecies=sorted(set.intersection(*joint)))
    selected=np.isin(np.arange(1036)//4,result['commonPairs'])
    for k in MODELS:selected &= flags(read(R/(k+'.json')))[1036:]
    out+=['## 追加核对 · 三模型共同材料','保留两物双名两问均答对的配对，再要求每行在三个分词器均与两位供体不共享物名词元。资格按配对，去词片重叠按受体行。小样描述。','',
          '|模型|共同合格对|去重叠行|受损|真救|错救|真损|错损|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in MODELS:
        rows=read(R/(k+'.json'))['test'][1036:]
        h=np.load(R/k/'test.npz')['logits'][:,1036:].argmax(-1)==np.array([r['gold']for r in rows])
        fail=selected&~h[1];safe=selected&h[1]
        assert h[0,selected].all()
        a=[len(result['commonPairs']),int(selected.sum()),int(fail.sum()),*[int((fail&h[j]).sum())for j in [21,22]],*[int((safe&~h[j]).sum())for j in [21,22]]]
        out.append('|'+k+'|'+'|'.join(map(str,a))+'|')
        result[k]['matched']={'rows':np.where(selected)[0].tolist(),'stats':a}
    write(R/'conclusion.json',result)
    (R/'tables.md').write_text('\n'.join(out)+'\n','utf8')
    print(result['commonPairs'],result['commonSpecies'])
if __name__=='__main__':tables()
