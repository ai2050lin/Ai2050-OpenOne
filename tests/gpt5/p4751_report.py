from p4751_score import *
def report():
    out=['# P4751 全维干预与预测','两个层位独立干预。同色物体间替换用于四格主判；自然配对置换和跨名供体另列。表中 E 相对原始自然分差，J² 是四格交互的平方，偏移是相对原四格 J 的差的平方，均按55对平均。']
    summary={}
    with (R/'case_results.jsonl').open('w',encoding='utf8')as dest:
        for k in MODELS:
            d=R/k;doc=read(R/(k+'.json'));r=read(R/(k+'_scores.json'))
            s=r['sets']['all']
            summary[k]=dict(passed=r['passed'],tests=r['tests'],metrics=s,pred={name:q['pct']['slotsAll']for name,q in r['forecast'].items()})
            out+=[f'## {k}','|判据|均值|下界|上界|','|---|---:|---:|---:|']
            for name,q in r['tests'].items():out.append(f'|{name}|'+'|'.join(f'{z:.6g}'for z in q)+'|')
            out+=['','每组所有子项的99.5833%配对区间下界须正。A 为移除后能量减少和错配相对复原的偏移，B 为实际 C 平方减对照，C、D 为基线风险减逐片联合预测风险。','',
                  '|臂|条件|E|J²|偏移|原对后错|十一色命中|','|---|---|---:|---:|---:|---:|---:|']
            for i,name in enumerate(read(d/'arms.json')['test']):
                j=f"{s['I'][i-3]:.7f}|{s['Jerror'][i-3]:.7f}" if 3<=i<=9 else '—|—'
                out.append(f"|{i}|{name}|{s['E'][i]:.7f}|{j}|{s['loss'][i]}|{s['hit'][i]}|")
            out+=['','原对后错和命中按1024行×2层位计，两个层位不是独立观测。','',
                '|预测器|Δα|ΔV|直接乘积|先预测再乘|输出 J|两物 J 差|','|---|---:|---:|---:|---:|---:|---:|']
            for name in ['zero','length','mean0','slots0','mean8','slots8','mean14','slots14','meanAll','slotsAll']:
                line=[]
                for kind in ['a','v','j','plug','y','pair']:
                    q=r['forecast']['j'if kind=='plug'else kind]['pct'].get(name+('Plug'if kind=='plug'else''))
                    line.append('—' if q is None else f'{q:.3f}')
                out.append('|'+name+'|'+'|'.join(line)+'|')
            out+=['','相对训练常数的均方减误百分比，对内差以零差为基线。mean 是平均物名，slots 为首尾对齐，数字是 hs 深度，All 指联合核。','',
                 '|子集|行|配对|去 C 降幅 %|均匀基线倍数|固定末片倍数|固定首片倍数|错物 E 减真名 E|真名额外错配代价减错物代价|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for tag,m in r['sets'].items():
                if not m['n']:continue
                out.append(f"|{tag}|{m['n']}|{m['pairs']}|"+'|'.join(f'{z:.6f}'for z in (m['drop'],m['lift'][0],*m['lift'][2:],m['gap'],m['specificity']))+'|')
            out+=['','equal 同型供体等长，noPeer 再限与同型他物零共同片；clean 为与两个异名供体均无共同片，matched 再限两个异名供体等长，allLengths 再限接收者也等长，qualified 为 matched 中两物两名均答对；minority 去黄白，long 为至少5片。额外错配代价指单换供体 V 片位顺序使 E 增加的量。','']
            for part,arms in [('train',5),('test',19)]:
                data=np.load(d/(part+'.npz'));rows=doc[part];n=len(rows)
                y=data['logits'].reshape(2,arms,n,15)[...,:11].astype(float)
                token=data['tokens'][:,:,0].reshape(2,arms,n)
                e=energy(y-y[:,:1]);hit=y.argmax(3)
                for i,v in enumerate(rows):
                    row=dict(model=k,part=part,index=i,text=v['text'],gold=vocab[v['gold']],peer=rows[i^2]['name'],
                       top=token[:,:,i].tolist(),winner=hit[:,:,i].tolist(),correct=(hit[:,:,i]==v['gold']).astype(int).tolist(),
                       E=e[:,:,i].tolist(),raw=f'{k}/{part}.npz',arms=f'{k}/arms.json')
                    dest.write(json.dumps(row,ensure_ascii=False)+'\n')
    write(R/'conclusion.json',summary)
    (R/'tables.md').write_text('\n'.join(out)+'\n','utf8')
if __name__=='__main__':report()
