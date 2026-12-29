"""Local only, audit and export all model cases with raw tensor cross references."""
from p4735_panel import *
def finish():
    check_write(R,1<<29)
    rec=dict(phase=4735,status='local only, skip centre',when=time.strftime('%F %T'),models={},scope='Primary contrast E(baseline)-E(joint14), 320 objects, four prompts, genus and factual identity not inferred. Additional GLM factorial uses conditional writes; small number of positive outliers.')
    t=['### 四项主判（误差差值与校正区间）','','|模型|受损−联合|仅共同−联合|错配−联合|未分解−联合|','|---|---|---|---|---|']
    scores=['### 误差与行为','','末两列先看 NR 改变了多少全词表第一候选，再看预测救回多少、另伤多少。','',
        '|模型/组|题|自然十一色正确/全词表第一命中|NR误差|仅C|仅D|C+D|较NR降幅 %|NR首选改变|联合救回/另伤|','|---|---:|---|---:|---:|---:|---:|---:|---:|---|']
    signs=['### 分问法正负等量抽样','','各单元抽样不同，个别单元样本不足。','',
        '|模型/单元|题/物|嵌入 %|hs8 %|hs14 %|NR变号|补头后|补MLP后|联合后|救回/新增|','|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    with (R/'case_results.jsonl').open('w',encoding='utf8') as out:
        for tag in MODELS:
            d=R/tag;doc=read(R/f'{tag}.json');a=read(d/'arms.json')
            tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
            q=read(R/f'{tag}_results.json');v=read(R/f'{tag}_audit.json')
            assert max(v.values())<.01
            rec['models'][tag]=dict(primary=q['primary'],passed=[k for k,z in q['primary'].items() if z[1]>0],audit=max(v.values()),direction=q['orient'])
            t.append('|'+tag+'|'+'|'.join(f'{m:+.5g} [{l:+.5g}, {h:+.5g}]' for m,l,h in q['primary'].values())+'|')
            for name,r in q['sets'].items():
                b=r['arms'];n=b['natural'];u=b['NR'];j=b['joint14']
                scores.append(f"|{tag}/{name}|{r['n']}|{n['correct']}/{n['first']}|"+'|'.join(f"{b[k]['E']:.5f}"for k in ['NR','common','individual','joint14'])+f"|{100*(1-j['E']/u['E']):+.2f}|{u['flip']}|{j['saved']}/{j['hurt']}|")
            for x in q['balanced']:
                lab=f"|{tag}/{x['unit']}|{x['n']}/{x['unique']}|"
                if not x['n']:
                    signs.append(lab+'—|'*8);continue
                b=x['sets']['balanced'];z=b['causal']['both']
                signs.append(lab+'|'.join(f"{100*b['sign'][k]['accuracy']:.2f}"for k in ['0','8','14'])+'|'+'|'.join(str(b['causal'][k]['flip'])for k in ['NR','head','mlp','both'])+f"|{z['saved']}/{z['hurt']}|")
            S=np.load(d/'scores.npz');T=S['tokens'][:,:,0];Y=S['logits'].argmax(2);KL=S['kl'];E=np.load(R/f'{tag}_endpoint.npz')['E']
            for i,r in enumerate(doc['rows']):
                row=dict(model=tag,run=read(d/'plan.json')['when'],row=i,text=r['text'],split=r['split'],name=r['name'],frame=r['frame'],gold=vocab[r['gold']],N=r['N'],R=r['R'],last=len(r['ids'])-1,first=tok.decode([int(T[0,i])]),cases={},factor=i if tag=='glm'else None)
                for j,k in enumerate(a):row['cases'][k]=[int(T[j,i]),vocab[Y[j,i]],bool(Y[j,i]==r['gold']),float(E[j,i]),float(KL[j,i])]
                print(json.dumps(row,ensure_ascii=False,separators=(',',':')),file=out)
    with (R/'case_results.jsonl').open(encoding='utf8')as h:
        for tag in MODELS:
            for i in range(1328):
                x=json.loads(next(h));assert x['model']==tag and x['row']==i and len(x['cases'])==27
        assert not h.read()
    (R/'tables.md').write_text('\n'.join(t+['']+scores+['']+signs)+'\n','utf8')
    write(R/'conclusion.json',rec)
    files=[p for p in R.rglob('*')if p.is_file()and p.name!='final.json']+list(src.glob('p4735*.py'))
    write(R/'final.json',dict(command='python tests/gpt5/p4735_run.py serial (sealed empty model dirs only); offline CPU: score, audit, factor, trace, plot, finish',sha256={str(p.relative_to(ROOT)):sha(p)for p in files}))
    print(len(files),'files')
if __name__=='__main__':finish()
