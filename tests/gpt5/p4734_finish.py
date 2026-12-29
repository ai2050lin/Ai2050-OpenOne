"""Build a local audit bundle, retaining predictions, full scores and sign failures."""
from p4734_panel import *
def finish():
    check_write(R,1<<29)
    rec=dict(phase=4734,when=time.strftime('%F %T'),status='local, offline, no registry',primary='E(reference) - E(candidate), 99.5833% 185 genus bootstrap',models={},scope='All-row response diagnostic. Only strict original matches support knowledge checks. No claim of unique neuron, robust identity or generation beyond step 1.')
    table=['### 主比较，正向受益','', '|模型|受损−预测差值|均值差−预测差值|预测全值−预测差值|受损−补真Up|','|---|---|---|---|---|']
    detail=['### 误差与首词','','降幅均以 NR 为基线。救回、损伤相对自然全词表首选。','',
        '|模型/组|题|十一色/首词命中|NR 的 E|预测Δz降幅 %|全值降幅 %|补Up降幅 %|真32降幅 %|NR改首词|预测救回/新增损伤|','|---|---:|---|---:|---:|---:|---:|---:|---:|---|']
    sign=['### 单元方向（不含三道旧题）','','|模型/单元|目标|Up正|Gate正|NR翻转z|双剂量负/正/未定（自然）|换问翻转（物体）|','|---|---|---:|---:|---:|---|---:|']
    with (R/'case_results.jsonl').open('w',encoding='utf8')as out:
        for tag in MODELS:
            d=R/tag
            q=read(R/f'{tag}_audit.json');assert max(q.values())<.01
            doc=read(R/f'{tag}.json');data=read(R/f'{tag}_results.json')
            a=read(d/'arms.json');tok=Tokenizer.from_file(str(MODELS[tag]/'tokenizer.json'))
            s=np.load(d/'scores.npz');T=s['tokens'][:,:,0];L=s['logits'].astype(float);KL=s['kl']
            delta=L-L[:1];E=((delta-delta.mean(-1,keepdims=True))**2).sum(-1);Y=L.argmax(-1)
            rec['models'][tag]=dict(cells=doc['units'],arms=len(a),primary=data['primary'],passed=[k for k,v in data['primary'].items()if v[1]>0],qualified=data['strata']['eligible']['n']//4,audit_max=max(q.values()))
            table.append('|'+tag+'|'+'|'.join(f'{m:+.5g} [{l:+.5g}, {h:+.5g}]'for m,l,h in data['primary'].values())+'|')
            for name,group in data['strata'].items():
                if not group['n']:continue
                b=group['arms'];v=b['NR'];p=b['delta14'];w=b['natural']
                detail.append(f"|{tag}/{name}|{group['n']}|{w['color']}/{w['first']}|{v['E']:.5g}|"+'|'.join(f"{100*(1-b[k]['E']/v['E']):+.3f}"for k in ('delta14','fill14','up','true32'))+f"|{v['flip']}|{p['rescue']}/{p['harm']}|")
            for j,x in enumerate(data['strata']['all']['cells']):
                sign.append(f"|{tag}/{x['unit']}|{data['target'][j]}|{x['up_plus']}|{x['gate_plus']}|{x['z_switch']}|{x['regular']}/{x['reverse']}/{1176-x['regular']-x['reverse']}|{data['strata']['object']['cells'][j]['pair_switch'][2]}|")
            for i,r in enumerate(doc['rows']):
                v=dict(model=tag,run=read(d/'plan.json')['when'],row=i,split=r['split'],group=r['group'],text=r['text'],target=vocab[r['gold']],first=tok.decode([int(T[0,i])]),last=len(r['ids'])-1,N=r['N'],R=r['R'],cases={})
                for j,k in enumerate(a):
                    v['cases'][k]=[int(T[j,i]),vocab[Y[j,i]],bool(Y[j,i]==r['gold']),float(E[j,i]),float(KL[j,i])]
                print(json.dumps(v,ensure_ascii=False,separators=(',',':')),file=out)
    (R/'tables.md').write_text('\n'.join(table+['','按属重抽、双侧校正区间。']+['']+detail+['']+sign)+'\n','utf8')
    with (R/'case_results.jsonl').open(encoding='utf8')as h:
        for tag in MODELS:
            for i in range(1179):
                v=json.loads(next(h));assert v['row']==i and v['model']==tag and len(v['cases'])==53
        assert not h.read()
    write(R/'conclusion.json',rec)
    fs=[p for p in R.rglob('*') if p.is_file()and p.name!='final.json']+list(src.glob('p4734*.py'))
    write(R/'final.json',dict(command='python tests/gpt5/p4734_run.py serial (sealed clean model directories only), CPU score audit sources diagnostics plot finish',sha256={str(p.relative_to(ROOT)):sha(p)for p in fs}))
    print(rec['when'],len(fs),'files')
if __name__=='__main__':finish()
