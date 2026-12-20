"""P4431 independent operation families. These functions define tasks, not inferred model answers."""
import itertools,sys
from p4431_design import entities,split,PREFIX,ASK,C,PAIRS,read,D,CHANGE,MODELS,tokenize
def edits(frame,sub):
    # For the mechanism branch, input is facts only. Two queries share exactly one prefix.
    for g,i,e,p,q in entities():
        
        for o in (0,1):
            for k in [(i+g)%4]:
                a,c=PAIRS[k];u,v=(q,p) if o else (p,q)
                base=PREFIX[frame].format(e=e,p=u,q=v,x=a,y=a)
                key=f'm{g:02}{i:02}{k}{o}'
                for r,part in enumerate([p,q]):
                    yield dict(case_id=key+'-'+str(r),family_id=key,split=split(g),g=g,i=i,e=e,
                        parts=[p,q],frame=frame,k=k,order=o,role=r,old=a,new=c,base=base,context=base,
                        text=base+ASK[frame].format(p=part),answer=a)

# The operation trace is the externally specified intervention, not the model's answer.
PROGRAMS=['','A','B','S','AS','SB','SA','BS','SS','AA','AB','BA']
TRI=['','S','T','SS','TT','ST','TS','STS','TST']
def transition(init,prog,new):
    x=list(init)
    for c in prog:
        if c in 'AB':x['AB'.index(c)]=new
        elif c=='S':x[0],x[1]=x[1],x[0]
        elif c=='T':x[1],x[2]=x[2],x[1]
        else:raise ValueError(c)
    return x
def operations():
    for g,i,e,p,q in entities():
        for o in (0,1):
            k=(g+i)%4
            a,b,c=[C[(k+t)%4] for t in range(3)]
            # On binary same-initial trials only one setting per order, including A,S vs S,A.
            for task,init,parts,programs in [('part',a+a,[p,q],PROGRAMS),
                    ('triple',a+b+c,[p,q,'旁边的小方块'],TRI),
                    ('tag',a+b,['甲牌','乙牌'],['stay','exchange']),
                    ('name',a+b,['甲牌','乙牌'],['stay','exchange']),
                    ('neg',a+b,[p,q],['stay','exchange'])]:
                if task in ('name','tag'):
                    names=['一号','二号'] if (g+i)%2==0 else ['二号','一号']
                    tags=parts if (i//2+g)%2==0 else parts[::-1]
                    facts=[f'{names[j]}挂{tags[j]}，{p}是「{init[j]}」色' for j in range(2)]
                    base=f'图上有两个{e}，编号永久不变。'+'；'.join(facts[::1-2*o])+'。'
                    ask=tags if task=='tag' else names
                else:
                    facts=[f'{part}涂成「{init[j]}」色' for j,part in enumerate(parts)]
                    base=f'图中的{e}，'+'，'.join(facts[::1-2*o])+'。'
                    ask=parts
                fid=f'{task}{g:02}{i:02}{o}'
                updates={'A':f'只将{p}改为「{c}」色。','B':f'只将{q}改为「{c}」色。',
                         'S':f'互换{p}和{q}的颜色。','T':f'互换{q}和旁边的小方块的颜色。'}
                for code in programs:
                    if task in ('part','triple'):
                        op=''.join(updates[v] for v in code)
                        truth=transition(init,code,c)
                    else:
                        obj='两个部位的颜色' if task=='neg' else '两块挂牌'
                        op=('后来并未交换' if code=='stay' else '后来确实交换')+obj+'。'
                        truth=list(init[::-1] if code=='exchange' and task!='name' else init)
                    ctx=base+op
                    for r,tgt in enumerate(ask):
                        question=('现在挂'+tgt+'的物品，其'+p if task=='tag' else '现在编号为'+tgt+'的物品，其'+p if task=='name' else '现在'+tgt)
                        yield dict(case_id=f'{fid}-{code or "I"}-{r}',family_id=fid,g=g,i=i,split=split(g),task=task,
                            e=e,parts=parts,order=o,init=init,new=c,program=code,role=r,base=base,context=ctx,
                            text=ctx+question+'的颜色是「',answer=truth[r])

def spec(code,stage,par):
    if stage=='path':
        # Prefer a fixed common frame. Below-gate frames are only used as failure diagnostics.
        frame=3 if 3 in par['frame_pass'] or not par['frame_pass'] else par['frame_pass'][0]
        parent=read(D.parent/'p4429'/(code+'_mech1.selection.json'))
        candidate=parent['candidate']
        sample=list(edits(frame,'all'))
        from tokenizers import Tokenizer
        from p4431_design import ROOT
        tok=Tokenizer.from_file(str(ROOT/'models/hf'/MODELS[code]/'tokenizer.json'))
        refs=[]
        for r in sample:
            r['part_ids']=[tok.encode(w,add_special_tokens=False).ids for w in r['parts']]
            a,b=r['parts']
            suffix=ASK[frame].format(p=r['parts'][r['role']])
            r['natural']=[]
            for part in [a,b]:
                ctx=r['base']+CHANGE[frame].format(p=part,c=r['new'])
                branch=dict(context=ctx,base=r['base'],text=ctx+suffix,parts=r['parts'])
                r['natural'].append(branch);refs.append(branch)
        colors=tokenize(MODELS[code],refs)
        for r in sample:
            for j,branch in enumerate(r['natural']):
                # In natural condition swap attention between the explicit update and the untouched original.
                pos=branch['pos'];new_at=next(x for x in range(pos[4]+1,pos[5]+1) if branch['ids'][x]==colors[C.index(r['new'])])
                pos[2+(j^r['order'])]=new_at
        return sample,'p4431_path.py','同色源位置原生坐标写入与路径中介检验',\
            '同色两次出现，问题前依指定部位选择其颜色位置，用发现集单色原型重写选定原生坐标可改变指定部位而保住另一处。',\
            ('Fixed component predictions. Discovery-fit per-colour mean on both source mentions at floor(nlayer/4). '
             'Rank native coordinates by between-colour variance / within variance. Main 1/4 width, also 1,1/16,1/2,full. '
             'Paired D and strict all four, conditional on natural no-op both correct. 3000 paired cluster resamples. '
             'Lower 95% advantage over strongest eligible control >0 and one-sided 95% protection-risk upper <=.05 on both splits. '
             'Compare random directions, wrong and both positions, unembedding colour direction, same-size random coordinates and text rewrite ceiling. '
             'No matched dose within 5 percentage points on discovery = report curves, no superiority. '
             'Original attention head candidates P4429. Predict positive edited target margin loss removing head vs matched, read downstream unit/coordinate and reversibly ablate unit and scalar. Repeat on real text updates: swap coefficients on new colour and protected colour. Measure both traces separately. Diagnostic address using part-token embeddings versus source states. No claim if frame gate fails.'),\
            'Earlier natural same-task grid may overlap; baseline only. New interventions. Fit templates only on discovery, fixed candidates prior to surgical effects.',\
            'shared prefix causal trie. unnormalized query, source, final unit and head outputs; intervention fixed before forking query',\
            '按外部部位名称匹配来源，固定原生子集，前缀仅写一次，两个查询共用。全局偏置对照与输入换词上界分开。',\
            dict(frame=frame,candidate=candidate,prior=parent['run_id'],diagnostic_only=not bool(par['frame_pass']))
    if stage=='ops':
        return list(operations()),'p4431_ops.py','更新与交换的次序、永久身份和可移动标签',\
            '单步发现集学习的状态转移可推广至未见组合，在未见领域上优于最后操作和词袋。',\
            ('All questions per instruction, pairs require all answers, ties fail. Keep/rename permanent vs mutable; affirmative vs negative. '
             'Ridge .01 fixed on zero/one-step discovery only. Predict centred logits and final residual on unseen programs and entities. '
             'Require errors below train-mean and simple baselines. Evaluate order and three-step equality separately. Descriptive for tasks below 80% discovery.'),\
            'New untested permutations and two/three-step strings. Familiar material nouns, no new domain claim outside predetermined split.',\
            'causal prefix trie with span positions. BF16 last residual for every prediction.',\
            '交换两色、覆盖新色、身份指代和第三处颜色的两三步操作。观察共同初态的反序与等价终态。',dict(programs=PROGRAMS,tri=TRI)
    raise ValueError(stage)
