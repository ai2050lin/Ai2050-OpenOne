"""Matched counterexamples. No claim of independent novel entities or model tuning."""
import itertools
from p4429_material import GROUPS, PAIRS, COLORS
def stress():
    for g,group in enumerate(GROUPS):
        for i,item in enumerate(group.split()):
            e,p,q=item.split('/')
            for k,s,o in itertools.product((0,5),range(2),range(2)):
                a,b=PAIRS[k][::1-2*s]
                new=[c for c in COLORS if c not in (a,b)][(g+i+o+s)%2]
                def premise(x,y,u=p,v=q):
                    return '图中的'+e+'有两个标记，'+'，'.join([f'{u}涂成了「{x}」色',f'{v}涂成了「{y}」色'][::1-2*o])+'。'
                base=premise(a,b)
                two='有两个标了编号的'+e+'。'+'，'.join([f'甲的{q}为「{a}」色',f'乙的{q}为「{b}」色'][::1-2*o])+'。'
                alias='约定代号，甲代表'+q+'，乙代表'+p+'。'
                rules='规则如下，圆牌代表甲，方牌代表乙。'
                for index,(task,ctx,questions,answers,parts) in enumerate([
                    ('plain',base,[p,q],[a,b],[p,q]),
                    ('same',premise(a,a),[p,q],[a,a],[p,q]),
                    ('negate',base+'后来并没有交换这两处的颜色。',[p,q],[a,b],[p,q]),
                    ('exchange',base+'后来交换了这两处的颜色。',[p,q],[b,a],[p,q]),
                    ('update',base+f'后来只把{q}改成了「{new}」色，{p}不变。',[p,q],[a,new],[p,q]),
                    ('two',two,['甲的'+q,'乙的'+q],[a,b],['甲','乙']),
                    ('relabel',two+'后来两个编号牌互换了位置，物品本身没有改变。',['甲的'+q,'乙的'+q],[b,a],['甲','乙']),
                    ('alias',base+alias,['甲所代表部位','乙所代表部位'],[b,a],[p,q]),
                    ('chain',base+alias+rules,['圆牌所代表部位','方牌所代表部位'],[b,a],[p,q])]):
                    fid=f's{index}_{g}{i}_{k}'
                    for r in (0,1):
                        yield dict(case_id=f'{fid}-{s}{o}-{r}',family_id=fid,entity=e,group=g,role=r,
                            split=task,frame=index,pair=k,swap=s,order=o,parts=parts,pilot=False,
                            context=ctx,text=ctx+('' if task in ('plain','same') else '现在')+questions[r]+'的颜色是「',
                            answer=answers[r],other=answers[1-r],edit='')
