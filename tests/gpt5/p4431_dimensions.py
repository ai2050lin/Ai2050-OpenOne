"""Controlled stress test: one more named attribute, on the same two stickers."""
from p4431_design import entities,split,MODELS,prep,HERE,ROOT,D,read,check_write,file_sha,Path,Tokenizer
import sys
ATTR=['颜色','大小','形状']
VALUES=['红黄','大小','圆方']
def generate():
    for g,i,e,p,q in entities():
        old=[(i+g)%2,((i//2)+g)%2,((i//4)+g)%2]
        order=(i//2+i+g)%2
        for w in (1,2,3):
            # Same two marked parts, each sticker initially identical.
            facts='、'.join(f'{ATTR[j]}为「{VALUES[j][old[j]]}」' for j in range(w))
            parts=[p,q]
            base=f'{e}的两张贴纸。'+'；'.join(f'{t}上的贴纸，{facts}' for t in parts[::1-2*order])+'。'
            fid=f'x{g:02}{i:02}{w}'
            for edit in range(-1,2*w):
                d,j=divmod(edit,w)
                op='' if edit<0 else f'只把{parts[d]}上贴纸的{ATTR[j]}改为「{VALUES[j][1-old[j]]}」，其余不变。'
                for target in range(2*w):
                    a,b=divmod(target,w)
                    yield dict(case_id=f'{fid}_{edit}_{target}',family_id=fid,split=split(g),e=e,g=g,i=i,parts=parts,
                        order=order,task=w,base=base,context=base+op,text=base+op+f'现在{parts[a]}上贴纸的{ATTR[b]}为「',
                        edit=edit,query=target,values=old[:w],answer=VALUES[b][old[b]^int(edit==target)])
def prepare(code):
    model=MODELS[code];prep.OUT=D
    check_write(D,2**30)
    tok=Tokenizer.from_file(str(ROOT/'models/hf'/model/'tokenizer.json'))
    def encode(s):return tok.encode(s,add_special_tokens=False).ids
    c=''.join(VALUES)
    assert all(len(encode(x))==1 for x in c)
    ci=[encode(x)[0] for x in c];assert len(set(ci))==6
    cases=list(generate())
    assert len(cases)==9792==len(set(r['text'] for r in cases))
    for r in cases:
        ids=encode(r['text']);a=encode(r['base']);b=encode(r['context'])
        assert ids[:len(b)]==b and ids[:len(a)]==a
        assert all(tok.decode(ids+[i])==r['text']+x for i,x in zip(ci,c))
        r.update(ids=ids,pos=[len(a)-1,len(b)-1,len(ids)-1])
    criteria=('Descriptive stress test. Strict within attribute forced binary choice, full-vocabulary top1 separately. '
        'First colour J4 per width, J4 per attribute, target and protected errors by other attribute and part. '
        'All answers per entity. Ridge .01 predicts heldout model margin from fact and operation annotations, with/without role and attribute matches. '
        'Fit n=12,24,48 discovery entities, fixed widths or width 1 only, test same domains never used for fitting. '
        'Record actual dimensions and cost proxies. Anchor 36 rows, relative error <.03, max logit error <=.75, agreement >=.94. '
        'Language and length confounded with width. No safety or asymptotic inference.')
    cfg=dict(stage='scale',colors=c,color_ids=ci,seed=4431,attributes=ATTR,method=criteria)
    q=dict(snapshot=read(D/(model+'.json')),cases=cases,design=cfg)
    prep.prepare(code+'_scale1','p4431_scale.py',model,q,[],'P4431 '+model+' 从一项到三项属性的选择性更新',
        '同一物品两张贴纸，从颜色扩至大小和形状，同一实体各测1、2、3项；同属性与其他属性分别核算。',
        '单属性上有效的选择性更新能推广到未见属性和实体，旁侧属性不受损。',
        '语句变长、属性词频、答案先验、末项效应、实体顺序和干扰线索。',criteria,'same-colour-role-update-v1',4431,
        dict(layers=[36 if code=='q4' else 40],readouts=['query_end'],boundary='BF16 last residual and six logits'),
        'New prompts; exposed domain nouns and fixed 4/3/5 split. Wider prompts and new attributes locked for one-width fit.',
        'CUDA BF16 causal SDPA',dependencies=[file_sha(Path(__file__)),file_sha(HERE/'p4431_design.py')])
if __name__=='__main__':prepare(sys.argv[1])
