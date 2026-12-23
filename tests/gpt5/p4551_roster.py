"""P4551. Freeze subject pairs, inactive old cohorts and identical within-pair prefixes."""
from p4551_base import *
from p4549_material import choose,tri
def run(d,store):
    data=parent50.panel();prior=cases()['eval']['items'];items=data['items']
    used={v['pair']for v in items}
    known=np.load(SRC49/'scored/local/byPair.npz')['base'].all(-1)
    for tag in ['primary','same']:
        pool=[i for i,v in enumerate(prior) if v['key']==tag and i not in used and len(v['token'][0][0])==len(v['token'][1][0])]
        for j in choose([prior[i]for i in pool],24):
            k=pool[j];items.append(dict(prior[k],pair=k,group='aligned',ok=known[k].tolist()))
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    key=read(SRC50/'link/local/species.json')
    styles={k:[]for k in ['name','alone','phrase']}
    for i,v in enumerate(items):
        v['flags']={k:[a in val for a in v['subj']]for k,val in key.items()}
        v['matched']=len(ids(v['names'][0][0]))==len(ids(v['names'][0][1]))
        v['plain']=not bool(set.union(*(tri(s[0])for s in v['names']))&set.union(*(tri(s[1])for s in v['names'])))
        for j in range(8):
            r=j//4;o=j//2%2;a=j%2
            first,second=[s[r]for s in v['names'][::1-2*o]]
            cue=v['names'][a][1-r]
            for style in styles:
                pieces=['Plant list\n',first,'\n',second,'\nTarget plant\n',cue,'\nTypical flower color: "']
                if style=='alone':pieces[:5]=['','','','','Target plant\n']
                if style=='phrase':pieces[4:]=['\nThe typical flower color of the',(' first'if o==a else ' second'),' plant in the list is "']
                lens=np.cumsum([len(ids(s))for s in pieces]).tolist()
                x,b,y,e,z,u,f=lens
                token=ids(''.join(pieces));pos=[x,b,y,e,z,u-1,u,f-1]
                require(sum([ids(t)for t in pieces],[])==token and f<=48,'tokenization')
                if style!='phrase'and i<103:
                    old=data['styles'][style][8*i+j]
                    require((old['pos'],old['ids'])==(pos,token),'old')
                styles[style].append(dict(i=i,j=j,ids=token,pos=pos))
        for style in styles:
            block=styles[style][-8:]
            for j,row in enumerate(block):
                pos=row['pos'];z,u=pos[4],pos[6];other=block[j^1]['ids']
                require(pos==block[j^1]['pos']==block[j^2]['pos']and row['ids'][:z]==other[:z]and row['ids'][u:]==other[u:],'mirror')
                if style=='name':
                    require(z+1<u and row['ids'][z:u]!=other[z:u]and not set(row['ids'][z:u])&set(row['ids'][pos[0]:pos[1]]+row['ids'][pos[2]:pos[3]]),'overlap')
    require(len(items)==151 and len({tuple(v['subj'])for v in items})==151,'size')
    print('subjects',len(set(j for v in items for j in v['subj'])), 'congeneric matched',sum(v['matched']for v in items if v['group']in ['aligned','same','primary']))
    print('lengths',[(k,max(len(v['ids'])for v in a))for k,a in styles.items()])
    out=dict(items=items,styles=styles)
    if store:save(d/'inputs.json',out)
    else:require(read(d/'inputs.json')==out,'repeat')
if __name__=='__main__':
    calc(protocol('roster',dict(SPEC,extra='P4549 choose() seed 4549, same and different each 24 equal-length non-P4550 pairs. No behavior filtering beyond prior panel.'),['roster']),run)
