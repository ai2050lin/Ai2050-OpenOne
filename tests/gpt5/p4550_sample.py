from p4550_base import *
from p4549_material import choose
def run(d,store):
    import itertools
    prev0=cases()['eval'];mat=prev0['items']
    _,q,m=meta()
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    def ids(s):return tok.encode(s,add_special_tokens=False).ids
    old=np.load(SRC49/'scored/local/byPair.npz')
    known=np.array(old['base']).all(-1)
    def both(i):return known[i].all(0).any()
    pos=[i for i in range(413)if both(i)]
    # No response enters the congeneric core. Additional known pairs and worked example tagged.
    primary=choose(mat[:413],40)+[413+j for j in choose(mat[413:],40)]
    ids0=list(dict.fromkeys(primary+pos+[54]))
    cohort=[]
    names=dict()
    for r in mat:
        for j,s in enumerate(r['subj']):
            names[s]=[r['token'][t][j]for t in range(2)]
    one=np.load(source(4534,'behavior','panel.npz'))['obs']
    ok=(classify(one[...,:11])==m['gold'][:,None,None]).all(-1)
    require(all(np.array_equal(ok[c['subj']],known[i])for i,c in enumerate(mat)),'legacy behavior')
    for i in ids0:
        c=mat[i];cohort.append(dict(c,pair=i,group=c['key']if i in primary else 'extra',ok=known[i].tolist()))
    ctrl=[]
    for a,b in itertools.combinations(sorted(names),2):
        if m['gold'][a]==m['gold'][b]or m['gen'][a]==m['gen'][b]:continue
        if not (ok[a]&ok[b]).any():continue
        if any(len(x)!=len(y)or x==y for x,y in zip(names[a],names[b])):continue
        if set(names[a][0]+names[b][0])&set(names[a][1]+names[b][1]):continue
        ctrl.append((int((ok[a]&ok[b]).sum()),a,b))
    rng=np.random.default_rng(4550);rng.shuffle(ctrl);used=set()
    for k,a,b in sorted(ctrl,key=lambda z:-z[0]):
        if a in used or b in used:continue
        idx=[a,b];used.update(idx)
        cohort.append(dict(subj=idx,group='assay',pair=-1,names=m['names'][idx].tolist(),ok=ok[idx].tolist(),gold=m['gold'][idx].tolist(),family='cross',genus='cross'+str(a),code=[q[m['U'][i,0,0]]['code']for i in idx]))
        if len(used)>=32:break
    styles={a:[]for a in ['name','ordinal','alone']}
    for i,e in enumerate(cohort):
        for r,o,t in itertools.product(range(2),repeat=3):
            a,b=e['names'][o][r],e['names'][1-o][r]
            for style in styles:
                cue=['First','Second'][o^t] if style=='ordinal' else e['names'][t][1-r]
                only=style=='alone'
                pieces=['Plant list\n',a,'\n',b,'\nTarget plant\n',cue,'\nTypical flower color: "']
                if only:pieces=['','','','','Target plant\n',cue,pieces[-1]]
                sentence=''.join(pieces);v=ids(sentence);w=list(map(ids,pieces))
                require(sum(w,[])==v and len(v)<=50,'token span')
                x,x1,y,y1,z,z1,f=np.cumsum([len(part)for part in w]).tolist()
                p=[x,x1,y,y1,z,z1-1,z1,f-1]
                if style=='name'and e['pair']>=0:
                    before=prev0['rows'][e['pair']*8+4*r+2*o+t]
                    require(v==before['ids'] and p==before['pos'],'prior row')
                if style=='ordinal':require(z1-z==1,'ordinal')
                styles[style].append(dict(owner=i,r=r,o=o,t=t,ids=v,pos=p))
    for block in styles.values():
        for j,v in enumerate(block):
            require(v['pos']==block[j^1]['pos']==block[j^2]['pos'],'index')
            start=v['pos'][4];end=v['pos'][6];u=block[j^1]['ids']
            require(u[:start]==v['ids'][:start]and u[end:]==v['ids'][end:],'same context')
    rows=dict(styles=styles,items=cohort,extra=pos,controls=len(used)//2,subjects=len(set(a for v in cohort for a in v['subj'])))
    print(len(cohort),pos,rows['controls'],rows['subjects'],[(k,len(v),max(len(r['ids'])for r in v))for k,v in styles.items()])
    print('known per register',np.asarray([np.all(v['ok'],0)for v in cohort if v['group']=='assay']).sum(0))
    if store:save(d/'inputs.json',rows)
    else:require(read(d/'inputs.json')==rows,'sample')
if __name__=='__main__':
    calc(protocol('sample',dict(SPEC,rule='40 primary, 40 same P4549 choose. Separate extra known/illustration and up to 16 disjoint intergenus different-color controls with both subjects correct in both old single prompts of at least one register. No sorting by outcomes in core. Small counts are diagnostic; nominal n for +5pt at .10 discordance exceeds 300, no such claim.'),['sample']),run)
