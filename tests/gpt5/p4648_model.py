from p4648_base import *

def solve_nodes(edges, values, groups, count):
    """Fit an independent zero-mean potential in each connected group."""
    output = np.zeros((count, 11), dtype=np.float64)
    offset = 0
    for group in groups:
        n = len(group['vertices'])
        nodes = group['vertices']
        selected = edges[offset:offset+n-1,:2]
        incidence = np.zeros((len(selected), n))
        for i,(src,dst) in enumerate(selected):
            incidence[i,nodes.index(src)] = -1
            incidence[i,nodes.index(dst)] = 1
        assert np.linalg.matrix_rank(incidence) == n-1
        output[nodes] = np.linalg.lstsq(incidence,values[offset:offset+n-1],rcond=None)[0]
        offset += n-1
    assert offset == len(edges)
    return output

def fit(rows, features, chord, train, y, predicts):
    """Natural margins and functions whose differences match frozen C training effects."""
    train_i = train[:,0]
    node, loc = np.unique(train_i, return_index=True)
    base = centre(y[loc,0])
    delta = centre(y[:,7]-y[:,0])
    odd = (delta[::2]-delta[1::2])/2
    edges = train[::2]
    idx = np.searchsorted(node,edges)
    assert np.array_equal(node[idx],edges)
    a,b = idx.T
    ka,kb = chord[:,:2].T
    z = {}
    def method(name, f):
        k = f['D'][node]
        avg = k.mean(0)
        k0 = k-avg
        k0 -= k0.mean(1,keepdims=True)
        w = np.linalg.solve(k0+.1*np.eye(len(node)),base-base.mean(0))
        dk = k[b]-k[a]
        gram = dk[:,b]-dk[:,a]
        alpha = np.linalg.solve(gram+.1*np.eye(len(a)),odd)
        for tag,query in predicts.items():
            mat = query(f,tag)
            c = mat-avg
            c -= c.mean(1,keepdims=True)
            v = c@w + base.mean(0)
            value = (mat[:,b]-mat[:,a])@alpha
            z[tag+'_'+name] = np.stack([v[ka],v[kb],value[ka],value[kb]],axis=1)
    char = TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False)
    c = char.fit_transform([rows[i]['names'][0] for i in node])
    v = char.transform([r['names'][0] for r in rows])
    mat = (v@c.T).toarray()
    method('char',dict(D=mat,E=mat))
    all_feat = {}
    for tag in ('D','E'):
        all_feat[tag] = {}
        for key,vals in features[tag].items():
            def gram(x):
                x = t.nn.functional.normalize(x.float(),dim=1)
                c = x@x[node].T
                return ((c+c.square())/2).cpu().numpy().astype(np.float64)
            all_feat[tag][key] = sum(gram(x) for x in vals) / len(vals)
        all_feat[tag]['joint'] = sum(all_feat[tag].values())/len(all_feat[tag])
    for name in all_feat['D']:
        method(name,{tag:all_feat[tag][name] for tag in all_feat})
    z['mean'] = base.mean(0)
    z['linear'] = np.linalg.solve(
        (base[np.searchsorted(node,edges[:,1])]-base[np.searchsorted(node,edges[:,0])]).T
        @ (base[np.searchsorted(node,edges[:,1])]-base[np.searchsorted(node,edges[:,0])])+.1*np.eye(11),
        (base[np.searchsorted(node,edges[:,1])]-base[np.searchsorted(node,edges[:,0])]).T@odd)
    return z

def collect_features(rows, last, name_begin, name_end, layer, training):
    n=len(rows)
    x_names = [dict(ids=r[s.tag]['ids'][0 if r['train'] else 1]) for r in rows]
    x_alt = [dict(ids=rows[i][s.tag]['ids'][2]) for i in training]
    x, end = inp(x_names+x_alt)
    last[:] = end.cpu().numpy()
    idx = np.arange(n)
    all_idx = np.r_[idx,training]
    pos = t.arange(x.shape[1],device='cuda')
    b = t.tensor(name_begin[all_idx],device='cuda')
    e = t.tensor(name_end[all_idx],device='cuda')
    mask = (pos[None]>=b[:,None]) & (pos[None]<e[:,None])
    features = dict(D={},E={})
    for i in range(layer):
        if i in (0,8,14):
            f = (s.pool(x,mask), x[t.arange(len(x),device='cuda'),e-1],
                 x[t.arange(len(x),device='cuda'),b-1], x[t.arange(len(x),device='cuda'),end])
            features['D']['h'+str(i)] = tuple(a[:n].clone() for a in f)
            feat_e = tuple(a[:n].clone() for a in f)
            for a,full in zip(feat_e,f):
                a[training]=full[n:]
            features['E']['h'+str(i)] = feat_e
        s.fwd(x,i,32)
        if i%2==0:
            s.log('prefix B'+str(i), int(23*(i+1)/layer))
    return x.cpu(), features

def forward(x, last, name_begin, name_end, layer, src, dst, third, signid, op, lo, hi):
    """Intervene at a single layer, streaming the rest of the model once per batch bank."""
    parts=[]
    pos=t.arange(x.shape[1],device='cuda')[None,:]
    for start in range(0,len(src),4096):
        sl=slice(start,start+4096)
        states=x[src[sl]].cuda()
        with s.layers(layer) as layers:
            block=layers[0]
            norm=block.input_layernorm
            projections = [block.self_attn.k_proj,block.self_attn.v_proj,block.self_attn.q_proj]
            for j in range(0,len(states),32):
                h=states[j:j+32]
                k=slice(start+j,start+j+len(h))
                other=norm(x[dst[k]].cuda())
                third_h=norm(x[third[k]].cuda())
                l=t.as_tensor(name_begin[src[k]],device='cuda')[:,None]
                r=t.as_tensor(name_end[src[k]],device='cuda')[:,None]
                valid=t.as_tensor(last[src[k]],device='cuda')[:,None]
                modes=t.as_tensor(op[k],device='cuda')[:,None,None]
                hooks=[]
                for mode,proj in enumerate(projections):
                    if mode==2:
                        mask = (pos>=r)&(pos<=valid)
                    else:
                        mask = (pos>=l)&(pos<r)
                    candidate=proj(other)
                    if mode==0:
                        candidate=t.where(modes==2,proj(third_h),candidate)
                    # A group-shared Rademacher sign for every token position and channel.
                    sign=[]
                    for group in signid[k]:
                        rng = t.Generator(device='cuda').manual_seed(464810000+int(group)*3+mode)
                        sign.append(t.randint(0,2,candidate.shape[1:],generator=rng,device='cuda',dtype=t.int8)*2-1)
                    sign=t.stack(sign)
                    def inject(mod,args,old_value,target=candidate,active=mask[:,:,None],sgn=sign,current=modes):
                        swap=t.where(current==3,old_value+sgn*(target-old_value),target)
                        return t.where(active & (current!=0),swap,old_value)
                    hooks.append(proj.register_forward_hook(inject))
                try:
                    h.copy_(s.block(block,h))
                finally:
                    for hook in hooks:
                        hook.remove()
        for i in range(layer+1,40):
            s.fwd(states,i,40)
            if (i-layer)%3==1 or i==39:
                partial=start+len(states)*(i-layer)/(39-layer)
                s.log('action B'+str(i)+' '+str(start),lo+int((hi-lo)*partial/len(src)))
        parts.append(s.score(states,last[src[sl]]).cpu().numpy())
    return np.concatenate(parts)

def pack(groups, kind):
    edges=np.array([v for g in groups for v in g[kind]])
    group_ids=np.concatenate([np.repeat(k,len(g[kind])) for k,g in enumerate(groups)])
    assert len(edges)==len(group_ids)
    return edges,group_ids

@t.no_grad()
def run(doc,layer):
    rows,groups=doc['rows'],doc['groups']
    n=len(rows)
    visited=np.array([i for g in groups for i in g['vertices']])
    tag=s.tag
    c_path=verified45(tag[0]+'map1')
    index=np.load(c_path/'index.npz')
    pairs=index['pairs']
    train=pairs[index['train']]
    base=np.load(c_path/'fit.npy').astype(float)
    old_test=pairs[index['test']]
    d_file=np.load(c_path/'test.npy').astype(float)
    lookup={tuple(e):i for i,e in enumerate(old_test)}
    new_chord, chord_group=pack(groups,'chords')
    tree,tree_group=pack(groups,'tree')
    assert all(tuple(edge[:2]) not in lookup for edge in new_chord)
    assert all(tuple(edge[:2][::-1]) not in lookup for edge in new_chord)
    begin=np.array([r[tag]['s'] for r in rows])
    end=np.array([r[tag]['e'] for r in rows])
    # Nonparticipating rows can have a longer E suffix and never get encoded as E.
    last=np.empty(n+len(visited),dtype=int)
    x,features=collect_features(rows,last,begin,end,layer,visited)
    preds = fit(rows, features, new_chord, train, base, {k: lambda f,tag:f[tag] for k in ['D','E']})
    del features
    begin=np.r_[begin,begin[visited]]
    end=np.r_[end,end[visited]]
    alt=np.full(n,-1)
    alt[visited]=n+np.arange(len(visited))
    def causal(edges,ids,label,ops,lo,hi):
        a,b,c=edges.T
        src=np.stack([a,b],axis=1)
        dst=src[:,::-1]
        third=np.repeat(c[:,None],2,axis=1)
        if label=='E':
            src,dst,third=alt[src],alt[dst],alt[third]
            assert (src>=0).all() and (third>=0).all()
        rep=lambda val:np.repeat(val.ravel(),len(ops))
        return forward(x,last,begin,end,layer,rep(src),rep(dst),rep(third),
                       np.repeat(ids,2*len(ops)),np.tile(ops,2*len(ids)),lo,hi).reshape(len(edges),2,len(ops),11)
    d_tree = causal(tree, tree_group,'D',[0,2,3],24,46)
    e_tree = causal(tree, tree_group,'E',[0,1],46,61)
    old_ids=np.array([[lookup[(a,b)],lookup[(b,a)]] for a,b,c in tree])
    d_ref=d_file[old_ids][:,:,[0,7]]
    assert abs(d_tree[:,:,0]-d_ref[:,:,0]).max()<.002
    def half(v):
        u=centre(v[:,:,-1]-v[:,:,0])
        return (u[:,0]-u[:,1])/2
    zd=solve_nodes(tree,half(d_ref),groups,n)
    ze=solve_nodes(tree,half(e_tree),groups,n)
    wrong=solve_nodes(tree,half(d_tree[:,:,[0,1]]),groups,n)
    sign=solve_nodes(tree,half(d_tree[:,:,[0,2]]),groups,n)
    source=dict(zd=zd,ze=ze,wrong=wrong,sign=sign)
    np.savez(s.out/'pred.npz',**preds,**source,tree=tree,chords=new_chord,groups=chord_group,tree_groups=tree_group)
    np.savez(s.out/'anchors.npz',tree_D=d_tree,tree_E=e_tree,old_d=d_ref)
    p=s.out/'lock.json'
    write(p,dict(time=time.time(),pred=sha(s.out/'pred.npz'),anchors=sha(s.out/'anchors.npz'),script=sha(Path(__file__))))
    s.log('sealed',62)
    write(s.out/'opened.json',dict(time=time.time(),hash=sha(p)))
    test_d=causal(new_chord,chord_group,'D',[0,1,2,3],63,86)
    test_e=causal(new_chord,chord_group,'E',[0,1],86,99)
    np.savez(s.out/'test.npz',D=test_d,E=test_e)
    print('completed chords',len(new_chord),'tree edges',len(tree),flush=True)
if __name__=='__main__':
    launch48(run)

