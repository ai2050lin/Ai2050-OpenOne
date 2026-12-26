from p4633_joint import *
def make():
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'));enc=lambda x:tok.encode(x).ids
    pool=read(D/'pool.json')
    freeze=read(D/'freeze.json')
    sch=freeze['sets']
    codes={p['id']:i for i,p in enumerate(pool)if not p['k']}
    rows=list(csv.DictReader(cases.open(encoding='utf-8-sig')))
    known=defaultdict(set)
    for r in rows:
        for z in [r['taxon']]+[a[0]for a in json.loads(r['aliases'])]:known[z.lower().strip()].add(r['code'])
    sel=set(i for x in sch['000']['groups'].values()for ab in x['qualified']for i in ab)
    rr=[];seen=set()
    for r in rows:
        i=codes.get(r['code'])
        if i not in sel:continue
        p=pool[i];a=p['names'][0]
        for z,k,*_ in json.loads(r['aliases']):
            if z in p['names']or z in seen or len(known[z.lower().strip()])!=1 or not 2<=len(enc(z))<=11 or z.strip()!=z:continue
            if re.search(ban+'|citrin|rhod|lemmon|frost|ashy|marron|plum|ginger|cherry',z.lower()):continue
            if not re.fullmatch("[A-Za-z][A-Za-z .'-]+",z):continue
            seen.add(z)
            for f,x in enumerate(p['rows'][::len(p['names'])]):
                text=x['text'].replace(a,z)
                rr.append(dict(i=i,form=z,k=k,frame=f,strict=not bool(set(enc(z))&set(enc(a))),text=text,ids=enc(text)))
    names=[]
    for tag in ['011','010']:
        for g,v in sch[tag]['groups'].items():
            for i in v['control']:
                if i not in names:names.append(i)
    start='Botanical name:\n';end='\nFlower color in nature:'
    assert len(enc(start))==4 and len(enc(end))==7
    alt=[]
    for i in names:
        for z in pool[i]['names']:
            text=start+z+end;ids=enc(text)
            assert ids==enc(start)+enc(z)+enc(end)
            alt.append(dict(i=i,form=z,text=text,ids=ids))
    assert len({q['text']for q in alt})==len(alt)
    return rr,alt
@t.no_grad()
def run():
    rr,alt=make();print(len(rr),len(alt))
    write(s.out/'design.json',dict(alias=rr,contrast=alt,old=sha(D/'freeze.json')))
    x,last=engine.inputs([q['ids']for q in alt+rr]);n=len(alt)
    for j in range(14):
        s.fwd(x,j,40);s.log('start B'+str(j),1+j*2)
    z=x[:n].repeat(4,1,1);e=last[:n].repeat(4);arm=t.arange(4,device=x.device).repeat_interleave(n)
    pos=t.arange(s.W,device=x.device)
    causal=pos[None,:]>pos[:,None]
    name=(pos[None,:]>=4)&(pos[None,:]<=e[:,None]-7)
    tail=pos[None,:]>e[:,None]-7
    for j in range(14,40):
        with s.layers(j)as ls:
            l=ls[0];m=l.self_attn
            for h in x.split(40):h.copy_(s.block(l,h))
            for off in range(0,len(z),40):
                r=slice(off,off+40);u=z[r];b=l.input_layernorm(u)
                def qkv(w):return w(b).view(len(b),s.W,-1,m.head_dim)
                q=m.q_norm(qkv(m.q_proj)).transpose(1,2)
                k=m.k_norm(qkv(m.k_proj)).transpose(1,2)
                q,k=apply_rotary_pos_emb(q,k,*s.rot)
                v=qkv(m.v_proj).transpose(1,2).repeat_interleave(m.num_key_value_groups,1)
                w=(q@k.repeat_interleave(m.num_key_value_groups,1).transpose(-1,-2))*m.scaling
                edge=(tail[r,:,None]&name[r,None,:])[:,None]
                w=w.masked_fill(causal,-t.inf)
                w=w-edge*((arm[r]&1).float()[:,None,None,None]*np.log(2.))
                p=w.softmax(-1)
                p=p*(1.-edge*((arm[r]&2).float()[:,None,None,None]*.25))
                u.add_(m.o_proj((p@v).transpose(1,2).reshape_as(u)))
                u.add_(l.mlp(l.post_attention_layernorm(u)))
        s.log('names B'+str(j),30+int((j-13)*2.6))
    y=s.score(z,e).view(4,n,-1)
    bas=s.score(x,last)
    err=float((y[0]-bas[:n]).abs().max())
    assert err<.002 and t.isfinite(y).all()and t.isfinite(bas).all()
    np.save(s.out/'y.npy',y.cpu().numpy());np.save(s.out/'extra.npy',bas[n:].cpu().numpy())
    write(s.out/'audit.json',dict(replay=err))
if __name__=='__main__':launch(run)