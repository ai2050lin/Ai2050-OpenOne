from p4642_score import *
def main():
    check_write(A,1<<25)
    p=valid42('gextra1');c=read(p/'choice.json');ix=read(A/'gmap1/index.json')
    assert c['protocol']==sha(A/'extra.md') and set(c['sl'])<=set(ix['train'])
    rows=read(A/'panel.json');f0=np.array([rows[i]['group']for i in c['sl']])
    sens=cluster(f0,abs(np.load(p/'derivatives.npy'))).mean((0,2))
    assert np.allclose(c['sensitivity'],sens)and 20+int(sens.argmax())==c['pick']
    if c['pick']==28:print('B28');return
    opened=read(p/'opened.json');lock=read(p/'lock.json')
    assert c['time']<lock['time']<opened['time']and sha(p/'forecast.npz')==lock['hash']and sha(p/'lock.json')==opened['lock']
    rr=[rows[i]for i in ix['test']];f=np.array([r['group']for r in rr]);b=np.load(p/'y.npy');d=effects(b);y=b.argmax(2)
    flip=y[:,1:]!=y[:,:1]
    pred=read(A/'anchor_pred.json')['glm'];u=np.array([j['clean']for j in pred]);sign=cos(d[:,1],d[:,4])>=0
    out=dict(pick=c['pick'],flips=cnt(flip),alignment=[],models={},cal={},n=int(sum(u)),cleanFlips=int(flip[u,3].sum()),check=read(p/'index.json')['check'])
    for j in range(1,5):
        a=cos(d[::2,j],d[1::2,j]);out['alignment'].append(dict(negative=int(sum(a<0)),ci=ci0(f[::2],a)))
    for k in ['role','first','last','majority','positive']:
        z=np.array([j['pred']['end'][k]for j in pred]);est=(d[:,0]+(2*z-1)[:,None]*d[:,1]).argmax(1)
        out['cal'][k]=dict(direction=int(sum(u&(z==sign))),correct=int(sum(u&flip[:,3]&(est==y[:,4]))),fp=int(sum(u&~flip[:,3]&(est!=y[:,0]))))
    for k,v in np.load(p/'forecast.npz').items():
        if k.endswith('_rank'):continue
        a=v[ix['test']];end=(a[:,:1]+a[:,1:]).argmax(2);start=a[:,:1].argmax(2)
        out['models'][k]=dict(both=cnt(flip&(end==y[:,1:])&(start==y[:,:1])),fp=cnt(~flip&(end!=start)),rms=np.sqrt(cluster(f,((d-a)**2).sum(2)/5).mean(0)).tolist())
    write(A/'extra.json',out);print(c['pick'],out['flips'],out['cal'],out['alignment'])
if __name__=='__main__':main()
