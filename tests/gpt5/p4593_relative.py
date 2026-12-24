from p4593_heads import *
def check_relative():
    d,p=start('test1')
    h=verified('follow1')
    y=cent(np.load(h/'causal.npz')['y'].astype(float));rates={};out={}
    for name,z in zip(['original','five','random','up','gate'],y):
        x=z[:,3:,3:];e=linear(z,p['W'])-x
        rates[name]=dict(total=(WTS@loss(e))/(WTS@loss(x-z[:,:1,:1])),inter=(WTS@loss(dc(e)))/(WTS@loss(dc(x))))
        out[name]={k:ci(v)for k,v in rates[name].items()}
    for a,b in [('up','gate'),('up','original'),('five','random')]:
        out[a+'Vs'+b]={k:ci(1-v/rates[b][k])for k,v in rates[a].items()}
    lens=np.load(D/'massHeadPiece.npz')['length']
    sel=lens<=9
    actual=dc(local(d,8)[1]);pred=cent(p['emb_mass'])
    out['length9']=float(1-((pred-actual)[sel]**2).sum()/((actual[sel])**2).sum())
    print(out)
    save(D/'relative.json',out)
if __name__=='__main__':check_relative()
