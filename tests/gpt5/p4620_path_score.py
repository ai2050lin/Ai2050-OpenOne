from p4620_report import *
def main():
    check_write(B,1<<24)
    d=checked('path2');x=np.load(d/'scores.npy').astype(float)
    base=orient(np.stack([x[0],x[0]],1))
    table={};margins=[];panel=[]
    for k,tag in enumerate(['name','outside','full']):
        z=orient(x[1+k*2:3+k*2].transpose(1,0,2,3));panel.append(z)
        aim=gain(z-base)[:,:,[0,2]];margins.append(aim)
        win=winners(z);old=winners(base)
        y=win!=old
        table[tag]=dict(gain=summary20(aim),latin=summary20(aim[:,:,0]),alias=summary20(aim[:,:,1]),
            learn=count((win[:,:,[0,2]]==new[test,None,None]).all(-1)),
            neighbor=count(y[:,:,[1,3]]),leaf=count(y[:,:,4:8]),phyl=count(y[:,:,8:]),
            keep=count((~y[:,:,[1,3,4,5,6,7,8,9,10,11]]).all(-1)))
        print(tag,table[tag])
    name,other,allv=margins
    table['interaction']=summary20(allv-name-other)
    table['fullMinusOutside']=summary20(allv-other)
    table['fullMinusName']=summary20(allv-name)
    table['rmsInteraction']=float(np.sqrt(summary(((allv-name-other)**2).mean((1,2)),test)))
    print(table['interaction'],table['fullMinusOutside'],table['fullMinusName'])
    np.savez(B/'path.npz',margins=margins,panel=panel)
    write(B/'path.json',table)
if __name__=='__main__':main()
