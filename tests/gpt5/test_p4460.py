import unittest
import numpy as np
import p4460_run as r
import p4460_path as h
import p4460_path_score as s
import p4460_address as z
import p4460_single as u

class PathChecks(unittest.TestCase):
    def test_dx(self):
        x=np.arange(30).reshape(10,3)
        self.assertTrue(np.array_equal(r.dx(x)[::2],x[1::2]-x[::2]))
        self.assertTrue(np.array_equal(r.dx(x)[::2],-r.dx(x)[1::2]))
    def test_inverse(self):
        self.assertTrue(np.allclose(r.inv(np.array([[3.,4.],[1.,-1.]])),[[1/np.sqrt(12.500001)],[1/np.sqrt(1.000001)]]))
    def test_projection(self):
        counts=np.ones((7,2))
        full=np.array([.5,2.])
        z=np.zeros(2)
        u=s.estimate(full,full,z,counts)
        self.assertEqual((u['only'],u['rescue'],u['share'],u['interaction']),(0.,0.,1.,0.))
        u=s.estimate(full,z,z,counts)
        self.assertEqual((u['only'],u['rescue'],u['share'],u['interaction']),(1.,0.,.5,1.))
    def test_frozen(self):
        plan,q,sel=h.design()
        self.assertEqual(len(set(sel['top'])&set(sel['size'])),17)
        self.assertEqual(len(q['cases']),1600)
        for i,j in zip(q['cases'][::2],q['cases'][1::2]):
            self.assertEqual((i['noun'],i['order'],i['pos']),(j['noun'],j['order'],j['pos']))
    def test_algebra(self):
        rng=np.random.default_rng(3)
        d=rng.normal(size=(64,16))
        w={'wu':rng.normal(size=(9,16)),'wg':rng.normal(size=(9,16))}
        w.update(cu=d@w['wu'].T,cg=d@w['wg'].T,means=np.zeros((4,64)))
        x=rng.normal(size=(8,64))
        p=rng.normal(size=(8,16))
        z=r.predict(dict(r=p,x=x,product=np.zeros((8,9))),w,d,dict(one=[3],top=[1,2,4]))
        def actual(v):
            h=v*r.inv(v)
            return h@w['wu'].T*r.silu(h@w['wg'].T)
        self.assertTrue(np.allclose(z['dz_full'],actual(p+r.dx(x)@d)-actual(p)))
        self.assertTrue(np.allclose(z['dz_top'],actual(p+r.dx(x)[:,[1,2,4]]@d[[1,2,4]])-actual(p)))

class LocalFeasibility(unittest.TestCase):
    def test_kernel_explicit(self):
        gen=np.random.default_rng(11)
        x=gen.normal(size=(13,7))
        v=gen.normal(size=(13,3))
        y=np.eye(11)[:,[1,8]]
        phi=(v[:11,:,None]*x[:11,None,:]).reshape(11,-1)
        lam=1e-6*np.sum(phi**2)/11
        direct=phi.T@np.linalg.solve(phi@phi.T+lam*np.eye(11),y)
        candidate=z.solve(x,v,y).transpose(0,2,1).reshape(21,2)
        self.assertTrue(np.allclose(candidate,direct))
        self.assertFalse(np.allclose(candidate[:,0],candidate[:,1]))
    def test_write(self):
        rng=np.random.default_rng(4460)
        x=rng.normal(size=(80,5,9))
        w=rng.normal(size=(9,42))
        self.assertTrue(np.allclose(z.write_norm(x,w),np.linalg.norm(x@w,axis=-1)))
    def test_negative_leak(self):
        def screen(x,y,z0):
            return z.stats(np.array([x,3.,y]),np.array([5.,7.,z0]),np.array([True,True,False]))[4:]
        self.assertEqual(screen(2,-.2,.5),(True,True))
        self.assertEqual(screen(2,-.2,.501),(True,False))
        self.assertEqual(screen(2,-.201,.499),(False,False))
        self.assertEqual(screen(1.99,0,0),(False,False))
    def test_cube(self):
        self.assertEqual(len(set(u.ARMS)),14)
        for k in 'ZC':
            bits={'000','111'}|{arm[1:3]+str(int(arm.endswith('o'))) for arm in u.ARMS if arm.startswith(k)}
            self.assertEqual(bits,{format(i,'03b') for i in range(8)})

if __name__=='__main__':unittest.main()
