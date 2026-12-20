"""Isolated arithmetic checks for a mathematical construction only.

No model, corpora, activations, fitting, task runner or network. These checks
do not measure a trained network. Two one-hot inputs are assumed, not learned.
"""
from fractions import Fraction as F
from math import exp,sqrt
import struct
import unittest
from p4444_column import bf16_numbers, strict_window
from bisect import bisect_left

def f32(x):
    return struct.unpack('>f',struct.pack('>f',x))[0]

def bf(x):
    # Round a finite binary32 value to nearest bfloat16, ties to even.
    v=struct.unpack('>I',struct.pack('>f',x))[0]
    if v>=0x7f800000 and v<0x80000000 or v>=0xff800000:
        raise ValueError('nonfinite')
    top=(v+0x7fff+((v>>16)&1))>>16
    return struct.unpack('>f',struct.pack('>I',top<<16))[0]

def gate(t):
    return bf(f32(t/(1+exp(-t))))

def logits(y):
    # Residual contains three unit entries (row, column, constant) and y.
    # Only the unit constant and y enter the eight illustrative readout rows.
    inv=f32(1/sqrt(f32(f32((3+y*y)/2002)+f32(1e-6))))
    bias,colour=bf(inv),bf(f32(y*inv))
    return tuple(bf(f32(2*k*colour-k*k*bias)) for k in range(8))

def read_cell(same_row,same_column,stored,untouched):
    # Two affected terms suffice to check all four index-equality classes.
    # When the column differs, the up value at the changed row is unchanged.
    changed_row=bf(stored/8) if same_column else bf(untouched/8)
    y=bf(gate(8 if same_row else 0)*changed_row)
    if not same_row:
        y=bf(y+bf(gate(8)*bf(untouched/8)))
    return y

class Arithmetic(unittest.TestCase):
    def test_gate_and_rounding(self):
        self.assertEqual(gate(0),0)
        self.assertEqual(gate(8),8)
        self.assertEqual((bf(1+2**-8),bf(1+3*2**-8)),(1,1+2**-6))
        grid=bf16_numbers()
        for k in range(8):
            for x in (k/8, k, *logits(k)):
                self.assertEqual(grid[bisect_left(grid,F(x))],F(x))

    def test_eight_codes(self):
        margins=[]
        for k in range(8):
            y=bf(gate(8)*bf(k/8))
            self.assertEqual(y,k)
            s=logits(y)
            margins.append(s[k]-max(v for t,v in enumerate(s) if t!=k))
        self.assertGreater(min(margins),0)
        print('Isolated eight-code arithmetic, post-RMS margins:',margins,flush=True)

    def test_transition_classes(self):
        self.assertEqual(1+999+999+999**2,10**6)
        changes=checks=0
        for k in range(8):
            for to in range(8):
                if k==to:
                    continue
                changes+=1
                self.assertEqual(read_cell(True,True,k,0),k)
                self.assertEqual(read_cell(True,True,to,0),to)
                for other in range(8):
                    for row,col in ((True,False),(False,True),(False,False)):
                        before=read_cell(row,col,k,other)
                        after=read_cell(row,col,to,other)
                        self.assertEqual(before,other)
                        self.assertEqual(logits(before),logits(after))
                        checks+=1
        self.assertEqual((changes,checks),(56,1344))
        print('Symbolic cases only: changes',changes,'guard equality cases',checks,flush=True)

    def test_control_all_four_equalities_with_explicit_sums(self):
        # Cross-check the compressed four-case reasoning by expanding a 3x3 sum.
        table=[[0,3,1],[4,0,7],[1,2,6]]
        for i in range(3):
            for j in range(3):
                for r in range(3):
                    for c in range(3):
                        for code in (0,1,7):
                            val=sum(gate(8*int(r==a))*sum(bf((code if (a,b)==(i,j) else table[a][b])/8)
                                    *int(c==b) for b in range(3)) for a in range(3))
                            self.assertEqual(val,read_cell(i==r,j==c,code,table[r][c]))

    def test_half_step_and_hidden_leak(self):
        # Exact real readout at code 3; a half-step towards code 4 creates a tie.
        w=strict_window((0,k,(3-k)**2,2*(3-k)*7) for k in range(8) if k!=3)
        self.assertEqual((w.low.edge,w.high.edge),(-F(1,14),F(1,14)))
        self.assertFalse(w.accepts(F(1,14)))
        self.assertTrue(w.accepts(F(1,15)))
        self.assertNotEqual(logits(3),logits(bf(3+7/15)))

    def test_column_products_do_not_identify_gating(self):
        # x=e_1 in both examples. Identical mid=1 but different up derivatives.
        self.assertEqual(bf(gate(8)*bf(1/8)),bf(gate(16)*bf(1/16)))
        self.assertNotEqual(gate(8),gate(16))

if __name__=='__main__':
    unittest.main()
