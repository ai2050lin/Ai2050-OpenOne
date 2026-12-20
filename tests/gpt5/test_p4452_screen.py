"""Isolated algebra fixtures only. No original measurements or models."""
import unittest
from fractions import Fraction as F
import p4452_screen as s


def certificate(d):
    return dict(target={'t': 1}, guard={'p': 1}, A=1, B=1, d=d)


class Screen(unittest.TestCase):
    def setUp(self):
        self.blocks = (certificate('1/20'), certificate('3/20'))

    def test_strict_with_shared_budget(self):
        self.assertEqual(s.screen(self.blocks)['lower'], 24)
        level = s.first_only_threshold(self.blocks)
        self.assertEqual(level, F(9, 100))
        col = {'t': level, 'p': 0}
        self.assertFalse(s.screen(self.blocks, [col])['excluded'])
        col['t'] -= F(1, 10**20)
        self.assertTrue(s.screen(self.blocks, [col])['excluded'])

    def test_infinity_norm_and_both_branches(self):
        same = {'t': 10, 'p': 10}
        self.assertEqual(s.screen(self.blocks, [same]*200)['lower'], 24)
        useful = {'t': 0, 'p': F(2,25)}
        self.assertTrue(s.screen(self.blocks, [useful])['excluded'])
        self.assertFalse(s.screen(self.blocks, [useful], [{'t': 1, 'p': 0}])['excluded'])

    def test_additive_has_a_sign(self):
        a, _ = self.blocks
        self.assertTrue(s.residual_screen(a, {'t': -1, 'p': 0})['excluded'])
        self.assertFalse(s.residual_screen(a, {'t': 0, 'p': '-1/10'})['excluded'])

    def test_bad_inputs(self):
        a, _ = self.blocks
        for bad in ({'t': 1}, {'p': 1, 't': float('nan')}):
            with self.assertRaises(ValueError):
                s.requirement(a, [bad])
        for other in (dict(a, A=2), dict(a, guard={'t':1}), dict(a, d=0)):
            with self.assertRaises(ValueError):
                s.requirement(other)


if __name__ == '__main__':
    unittest.main()
