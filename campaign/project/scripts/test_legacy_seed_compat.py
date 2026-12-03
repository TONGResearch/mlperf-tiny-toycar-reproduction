import random
import unittest
from legacy_seed_compat import IntegerBoundRandom,integer_bound


class LegacySeedChecks(unittest.TestCase):
    def test_sequence_matches_integer_reference(self):
        reference=random.Random(17)
        compatible=IntegerBoundRandom(17)
        self.assertEqual([reference.randint(1,1000000000) for _ in range(1000)],
                         [compatible.randint(1,1e9) for _ in range(1000)])

    def test_state_transfer_preserves_next_draw(self):
        reference=random.Random(42)
        for _ in range(13): reference.random()
        compatible=IntegerBoundRandom()
        compatible.setstate(reference.getstate())
        self.assertEqual(reference.randint(1,1000000000),compatible.randint(1,1e9))

    def test_nonintegral_values_rejected(self):
        for value in [1.5,float('nan'),float('inf')]:
            with self.assertRaises(ValueError): integer_bound(value)

    def test_integer_bounds_unchanged(self):
        for value in [-1,0,17,1000000000]:
            self.assertEqual(integer_bound(value),value)


if __name__=='__main__':
    unittest.main(verbosity=2)
