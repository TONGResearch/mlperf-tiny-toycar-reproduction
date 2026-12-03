"""Boundary and physical-invariant checks for paired evaluation."""
import unittest
import numpy as np
from paired_core import quantize_int8, dequantize_int8, extra_noise


class IntegerInterfaceTests(unittest.TestCase):
    def test_known_affine_values_and_clipping(self):
        q, stats = quantize_int8(np.array([-100., -1., 0., 1., 100.]), .5, -3)
        np.testing.assert_array_equal(q, np.array([-128, -5, -3, -1, 127], np.int8))
        self.assertEqual(stats['n_outside_grid'], 2)
        np.testing.assert_array_equal(dequantize_int8(q,.5,-3), [-62.5,-1.,0.,1.,65.])

    def test_runtime_scalar_half_cases(self):
        q, _ = quantize_int8(np.array([-.75,-.25,.25,.75]), .5, -3)
        # Recorded from the installed native QUANTIZE operator, not inferred
        # from NumPy's nearest-even rounding. Larger SIMD blocks may differ.
        np.testing.assert_array_equal(q, [-5,-4,-2,-1])

    def test_reject_invalid_parameters(self):
        for scale in (0., -1., float('nan')):
            with self.assertRaises(ValueError):
                quantize_int8(np.ones(3), scale, 0)
        with self.assertRaises(ValueError):
            dequantize_int8(np.ones(3,np.float32),.5,0)

    def test_full_frame_batching_matches_row_inputs(self):
        x=np.linspace(-80,20,3*640,dtype=np.float32).reshape(3,640)
        batch,_=quantize_int8(x,.3583625555038452,82)
        rows=np.concatenate([quantize_int8(x[i:i+1],.3583625555038452,82)[0] for i in range(3)])
        np.testing.assert_array_equal(batch,rows)


class NoiseTests(unittest.TestCase):
    def test_snr_identity_and_unclipped_audio(self):
        x = np.full(16000,.9,np.float32)
        y, stats = extra_noise(x,'ab'*32,20261125,10)
        self.assertAlmostEqual(stats['achieved_snr_db'],10,places=5)
        self.assertTrue(stats['peak_abs']>1)
        np.testing.assert_array_equal(y,extra_noise(x,'ab'*32,20261125,10)[0])
        self.assertFalse(np.array_equal(y,extra_noise(x,'ac'*32,20261125,10)[0]))
        y20, _ = extra_noise(x,'ab'*32,20261125,20)
        np.testing.assert_allclose((y-x)/np.sqrt(10),y20-x,atol=1e-7)

    def test_silence_has_explicit_policy(self):
        x=np.zeros(100,np.float32)
        y, stats=extra_noise(x,'ab'*32,20261125,20)
        np.testing.assert_array_equal(y,x)
        self.assertTrue(stats['silent_unchanged'])
        self.assertIsNone(stats['achieved_snr_db'])


if __name__=='__main__':
    unittest.main()
