# Copyright (c) 2026, Apple Inc. All rights reserved.
#
# Use of this source code is governed by a BSD-3-clause license that can be
# found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause

import unittest

import numpy as np

from coremltools.converters.mil.mil.ops.defs.iOS18.compression import constexpr_lut_to_dense


class TestBlockIndexedDecompression(unittest.TestCase):

    def test_block_lut_matches_elementwise_reference(self):
        rng = np.random.default_rng(18)
        for vec, axis in ((1, None), (2, 0), (3, -1)):
            with self.subTest(vector_size=vec, vector_axis=axis):
                shape = (4, 6, 3)
                blocks = (2, 3, 1)
                indices = rng.integers(0, 16, size=shape, dtype=np.uint8)[::-1]
                lut = np.arange(2 * 3 * 16 * vec, dtype=np.float16).reshape((*blocks, 16, vec))
                out_shape = list(shape)
                if axis is not None:
                    out_shape[axis] *= vec
                expected = np.empty(out_shape, dtype=lut.dtype)
                for index in np.ndindex(shape):
                    block = tuple(i // (n // count) for i, n, count in zip(index, shape, blocks))
                    for lane in range(vec):
                        target = list(index)
                        if axis is not None:
                            target[axis] = index[axis] * vec + lane
                        expected[tuple(target)] = lut[(*block, indices[index], lane)]
                actual = constexpr_lut_to_dense.decompress(indices, lut, axis)
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)
