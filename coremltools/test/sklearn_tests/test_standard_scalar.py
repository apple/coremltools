# Copyright (c) 2017, Apple Inc. All rights reserved.
#
# Use of this source code is governed by a BSD-3-clause license that can be
# found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause

import unittest

import numpy as np

from ..utils import load_test_data
from coremltools._deps import _HAS_SKLEARN
from coremltools.models.utils import (_is_macos, _macos_version,
                                      evaluate_transformer)

if _HAS_SKLEARN:
    from sklearn.preprocessing import StandardScaler

    from coremltools.converters import sklearn as converter


@unittest.skipUnless(
    _is_macos() and _macos_version() >= (10, 13), "Only supported on macOS 10.13+"
)
@unittest.skipIf(not _HAS_SKLEARN, "Missing scikit-learn. Skipping tests.")
class StandardScalerTestCase(unittest.TestCase):
    """
    Unit test class for testing scikit-learn converter.
    """

    def test_random(self):
        # Generate some random data
        X = np.random.random(size=(50, 3))

        cur_model = StandardScaler()

        output = cur_model.fit_transform(X)

        spec = converter.convert(cur_model, ["a", "b", "c"], "out").get_spec()

        metrics = evaluate_transformer(
            spec,
            [dict(zip(["a", "b", "c"], row)) for row in X],
            [{"out": row} for row in output],
        )

        assert metrics["num_errors"] == 0

    def test_generated_data(self):
        scikit_data = load_test_data()
        scikit_model = StandardScaler().fit(scikit_data["data"])

        spec = converter.convert(
            scikit_model, scikit_data["feature_names"], "out"
        ).get_spec()

        input_data = [
            dict(zip(scikit_data["feature_names"], row)) for row in scikit_data["data"]
        ]

        output_data = [{"out": row} for row in scikit_model.transform(scikit_data["data"])]

        metrics = evaluate_transformer(spec, input_data, output_data)

        assert metrics["num_errors"] == 0


@unittest.skipIf(not _HAS_SKLEARN, "Missing scikit-learn. Skipping tests.")
class StandardScalerSpecTestCase(unittest.TestCase):
    """The exported shift and scale must match what the model actually applies.

    Spec-level: this reads the exported protobuf, so it needs no Core ML
    runtime and runs on every platform (#2985).
    """

    def _exported_scaler(self, model):
        spec = converter.convert(model, ["a"], "out").get_spec()
        return spec.pipeline.models[-1].scaler

    def test_default_scaler_centers_and_scales(self):
        scaler = self._exported_scaler(StandardScaler().fit(np.array([[2.0], [6.0]])))

        assert list(scaler.shiftValue) == [-4.0]
        assert list(scaler.scaleValue) == [0.5]

    def test_with_mean_false_does_not_shift(self):
        scaler = self._exported_scaler(
            StandardScaler(with_mean=False).fit(np.array([[2.0], [6.0]]))
        )

        assert list(scaler.shiftValue) == [0.0]
        assert list(scaler.scaleValue) == [0.5]

    def test_with_std_false_does_not_scale(self):
        scaler = self._exported_scaler(
            StandardScaler(with_std=False).fit(np.array([[2.0], [6.0]]))
        )

        assert list(scaler.shiftValue) == [-4.0]
        assert list(scaler.scaleValue) == [1.0]

    def test_with_mean_and_std_false_is_the_identity(self):
        scaler = self._exported_scaler(
            StandardScaler(with_mean=False, with_std=False).fit(
                np.array([[2.0], [6.0]])
            )
        )

        assert list(scaler.shiftValue) == [0.0]
        assert list(scaler.scaleValue) == [1.0]
