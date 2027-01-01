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
    def test_spec_respects_with_mean(self):
        X = np.array([[2.0, -3.0, 7.0], [6.0, 1.0, 7.0], [10.0, 5.0, 7.0]])
        X_test = np.array([[4.0, 2.0, 7.0], [12.0, -5.0, 9.0]])

        for n_features in (1, 3):
            for with_mean in (True, False):
                with self.subTest(n_features=n_features, with_mean=with_mean):
                    model = StandardScaler(with_mean=with_mean).fit(X[:, :n_features])
                    spec = converter.convert(model, "input", "out").get_spec()
                    if spec.WhichOneof("Type") == "pipeline":
                        spec = spec.pipeline.models[-1]
                    self.assertTrue(spec.HasField("scaler"))
                    scaler = spec.scaler

                    # Evaluate the exported affine parameters without requiring
                    # the macOS Core ML runtime.
                    result = (
                        X_test[:, :n_features] + np.array(scaler.shiftValue)
                    ) * np.array(scaler.scaleValue)
                    np.testing.assert_allclose(
                        result, model.transform(X_test[:, :n_features])
                    )
