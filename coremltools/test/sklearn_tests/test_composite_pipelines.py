# Copyright (c) 2017, Apple Inc. All rights reserved.
#
# Use of this source code is governed by a BSD-3-clause license that can be
# found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause

import unittest

import pandas as pd
from packaging.version import Version

from ..utils import load_test_data
from coremltools._deps import _HAS_SKLEARN, _SKLEARN_VERSION
from coremltools.converters.sklearn import convert
from coremltools.models.utils import (_is_macos, _macos_version,
                                      evaluate_regressor, evaluate_transformer)

if _HAS_SKLEARN:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler


@unittest.skipUnless(
    _HAS_SKLEARN and _SKLEARN_VERSION >= Version("0.21"),
    "Pipeline passthrough requires scikit-learn 0.21 or later.",
)
class PipelinePassthroughTest(unittest.TestCase):
    def test_disabled_steps(self):
        scaler = StandardScaler()
        regressor = LinearRegression()
        pipeline = Pipeline(
            [
                ("skip_first", "passthrough"),
                ("scaler", scaler),
                ("skip_middle", None),
                ("regressor", regressor),
            ]
        )
        pipeline.fit([[0, 1], [1, 0], [1, 1]], [2, 3, 5])

        without_disabled_steps = Pipeline([("scaler", scaler), ("regressor", regressor)])
        self.assertEqual(
            convert(pipeline).get_spec(), convert(without_disabled_steps).get_spec()
        )

    def test_predictor_before_final_passthrough(self):
        regressor = LinearRegression().fit([[0], [1]], [0, 1])
        pipeline = Pipeline([("regressor", regressor), ("skip", "passthrough")])
        with self.assertRaisesRegex(ValueError, "position 0 interpreted as regressor"):
            convert(pipeline)


@unittest.skipIf(not _HAS_SKLEARN, "Missing sklearn. Skipping tests.")
class GradientBoostingRegressorScikitNumericTest(unittest.TestCase):

    @unittest.skipIf(not _HAS_SKLEARN, "Missing sklearn. Skipping tests.")
    @unittest.skipIf(_SKLEARN_VERSION >= Version("0.22"),
        "categorical_features parameter to OneHotEncoder() deprecated after SciKit Learn 0.22."
    )
    def test_OHE_plus_normalizer(self):
        data = load_test_data()

        pl = Pipeline(
            [
                ("OHE", OneHotEncoder(categorical_features=[8], sparse=False)),
                ("Scaler", StandardScaler()),
            ]
        )

        pl.fit(data.data, data.target)

        # Convert the model
        spec = convert(pl, data.feature_names, "out")

        if _is_macos() and _macos_version() >= (10, 13):
            input_data = [dict(zip(data.feature_names, row)) for row in data.data]
            output_data = [{"out": row} for row in pl.transform(data.data)]

            result = evaluate_transformer(spec, input_data, output_data)
            assert result["num_errors"] == 0

    @unittest.skipIf(_SKLEARN_VERSION >= Version("0.22"),
        "categorical_features parameter to OneHotEncoder() deprecated after SciKit Learn 0.22."
    )
    def _test_OHE_plus_trees(self, loss='ls'):

        data = load_test_data()

        pl = Pipeline(
            [
                ("OHE", OneHotEncoder(categorical_features=[8], sparse=False)),
                ("Trees", GradientBoostingRegressor(random_state=1, loss=loss)),
            ]
        )

        pl.fit(data.data, data.target)

        # Convert the model
        spec = convert(pl, data.feature_names, "target")

        if _is_macos() and _macos_version() >= (10, 13):
            # Get predictions
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df["target"] = pl.predict(data.data)

            # Evaluate it
            result = evaluate_regressor(spec, df, "target", verbose=False)

            assert result["max_error"] < 0.0001

    def test_OHE_plus_trees(self):
        self._test_OHE_plus_trees()

    def test_OHE_plus_trees_with_huber_loss(self):
        self._test_OHE_plus_trees(loss='huber')
