# Copyright (c) 2017, Apple Inc. All rights reserved.
#
# Use of this source code is governed by a BSD-3-clause license that can be
# found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause

import unittest

import numpy as np

from ..utils import load_test_data
from coremltools._deps import _HAS_SKLEARN, _HAS_XGBOOST

if _HAS_SKLEARN:
    from sklearn.tree import DecisionTreeRegressor

    from coremltools.converters import sklearn as skl_converter


@unittest.skipIf(not _HAS_SKLEARN, "Missing sklearn. Skipping tests.")
class DecisionTreeRegressorScikitTest(unittest.TestCase):
    """
    Unit test class for testing scikit-learn converter.
    """

    @classmethod
    def setUpClass(self):
        """
        Set up the unit test by loading the dataset and training a model.
        """
        scikit_data = load_test_data()
        scikit_model = DecisionTreeRegressor(random_state=1)
        scikit_model.fit(scikit_data["data"], scikit_data["target"])

        # Save the data and the model
        self.scikit_data = scikit_data
        self.scikit_model = scikit_model


    def test_conversion(self):
        feature_names = self.scikit_data["feature_names"]
        output_name = "target"
        spec = skl_converter.convert(
            self.scikit_model, feature_names, "target"
        ).get_spec()
        self.assertIsNotNone(spec)

        # Test the model class
        self.assertIsNotNone(spec.description)
        self.assertIsNotNone(spec.treeEnsembleRegressor)

        # Test the interface class
        self.assertEqual(spec.description.predictedFeatureName, "target")

        # Test the inputs and outputs
        self.assertEqual(len(spec.description.output), 1)
        self.assertEqual(spec.description.output[0].name, "target")
        self.assertEqual(
            spec.description.output[0].type.WhichOneof("Type"), "doubleType"
        )
        for input_type in spec.description.input:
            self.assertEqual(input_type.type.WhichOneof("Type"), "doubleType")
        self.assertEqual(
            sorted(feature_names), sorted(map(lambda x: x.name, spec.description.input))
        )

        # Test the linear regression parameters.
        tr = spec.pipelineRegressor.pipeline.models[
            1
        ].treeEnsembleRegressor.treeEnsemble
        self.assertIsNotNone(tr)
        self.assertEqual(len(tr.nodes), self.scikit_model.tree_.node_count)

    def test_missing_value_routing(self):
        if not hasattr(self.scikit_model.tree_, "missing_go_to_left"):
            self.skipTest("This scikit-learn version does not support missing values in trees.")

        data = [[0.0], [1.0], [2.0], [3.0], [np.nan]]
        for missing_target in (0.0, 10.0):
            with self.subTest(missing_target=missing_target):
                model = DecisionTreeRegressor(max_depth=1, random_state=0)
                model.fit(data, [0.0, 0.0, 10.0, 10.0, missing_target])
                spec = skl_converter.convert(model, "x", "y").get_spec()
                regressor = spec.pipelineRegressor.pipeline.models[-1]
                tree = regressor.treeEnsembleRegressor.treeEnsemble
                nodes = {node.nodeId: node for node in tree.nodes}
                root = nodes[0]
                self.assertEqual(
                    root.missingValueTracksTrueChild, bool(model.tree_.missing_go_to_left[0])
                )
                child_id = (
                    root.trueChildNodeId if root.missingValueTracksTrueChild else root.falseChildNodeId
                )
                self.assertEqual(
                    nodes[child_id].evaluationInfo[0].evaluationValue,
                    model.predict([[np.nan]])[0],
                )

    def test_conversion_bad_inputs(self):
        # Error on converting an untrained model
        with self.assertRaises(Exception):
            model = DecisionTreeRegressor()
            spec = skl_converter.convert(model, "data", "out")

        # Check the expected class during conversion.
        from sklearn.preprocessing import OneHotEncoder

        with self.assertRaises(Exception):
            model = OneHotEncoder()
            spec = skl_converter.convert(model, "data", "out")
