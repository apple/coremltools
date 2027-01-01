# Copyright (c) 2017, Apple Inc. All rights reserved.
#
# Use of this source code is governed by a BSD-3-clause license that can be
# found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause


from coremltools import proto

from ... import SPECIFICATION_VERSION
from ..._deps import _HAS_SKLEARN
from ...models import MLModel as _MLModel
from ...models._interface_management import \
    set_transform_interface_params as _set_transform_interface_params

if _HAS_SKLEARN:
    from sklearn.preprocessing import StandardScaler

    from . import _sklearn_util

    sklearn_class = StandardScaler

model_type = "transformer"


def convert(model, input_features, output_features):
    """Convert a _imputer model to the protobuf spec.

    Parameters
    ----------
    model: Imputer
        A trained Imputer model.

    input_features: str
        Name of the input column.

    output_features: str
        Name of the output column.

    Returns
    -------
    model_spec: An object of type Model_pb.
        Protobuf representation of the model
    """
    if not (_HAS_SKLEARN):
        raise RuntimeError(
            "scikit-learn not found. scikit-learn conversion API is disabled."
        )

    # Test the scikit-learn model
    _sklearn_util.check_expected_type(model, StandardScaler)
    _sklearn_util.check_fitted(model, lambda m: hasattr(m, "mean_"))
    _sklearn_util.check_fitted(model, lambda m: hasattr(m, "scale_"))

    # Set the interface params.
    spec = proto.Model_pb2.Model()
    spec.specificationVersion = SPECIFICATION_VERSION
    spec = _set_transform_interface_params(spec, input_features, output_features)

    # Set the parameters. `with_mean=False` still leaves `mean_` computed, and
    # `with_std=False` leaves `scale_` as None, so writing either of them
    # unconditionally either changed the exported transformation (#2985) or
    # crashed on the None. Emit an identity value for the part the model does
    # not apply, so both vectors keep one entry per feature.
    tr_spec = spec.scaler
    n_features = int(getattr(model, "n_features_in_", 0))
    if not n_features:
        n_features = len(model.mean_) if model.mean_ is not None else (
            len(model.scale_) if model.scale_ is not None else 0)

    if model.with_mean and model.mean_ is not None:
        for x in model.mean_:
            tr_spec.shiftValue.append(-x)
    else:
        for _ in range(n_features):
            tr_spec.shiftValue.append(0.0)

    if model.with_std and model.scale_ is not None:
        for x in model.scale_:
            tr_spec.scaleValue.append(1.0 / x)
    else:
        for _ in range(n_features):
            tr_spec.scaleValue.append(1.0)

    return _MLModel(spec)


def update_dimension(model, input_dimension):
    if not (_HAS_SKLEARN):
        raise RuntimeError(
            "scikit-learn not found. scikit-learn conversion API is disabled."
        )

    _sklearn_util.check_fitted(model, lambda m: hasattr(m, "mean_"))
    _sklearn_util.check_fitted(model, lambda m: hasattr(m, "scale_"))
    # Nothing to do for this model
    return input_dimension


def get_input_dimension(model):
    if not (_HAS_SKLEARN):
        raise RuntimeError(
            "scikit-learn not found. scikit-learn conversion API is disabled."
        )

    _sklearn_util.check_fitted(model, lambda m: hasattr(m, "mean_"))
    _sklearn_util.check_fitted(model, lambda m: hasattr(m, "scale_"))
    # `mean_` and `scale_` are both None for a scaler that neither centers nor
    # scales, so the feature count has to come from the model itself.
    if model.mean_ is not None:
        return len(model.mean_)
    if model.scale_ is not None:
        return len(model.scale_)
    return int(getattr(model, "n_features_in_", 0))
