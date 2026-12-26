# Copyright (c) 2024, Apple Inc. All rights reserved.
#
# Use of this source code is governed by a BSD-3-clause license that can be
# found in the LICENSE.txt file or at https://opensource.org/licenses/BSD-3-Clause
import pytest
import torch

from coremltools.optimize.torch.pruning import MagnitudePruner, MagnitudePrunerConfig
from coremltools.optimize.torch.pruning._utils import magnitude_ranked_mask


@pytest.mark.parametrize("dtype,large", [
    (torch.float16, 4096.0), (torch.bfloat16, 512.0),
    (torch.float32, 2.0**25), (torch.float64, 2.0**54),
])
@pytest.mark.parametrize("shape,granularity,mask_shape", [
    ((5,), "per_scalar", (5,)),
    ((5, 3), "per_scalar", (5, 3)),
    ((5, 3, 2), "per_kernel", (5, 3, 1)),
    ((5, 3, 2, 3), "per_channel", (5, 1, 1, 1)),
    ((5, 3, 2, 3, 2), "per_kernel", (5, 3, 1, 1, 1)),
])
@pytest.mark.parametrize("block_size", [1, 2, 3])
def test_full_sparsity_mask(dtype, large, shape, granularity, mask_shape, block_size):
    # Padding, different weight magnitudes, signs and dtype-specific ULP > 1.
    weights = torch.ones(shape, dtype=dtype)
    weights[0] *= -large
    weights[-1] *= large
    weights[1] *= 0.0
    mask = magnitude_ranked_mask(weights, 1.0, block_size, granularity)
    assert mask.shape == mask_shape
    assert mask.dtype == torch.bool
    assert mask.device == weights.device
    assert not mask.any()


@pytest.mark.parametrize("granularity,expected_shape", [
    ("per_scalar", (5, 3, 2, 2)), ("per_kernel", (5, 3, 1, 1)),
    ("per_channel", (5, 1, 1, 1)),
])
@pytest.mark.parametrize("block_size", [1, 2])
def test_full_sparsity_public_pruner(granularity, expected_shape, block_size):
    model = torch.nn.Conv2d(3, 5, kernel_size=2, bias=False)
    with torch.no_grad():
        model.weight.fill_(2.0**25)
    config = MagnitudePrunerConfig.from_dict({"global_config": {
        "scheduler": {"update_steps": [1, 2]},
        "initial_sparsity": 0.0,
        "target_sparsity": 1.0,
        "granularity": granularity,
        "block_size": block_size,
    }})
    pruner = MagnitudePruner(model, config)
    model = pruner.prepare()
    for _ in range(4):
        pruner.step()
    assert model.weight_mask.shape == expected_shape
    assert not model.weight_mask.any()
    pruner.finalize(inplace=True)
    assert not model.weight.any()
    assert not model(torch.ones(1, 3, 4, 4)).any()
