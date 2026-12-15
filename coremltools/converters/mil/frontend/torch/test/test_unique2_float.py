import torch

import coremltools as ct


class _UniqueModel(torch.nn.Module):
    def forward(self, x):
        return torch.unique(x, sorted=True, return_inverse=True, return_counts=True)


def test_torch_unique_preserves_float_values_without_int32_truncation():
    x = torch.tensor([1.25, -2.75, 1.25, 0.5, -2.75, 1.0, 0.0, 1.75])
    traced = torch.jit.trace(_UniqueModel().eval(), x).eval()
    mil_prog = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=x.shape)],
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT32,
        convert_to="milinternal",
    )
    main_block = mil_prog.functions["main"]
    equal_ops = [op for op in main_block.operations if op.op_type == "equal"]
    assert len(equal_ops) == 1
    assert equal_ops[0].x.dtype.__name__ == "fp32"
    assert equal_ops[0].y.dtype.__name__ == "fp32"
