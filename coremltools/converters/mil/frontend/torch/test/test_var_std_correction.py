import math

import torch

import coremltools as ct


class _VarStdModel(torch.nn.Module):
    def forward(self, x):
        return torch.var(x), torch.std(x), torch.var(x, correction=0), torch.std(x, correction=0)


def test_torch_export_var_std_default_unbiased_correction():
    x = torch.randn(2, 3)
    ep = torch.export.export(_VarStdModel().eval(), (x,)).run_decompositions({})
    mil_prog = ct.convert(
        ep,
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32,
        convert_to="milinternal",
    )
    main_block = mil_prog.functions["main"]
    var_unbiased, std_unbiased, var_biased, std_biased = main_block.outputs

    # For N=6 elements, default correction=None must apply Bessel's factor N/(N-1) = 6/5 = 1.2.
    assert var_unbiased.op.op_type == "mul"
    assert math.isclose(float(var_unbiased.op.y.val), 6.0 / 5.0, rel_tol=1e-5)

    assert std_unbiased.op.op_type == "sqrt"
    assert std_unbiased.op.x is var_unbiased

    assert var_biased.op.op_type == "mul"
    assert math.isclose(float(var_biased.op.y.val), 1.0, rel_tol=1e-5)
    assert var_unbiased.op.x is var_biased.op.x
    assert std_biased.op.op_type == "sqrt"
    assert std_biased.op.x is var_biased.op.x
