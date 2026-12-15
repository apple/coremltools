import torch
import torch.nn.functional as F

import coremltools as ct


class _ReflectPad3DModel(torch.nn.Module):
    def forward(self, x):
        return F.pad(x, (1, 1, 1, 1, 1, 1), mode="reflect")


def test_reflection_pad_3d_decomposes_into_at_most_2d_pad_ops():
    x = torch.randn(1, 2, 4, 4, 4)
    ep = torch.export.export(_ReflectPad3DModel().eval(), (x,)).run_decompositions({})
    mil_prog = ct.convert(
        ep,
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32,
        convert_to="milinternal",
    )
    main_block = mil_prog.functions["main"]
    pad_ops = [op for op in main_block.operations if op.op_type == "pad"]
    assert len(pad_ops) == 2
    for op in pad_ops:
        pad_vals = op.pad.val.tolist()
        nonzero_dims = sum(
            1 for d in range(len(pad_vals) // 2) if pad_vals[2 * d] != 0 or pad_vals[2 * d + 1] != 0
        )
        assert nonzero_dims <= 2
    assert main_block.outputs[0].shape == (1, 2, 6, 6, 6)
