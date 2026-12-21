"""Single Ascend 910B2 runtime. Data checks do not need an accelerator."""

import os
import sys
from contextlib import nullcontext


def memory():
    import torch

    free, total = torch.npu.mem_get_info(0)
    return {"name": torch.npu.get_device_name(0), "used_bytes": total - free, "total_bytes": total}


def setup(*, worker=False, config=None):
    if sys.platform != "linux":
        raise RuntimeError("Ascend training requires Linux, CANN and torch-npu on a 910B2")
    import torch
    import torch_npu

    npu = torch.npu
    if not npu.is_available() or npu.device_count() != 1:
        raise RuntimeError("Expose one 910B2 via ASCEND_RT_VISIBLE_DEVICES before starting Python")
    npu.set_device(0)
    info = memory()
    if "910B2" not in info["name"].upper() or not npu.is_bf16_supported():
        raise RuntimeError(f"Expected a BF16-capable Ascend 910B2, got {info['name']}")
    if worker:
        fraction = config["device_limit_bytes"] * config["allocator_fraction_of_limit"] / info["total_bytes"]
        npu.set_per_process_memory_fraction(min(0.95, fraction), 0)
    info.update(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                visible=os.getenv("ASCEND_RT_VISIBLE_DEVICES", "single"))
    return info


def device():
    import torch

    setup()
    return torch.device("npu:0")


def autocast(tensor):
    import torch

    if tensor.device.type == "npu":
        return torch.autocast("npu", dtype=torch.bfloat16)
    return nullcontext()


def check_npu():
    import torch

    info = setup()
    x = torch.ones(16, 16, dtype=torch.bfloat16, device="npu:0", requires_grad=True)
    y = (x @ x.T).float().mean()
    y.backward()
    torch.npu.synchronize()
    torch.testing.assert_close(y.detach().cpu(), torch.tensor(16.0))
    torch.testing.assert_close(x.grad.float().cpu(), torch.full((16, 16), 0.125))
    return dict(info, bf16_backward="passed")
