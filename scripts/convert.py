"""Run the pinned llama.cpp converter with an optional CPU repacking accelerator."""

import ctypes
import runpy
import sys
from pathlib import Path

import numpy as np
import torch


def bind(lib):
    fn = ctypes.CDLL(str(lib.resolve())).repack
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t]
    fn.restype = None

    def repack(p, s):
        p, s = p.contiguous(), s.contiguous()
        rows, cols = p.shape
        if (
            p.dtype != torch.uint8
            or s.dtype != torch.uint8
            or p.device.type != "cpu"
            or s.device.type != "cpu"
            or cols % 16
            or s.shape != (rows, cols // 16)
        ):
            raise ValueError("Incompatible MXFP4 data")
        result = np.empty((rows, cols // 16 * 17), np.uint8)
        fn(p.data_ptr(), s.data_ptr(), result.ctypes.data, s.numel())
        return result

    return repack


if __name__ == "__main__":
    root = Path(sys.argv.pop(1)).resolve()
    sys.path[:0] = [str(root), str(root / "gguf-py")]
    from conversion.base import ModelBase

    fast = bind(Path(__file__).with_name("repack.so"))
    gen = torch.Generator().manual_seed(3060)
    for rows, width in ((4096, 768), (768, 4096)):
        p, s = (
            torch.randint(256, (rows, width // div), dtype=torch.uint8, generator=gen)
            for div in (2, 32)
        )
        np.testing.assert_array_equal(fast(p, s), ModelBase.repack_mxfp4_blocks(p, s))
    print("Repack parity passed for both projection shapes", flush=True)
    ModelBase.repack_mxfp4_blocks = staticmethod(fast)
    if sys.argv[1:] != ["--check"]:
        runpy.run_path(str(root / "convert_hf_to_gguf.py"), run_name="__main__")
