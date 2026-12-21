"""Apply a single local expert permutation to weights, router and activation statistics."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

PROJECTIONS = ("ffn_up_exps.weight", "ffn_down_exps.weight")
ROUTER = ("ffn_gate_inp.weight", "exp_probs_b.bias")


def select(count, energy, keep, method="energy"):
    """Rank by frequency times posterior RMS activation at the down projection."""
    count = np.asarray(count, dtype=np.float64).reshape(-1)
    energy = np.asarray(energy, dtype=np.float64).reshape(-1)
    if count.shape != energy.shape or not 1 <= keep <= count.size:
        raise ValueError("Invalid shape or expert budget")
    if method not in ("energy", "frequency"):
        raise ValueError("Unknown selection method")
    for x in (count, energy):
        if not np.isfinite(x).all() or x.min() < 0 or x.sum() <= 0:
            raise ValueError("Empty or invalid calibration")
    mean = energy.sum() / count.sum()
    rms = np.sqrt((energy + 8 * mean) / (count + 8))
    score = count * rms if method == "energy" else count
    return np.sort(np.argsort(-score, kind="stable")[:keep])


def matrix(data):
    """GGML serializes 2-D imatrix tensors with up to two leading singleton axes."""
    if data.ndim < 2 or any(d != 1 for d in data.shape[:-2]):
        raise ValueError(f"Unexpected statistics shape {data.shape}")
    return data.reshape(data.shape[-2:])


def plan(tensors, keep, method, source_experts=512):
    plan = {}
    for name, mat in tensors.items():
        m = re.fullmatch(r"blk\.(\d+)\.ffn_down_exps\.weight\.in_sum2", name)
        if not m:
            continue
        prefix = f"blk.{m[1]}."
        counts = [tensors[prefix + p + ".counts"].reshape(-1) for p in PROJECTIONS]
        if (
            not np.array_equal(*counts)
            or mat.shape != (source_experts, 4096)
            or counts[0].size != source_experts
            or not np.isfinite(mat).all()
            or (mat < 0).any()
        ):
            raise ValueError(f"Unexpected calibration layout for {prefix}")
        c = counts[0]
        energy = mat.sum(axis=1, dtype=np.float64)
        ids = select(c, energy, keep, method)
        plan[prefix] = {
            "ids": ids.tolist(),
            "observed": int((c > 0).sum()),
            "assignments": int(c.sum()),
            "coverage": float(c[ids].sum() / c.sum()),
            "energy_share": float(energy[ids].sum() / energy.sum()),
        }
    if len(plan) != 28 or not 10 <= keep <= source_experts:
        raise ValueError("Expected 28 complete routed layers and valid expert budget")
    return plan


def remap(name, shape, plan, calibration, source_experts=512):
    m = re.fullmatch(r"(blk\.\d+\.)(.+)", name)
    if not m:
        return None
    prefix, suffix = m.groups()
    if calibration:
        base, _, field = suffix.rpartition(".")
        if base not in PROJECTIONS or field not in ("counts", "in_sum", "in_sum2"):
            return None
    elif suffix not in PROJECTIONS + ROUTER:
        return None
    if shape[0] != source_experts or prefix not in plan:
        raise ValueError(f"Cannot remap {name} shape {shape}")
    return plan[prefix]["ids"]


def logical_view(tensor, calibration):
    if calibration:
        return matrix(tensor.data)
    x = tensor.data
    # The C++ quantizer pads even vectors and matrices to four GGML dimensions.
    if tensor.name.endswith(PROJECTIONS + ROUTER):
        while x.ndim > 1 and x.shape[0] == 1:
            x = x[0]
    return x


def write_subset(reader, output, plan, keep, calibration=False, moments=None, source_experts=512):
    import gguf

    tmp = output.with_suffix(".partial")
    arch = "imatrix" if calibration else reader.fields["general.architecture"].contents()
    if not calibration and (
        arch != "nemochonk" or reader.fields[arch + ".expert_count"].contents() != source_experts
    ):
        raise ValueError(f"Expected a {source_experts}E NemoChonk model")
    writer = gguf.GGUFWriter(tmp, arch)
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        value = field.contents()
        if key == arch + ".expert_count":
            value = keep
        elif calibration and key == "imatrix.chunk_count":
            value = chunk_count(plan, reader.fields["imatrix.chunk_size"].contents())
        elif key == "general.name" and not calibration:
            value = f"NemoChonk Nano Uncensored {keep}E"
        elif key in ("general.size_label", "general.basename"):
            continue
        sub = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(key, value, field.types[0], sub_type=sub)
    rows = []
    for t in reader.tensors:
        if calibration and t.name.endswith(".stats"):
            continue
        shape = logical_view(t, calibration).shape
        ids = remap(t.name, shape, plan, calibration, source_experts=source_experts)
        if ids is not None:
            shape = (keep, *shape[1:])
        quantize = moments is not None and t.name.endswith(PROJECTIONS)
        kind = t.tensor_type
        if quantize:
            if kind != gguf.GGMLQuantizationType.MXFP4 or shape[-1] % 34:
                raise ValueError(f"Expected MXFP4 expert input for {t.name}")
            shape = (*shape[:-1], shape[-1] // 34 * 18)
            kind = gguf.GGMLQuantizationType.Q2_0
        writer.add_tensor_info(
            t.name, shape, t.data.dtype, math.prod(shape) * t.data.itemsize, kind
        )
        rows.append((t, ids, quantize))
    if not calibration and sum(ids is not None for _, ids, _ in rows) != len(plan) * 4:
        raise ValueError("Missing router, bias or expert weights")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t, ids, quantize in rows:
        data = logical_view(t, calibration)
        if ids is not None:
            data = data[ids]
        if quantize:
            from quant import compress, weights

            print("Q2_0", t.name, flush=True)
            w = weights(moments[t.name + ".in_sum2"], moments[t.name + ".counts"])
            data = compress(data, w[ids])
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()
    tmp.replace(output)


def chunk_count(layers, size):
    """Infer text chunks from 10 routed assignments per input token."""
    totals = {row["assignments"] for row in layers.values()}
    if len(totals) != 1 or size <= 0:
        raise ValueError("Inconsistent assignment counts")
    count, extra = divmod(totals.pop(), 10 * size)
    if extra or count <= 0:
        raise ValueError("Incomplete routing data")
    return count


def main():
    import gguf

    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("imatrix")
    p.add_argument("out", type=Path)
    p.add_argument("--keep", type=int, required=True)
    p.add_argument("--source-experts", type=int, default=512)
    p.add_argument("--method", choices=["energy", "frequency"], default="energy")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--q2", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    im = gguf.GGUFReader(args.imatrix)
    stats = {t.name: matrix(t.data) for t in im.tensors if not t.name.endswith(".stats")}
    layers = plan(stats, args.keep, args.method, source_experts=args.source_experts)
    summary = {
        "source_experts": args.source_experts,
        "keep": args.keep,
        "method": args.method,
        "layers": layers,
        "mean_coverage": float(np.mean([v["coverage"] for v in layers.values()])),
        "mean_energy_share": float(np.mean([v["energy_share"] for v in layers.values()])),
    }
    (args.out / "plan.json").write_text(json.dumps(summary, indent=2) + "\n")
    print({k: v for k, v in summary.items() if k != "layers"}, flush=True)
    if not args.plan_only:
        write_subset(
            im,
            args.out / "imatrix.gguf",
            layers,
            args.keep,
            True,
            source_experts=args.source_experts,
        )
        write_subset(
            gguf.GGUFReader(args.model),
            args.out / "subset.gguf",
            layers,
            args.keep,
            moments=stats if args.q2 else None,
            source_experts=args.source_experts,
        )


if __name__ == "__main__":
    main()
