"""Real E-D3DGS and non-Blender Deformable 3DGS operands for prepared frame pairs."""
import hashlib

import torch
from torch.nn import functional as F

SCHEMA = "gsplat_ca_bench_real_v1"
E_HEADS = ("pos_deform", "scales_deform", "rotations_deform", "opacity_deform", "rgb_deform")
D_HEADS = ("gaussian_warp", "gaussian_rotation", "gaussian_scaling")


def tensor_hash(tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(str((tuple(x.shape), str(x.dtype))).encode())
        h.update(memoryview(x.detach().contiguous().cpu().numpy()).cast("B"))
    return h.hexdigest()


def linear(x, weights, key):
    return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])


def ed_operands(base, weights, temporal, *, geometry=False):
    xyz, scale, rot, opacity, sh, emb = base
    n = len(xyz)
    # Hooks in the source network capture the actual vectors after offset and interpolation.
    def reference():
        state = [xyz, scale, rot, opacity, sh]
        for suffix, t in zip(("_c", "_f"), temporal):
            x = torch.cat([t.expand(n, -1), emb], dim=1)
            hidden = linear(x, weights, "feature_out" + suffix + ".0")
            for i, head in enumerate(E_HEADS[:3] if geometry else E_HEADS):
                prefix = head + suffix
                h = linear(F.relu(hidden), weights, prefix + ".1")
                state[i] = state[i] + linear(F.relu(h), weights, prefix + ".3")
        active = (state[0], state[1].exp(), F.normalize(state[2], dim=-1))
        return active if geometry else (*active, state[3].sigmoid(), state[4])

    def branches(key):
        return torch.stack([weights[key.format(s)] for s in ("_c", "_f")])

    trunk = branches("feature_out{}.0.weight")
    wg = trunk[:, :, 256:].contiguous()
    frame_bias = torch.stack([F.linear(t, w[:, :256].contiguous(), b) for t, w, b in
                              zip(temporal, trunk, branches("feature_out{}.0.bias"))])
    first = torch.stack([branches(h + "{}.1.weight") for h in E_HEADS], dim=1)
    bias = torch.stack([branches(h + "{}.1.bias") for h in E_HEADS], dim=1)
    tail = first.new_zeros((2, 112, 128), dtype=torch.float16)
    for i, head in enumerate(E_HEADS):
        w = branches(head + "{}.3.weight")
        tail[:, i * 16:i * 16 + w.size(1)] = w
    tail_b = torch.cat([branches(h + "{}.3.bias") for h in E_HEADS], dim=1)
    args = [*base, wg.transpose(1, 2).contiguous(), wg.half(), frame_bias,
            first.half(), bias, tail, tail_b]
    return args, reference


def spatial_features(xyz):
    features = [xyz]
    for i in range(10):
        v = xyz * float(2 ** i)
        features.extend((v.sin(), v.cos()))
    return torch.cat(features, dim=1)


def d_operands(spatial, weights, time_features):
    features = torch.cat([spatial, time_features.expand(len(spatial), -1)], dim=1)
    dim = features.size(1)
    if dim != 84 or weights["linear.5.weight"].shape != (256, 340):
        raise ValueError("Expected a non-Blender 63+21 network with a skip after layer 4")

    def reference():
        h = features
        for i in range(8):
            h = F.relu(linear(h, weights, f"linear.{i}"))
            if i == 4:
                h = torch.cat([features, h], dim=1)
        return tuple(linear(h, weights, key) for key in D_HEADS)

    # Existing WMMA ABI is [features padded to 96 | optional 256 hidden].
    # Insert padding *between* the skip's two parts, never after the hidden vector.
    packed = []
    bias = []
    for i in range(8):
        w = weights[f"linear.{i}.weight"]
        if i in (0, 5):
            w = torch.cat([F.pad(w[:, :dim], (0, 96 - dim)), w[:, dim:]], dim=1)
        packed.append(w.flatten())
        bias.append(weights[f"linear.{i}.bias"])
    head = torch.cat([weights[k + ".weight"] for k in D_HEADS])
    packed.append(F.pad(head, (0, 0, 0, 6)).flatten())
    bias.extend(weights[k + ".bias"] for k in D_HEADS)
    return [F.pad(features.half(), (0, 96 - dim)), torch.cat(packed).half(), torch.cat(bias)], reference
