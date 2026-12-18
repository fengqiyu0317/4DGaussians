"""Check untimed Fig. 3 sequences against independent per-time serial references."""
import torch
import torch.nn.functional as F

from fig3_adapter import Adapter
from fig3_protocol import SCHEMA, groups, parser, write
from fig3_renderer import Renderer
from real_inputs import d_operands, ed_operands, spatial_features
from verify_4dgs import extract_features


def independent_inputs(a, frame):
    t = a.times[frame]
    if a.model == "4dgs":
        x = extract_features(a.weights, a.base[0], t)
        return [x, *a.packed], a.native(x)
    if a.model == "ed3dgs":
        args, fp32 = ed_operands(a.base, a.weights, a.temporal(t), geometry=a.geometry)
    else:
        args, fp32 = d_operands(spatial_features(a.base[0]), a.weights, a.encode_time(t))
    return args, fp32()


def native_pixels(a, outputs, view):
    # Rebuild the activated state separately from the renderer's finish method.
    p, s, r, alpha, sh = a.base[:5]
    if a.geometry:
        xyz, scales, rotations = outputs
        if a.model == "4dgs":
            xyz, scales, rotations = p+xyz, torch.exp(s+scales), F.normalize(r+rotations, dim=1)
        state = xyz, scales, rotations, torch.sigmoid(alpha), sh
    elif a.model == "4dgs":
        dp, ds, dr, da, dc = outputs
        state = (p+dp, torch.exp(s+ds), F.normalize(r+dr, dim=1), torch.sigmoid(alpha+da), sh+dc)
    elif a.model == "ed3dgs":
        state = outputs
    else:
        dp, dr, ds = outputs
        state = (p+dp, torch.exp(s)+ds, F.normalize(r, dim=1)+dr, torch.sigmoid(alpha), sh)
    inputs, _ = a.project(state, view)
    image, _ = a.gs.rasterize_to_pixels(*inputs[:4], a.width, a.height, 16, *inputs[4:6],
                                         backgrounds=inputs[6], packed=False)
    return image[0, ..., :3].permute(2, 0, 1), image[0, ..., 3].unsqueeze(0)


def metrics(actual, expected, exact=False, close=False):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("Reference shape or dtype mismatch")
    delta = actual - expected
    if not torch.isfinite(delta).all().item():
        raise ArithmeticError("Nonfinite output")
    if exact and not torch.equal(actual.contiguous().view(torch.int32),
                                 expected.contiguous().view(torch.int32)):
        raise ArithmeticError(f"Residual mismatch, max abs {delta.abs().max().item()}")
    if close:
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
    return dict(max_abs=delta.abs().max().item(), rmse=delta.square().mean().sqrt().item())


def verify(renderer, arms, indices):
    a = renderer.a
    checks = {}
    for arm in arms:
        rows = []
        verify_tiles = arm == "F" and a.model == "ed3dgs"
        for i, got in enumerate(renderer.sequence(arm, indices, verify_tiles=verify_tiles)):
            frame = indices[i]
            view = a.views[frame] if a.geometry else a.view
            if got.frame != frame or not torch.equal(got.view, view):
                raise ValueError("Unexpected time or view matrix")
            args, fp32 = independent_inputs(a, frame)
            if arm == "A":
                same = fp32
            else:
                same = renderer.solo(arm, args)
            if not (len(got.residuals) == len(same) == len(fp32)):
                raise ValueError("Missing deformation outputs")
            rgb, depth = native_pixels(a, same, view)
            ref_rgb, ref_depth = native_pixels(a, fp32, view) if arm != "A" else (rgb, depth)
            rows.append(dict(frame=frame, rgb=metrics(got.rgb, rgb, close=True),
                             depth=metrics(got.depth, depth, close=True),
                             heads=[metrics(x, y, exact=True) for x, y in zip(got.residuals, same)],
                             vs_fp32=dict(rgb=metrics(got.rgb, ref_rgb),
                                          depth=metrics(got.depth, ref_depth),
                                          heads=[metrics(x, y) for x, y in zip(got.residuals, fp32)])))
        torch.cuda.synchronize()
        checks[arm] = dict(frames=rows, trace=renderer.trace)
        print(f"{arm} verified", renderer.trace["counts"], flush=True)
    return checks


@torch.no_grad()
def main():
    cli = parser(__doc__)
    cli.add_argument("--frames", type=int)
    args = cli.parse_args()
    if args.frames is None:
        args.frames = 20 if args.dataset == "dnerf" else 50
    if not 1 <= args.frames <= (20 if args.dataset == "dnerf" else 300) or args.out.exists():
        cli.error("Use 1..300 frames and a new output path")
    arms = groups(args.model, args.groups)
    renderer = Renderer(Adapter(args), arms, g_profile=args.g_profile, g_precision=args.g_4d_precision)
    checks = verify(renderer, arms, list(range(args.frames)))
    write(args.out, dict(schema=SCHEMA, kind="verification", meta=renderer.a.meta,
                         groups=arms, checks=checks))


if __name__ == "__main__":
    main()
