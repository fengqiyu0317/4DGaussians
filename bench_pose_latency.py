"""Pose correctness, or explicit software latency capture with optional optical display."""
import hashlib
import math
import random
import time
import uuid

import torch

from fig3_adapter import Adapter
from fig3_protocol import SCHEMA, sequence_length, groups, parser, write
from fig3_renderer import Renderer
from verify_fig3_e2e import metrics


def digest(view):
    return hashlib.sha256(view.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def trajectory(base, count, seed, shift):
    """Generate one CPU sequence shared by all groups. Pose IDs come from matrix contents."""
    rng = random.Random(seed)
    poses = []
    for i in range(count):
        view = base.clone()
        view[0, 0, 3] += (-1 if i % 2 else 1)*rng.uniform(shift/2, shift)
        view[0, 1, 3] += rng.uniform(-shift/2, shift/2)
        poses.append(view.pin_memory())
    mapping = {digest(m): i+1 for i, m in enumerate(poses)}
    if len(mapping) != count or not all(torch.isfinite(p).all().item() for p in poses):
        raise ValueError("Pose sequence contains duplicate or non-finite matrices")
    return poses, mapping


def reference_check(renderer, arm, indices, poses, mapping, rows, outputs, *, audit=False):
    # The serial reference receives the intended CPU view. Read
    # back each tested view from the projection call, never from its request ID.
    def expected(i):
        return poses[i].cuda(non_blocking=True)

    reference = renderer.pose_reference(arm, indices, expected)
    for i, ref in enumerate(reference):
        frame, rgb, depth, used = outputs[i]
        key = digest(used)
        actual_id = mapping.get(key)
        if frame != indices[i] or actual_id != i+1 or digest(ref.view) != key:
            raise ValueError(f"{arm} sample {i+1}: stale or unknown view/time, actual={actual_id}")
        rows[i].update(actual_id=actual_id, actual_view_sha256=key,
                       rgb=metrics(rgb, ref.rgb, exact=not audit),
                       depth=metrics(depth, ref.depth, exact=not audit))
        if audit:
            rows[i]["v8_exact"] = exact_image(rgb, depth, ref)
    if audit:
        # Retain failures and timings for diagnosis. The standard summarizer
        # still rejects mismatches. No additional work occurs during capture.
        if arm != "G":
            raise ValueError("Dual-reference audit requires G")
        for i, ref in enumerate(renderer.pose_reference(arm, indices, expected, native_pixels=True)):
            frame, rgb, depth, used = outputs[i]
            if frame != ref.frame or not torch.equal(used, ref.view):
                raise ValueError("Native reference used a different view or time")
            rows[i]["native"] = dict(rgb=metrics(rgb, ref.rgb), depth=metrics(depth, ref.depth),
                                     exact=exact_image(rgb, depth, ref))
        if not all("native" in row for row in rows):
            raise ValueError("Incomplete reference audit")
    if len(outputs) != len(indices) or any("actual_id" not in row for row in rows):
        raise ValueError("Incomplete pose sequence")


def exact_image(rgb, depth, ref):
    return all(torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
               for a, b in ((rgb, ref.rgb), (depth, ref.depth)))


def fixed_check(renderer, arm, poses, mapping):
    # Freeze time and alternate two views. An accidentally constant renderer
    # could pass a serial comparison, so require detectable image separation.
    indices = [0, 0, 0]
    which = [0, 1, 0]
    frames = list(renderer.sequence(arm, indices, lambda i: poses[which[i]].cuda()))
    trace = renderer.trace
    serial = renderer.pose_reference(arm, indices, lambda i: poses[which[i]].cuda())
    for i, ref in enumerate(serial):
        out = frames[i]
        if mapping.get(digest(out.view)) != which[i]+1 or out.frame != 0:
            raise ValueError("One-frame lag or stale pose")
        metrics(out.rgb, ref.rgb, exact=True)
        metrics(out.depth, ref.depth, exact=True)
    gap = (frames[0].rgb-frames[1].rgb).abs().max().item()
    if gap <= 1e-4:
        raise ValueError("The two views cannot be distinguished")
    metrics(frames[0].rgb, frames[2].rgb, exact=True)
    return dict(views=[1, 2, 1], max_rgb_gap=gap, trace=trace)


class Display:
    """OpenCV adapter for a real screen. Return time is never an optical measurement."""
    def __init__(self, adapter):
        import cv2
        import numpy as np
        self.cv = cv2
        self.name = "Fig3 optical target"
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        self.blank = np.zeros((adapter.height, adapter.width, 3), dtype=np.uint8)

    def reset(self):
        self.cv.imshow(self.name, self.blank)
        self.cv.waitKey(250)

    def show(self, rgb, level):
        bgr = (rgb.flip(0).permute(1, 2, 0).clamp(0, 1)*255).byte().contiguous().cpu().numpy()
        bgr[:96, :96] = 255*level
        submit = time.perf_counter_ns()
        self.cv.imshow(self.name, bgr)
        if self.cv.waitKey(1) == 27:
            raise RuntimeError("Display cancelled")
        return submit

    def close(self):
        self.cv.destroyWindow(self.name)


def capture(renderer, arm, indices, poses, mapping, display, period_ns, check_only, *, audit=False):
    entries, outputs = [], []
    if display:
        display.reset()
    torch.cuda.synchronize()

    def inject(i):
        # One outstanding pose. Do not upload the next view during deformation.
        if not check_only and entries:
            target = entries[-1]["injected_ns"] + period_ns
            wait = target-time.perf_counter_ns()
            if wait > 0:
                time.sleep(wait/1e9)
        row = dict(expected_id=i+1, frame=indices[i], level=1-i%2)
        entries.append(row)
        if not check_only:
            row["injected_ns"] = time.perf_counter_ns()
        return poses[i].cuda(non_blocking=True)

    for i, out in enumerate(renderer.sequence(arm, indices, inject)):
        out.ready.synchronize()
        if not check_only:
            entries[i]["ready_ns"] = time.perf_counter_ns()
            if display:
                entries[i]["submit_ns"] = display.show(out.rgb, entries[i]["level"])
        # Retain just the images and views for untimed checking after this arm.
        outputs.append((out.frame, out.rgb, out.depth, out.view))
    trace = renderer.trace
    reference_check(renderer, arm, indices, poses, mapping, entries, outputs, audit=audit)
    return dict(samples=entries, trace=trace)


@torch.no_grad()
def main():
    cli = parser(__doc__)
    cli.add_argument("--check-only", action="store_true",
                     help="No latency samples. Check A/B/A at fixed time and a short moving sequence.")
    cli.add_argument("--samples", type=int, help="Default 300 per group, or 3 with --check-only")
    cli.add_argument("--period-ms", type=float, default=33.333, help="Minimum injection interval")
    cli.add_argument("--seed", type=int, default=731)
    cli.add_argument("--shift", type=float, default=.04, help="Max extrinsic translation perturbation")
    cli.add_argument("--display", action="store_true", help="Full-screen output with optical marker")
    args = cli.parse_args()
    count = args.samples if args.samples is not None else (3 if args.check_only else 300)
    if (not 2 <= count <= 300 or args.out.exists() or args.display and args.check_only or
            not all(math.isfinite(x) and x > 0 for x in (args.shift, args.period_ms))):
        cli.error("Use 2..300 samples, positive period and shift, new output, display only for capture")
    arms = groups(args.model, args.groups, pose=True)
    a = Adapter(args)
    loaded = arms if arms == "G" else "".join(dict.fromkeys("C"+arms))
    renderer = Renderer(a, loaded, g_profile=args.g_profile, g_precision=args.g_4d_precision)
    poses, mapping = trajectory(a.view_cpu, count, args.seed, args.shift)
    indices = [i % sequence_length(a.meta) for i in range(count)]
    run = dict(schema=SCHEMA, kind="pose_check" if args.check_only else "pose",
               run_id=uuid.uuid4().hex, meta=a.meta, groups=arms, period_ms=args.period_ms,
               queue_depth=1, display=args.display, seed=args.seed, shift=args.shift,
               views=[dict(id=i+1, matrix=p.tolist(), sha256=digest(p)) for i,p in enumerate(poses)],
               clock="perf_counter_ns", sync="CUDA Event.synchronize after RGB+D", trials={})
    print("Run", run["run_id"], "clock", run["clock"], flush=True)
    display = Display(a) if args.display else None
    try:
        for arm in arms:
            fixed = fixed_check(renderer, arm, poses, mapping)
            print("Starting", arm, "samples", count, flush=True)
            result = capture(renderer, arm, indices, poses, mapping, display,
                             round(args.period_ms*1e6), args.check_only)
            run["trials"][arm] = dict(fixed=fixed, **result)
            print(arm, "pose verification passed", len(result["samples"]), flush=True)
    finally:
        if display:
            display.close()
    write(args.out, run)


if __name__ == "__main__":
    main()
