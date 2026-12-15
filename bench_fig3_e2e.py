"""Verified Fig. 3 end-to-end throughput, one synchronized wall interval per 50 frames."""
import time
import torch

from fig3_adapter import Adapter
from fig3_protocol import SCHEMA, groups, order, parser, validate_trace, write
from fig3_renderer import Renderer
from verify_fig3_e2e import verify


@torch.no_grad()
def main():
    cli = parser(__doc__)
    cli.add_argument("--warmup", type=int, default=1, help="Complete untimed sequences per group")
    args = cli.parse_args()
    if args.warmup < 1 or args.out.exists():
        cli.error("Use a positive warmup count and a new output path")
    arms = groups(args.model, args.groups)
    indices = list(range(50))
    renderer = Renderer(Adapter(args), arms, g_profile=args.g_profile, g_precision=args.g_4d_precision)
    checks = verify(renderer, arms, indices)
    for _ in range(args.warmup):
        for arm in arms:
            for image in renderer.sequence(arm, indices):
                pass
            del image
    rounds = []
    for r in range(6):
        trials = []
        for arm in order(arms, r):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            for image in renderer.sequence(arm, indices, check=False):
                pass
            torch.cuda.synchronize()
            elapsed = time.perf_counter_ns() - start
            del image
            renderer.trace["counts"] = validate_trace(args.model, arm, indices, renderer.trace)
            trials.append(dict(arm=arm, total_ns=elapsed, trace=renderer.trace))
        rounds.append(trials)
        print(f"Round {r+1} complete", flush=True)
    write(args.out, dict(schema=SCHEMA, kind="throughput", meta=renderer.a.meta, groups=arms,
                         checks=checks, warmup=args.warmup, rounds=rounds,
                         clock="perf_counter_ns + device sync at both boundaries"))


if __name__ == "__main__":
    main()
