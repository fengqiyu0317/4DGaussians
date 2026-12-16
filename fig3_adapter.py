"""Raw N3DV and D-NeRF checkpoints, time-only prefixes, state updates and dense gsplat preparation."""
import ast
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from dump_real_pairs import read_cloud
from fig3_protocol import MODELS, sha256
from real_inputs import D_HEADS, E_HEADS, d_operands, ed_operands, linear, spatial_features
from verify_4dgs import pack, reference


class HexPlaneSlot:
    """Static graph buffers belong to one slot. Only the timestamp changes on replay."""
    def __init__(self, xyz, weights, stream):
        self.time = xyz.new_zeros((len(xyz), 1))

        def query():
            lo, hi = weights["grid.aabb"]
            coords = torch.cat([(xyz-lo)*(2.0/(hi-lo))-1.0, self.time], 1)
            levels = []
            for l in range(2):
                product = 1.
                for i, (u, v) in enumerate(itertools.combinations(range(4), 2)):
                    grid = torch.stack((coords[:, u], coords[:, v]), -1)[None, None]
                    plane = weights[f"grid.grids.{l}.{i}"]
                    sample = F.grid_sample(plane, grid, align_corners=True, padding_mode="border")
                    product = product * sample[0, 0:, 0].T
                levels.append(product)
            return torch.cat(levels, 1).contiguous()

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                query()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = query()
        if self.output.shape != (len(xyz), weights["feature_out.0.weight"].shape[1]):
            raise ValueError("Wrong HexPlane feature width")
        stream.synchronize()

    def replay(self, t):
        self.time.fill_(t)
        self.graph.replay()
        return self.output


def dnerf_views(meta, model):
    frames = meta["frames"]
    names = [Path(row["file_path"]).stem for row in frames]
    if names != [f"r_{i:03}" for i in range(20)] or not all(0 <= row["time"] <= 1 for row in frames):
        raise ValueError("Expected all 20 original D-NeRF test cameras in order")
    matrices = []
    for row in frames:
        c2w = np.array(row["transform_matrix"], dtype=np.float64)
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
            raise ValueError("Bad camera matrix")
        # These are the two source readers' distinct Blender conventions.
        if model == "ed3dgs":
            c2w[:3, 1:3] *= -1
        view = np.linalg.inv(c2w)
        if model == "4dgs":
            view[1:3, :3] *= -1
            view[:3, 3] *= -1
        matrices.append(view)
    return torch.tensor(np.stack(matrices), dtype=torch.float32), [r["time"] for r in frames]


def pack_geometry(w):
    # The FP32 input is 64-wide. Only internal v8 MMA dimensions are padded.
    trunk = w["feature_out.0.weight"]
    if tuple(trunk.shape) != (64, 64):
        raise ValueError("Expected a 64 x 64 D-NeRF backbone")
    first = trunk.new_zeros((5, 128, 128), dtype=torch.float16)
    bias = trunk.new_zeros((5, 128))
    tail = trunk.new_zeros((112, 128), dtype=torch.float16)
    last = trunk.new_zeros(59)
    for i, k in enumerate(E_HEADS[:3]):
        first[i, :64, :64] = w[k+".1.weight"]
        bias[i, :64] = w[k+".1.bias"]
        b = w[k+".3.bias"]
        tail[16*i:16*i+len(b), :64] = w[k+".3.weight"]
        last[3*i:3*i+len(b)] = b
    return [F.pad(trunk.T, (0,64)).contiguous(), F.pad(w["feature_out.0.bias"], (0,64)),
            first, bias, tail, last]


class Adapter:
    def __init__(self, args):
        if torch.is_grad_enabled():
            raise RuntimeError("Inference only")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if args.prebuilt_gsplat:
            import gsplat_cuda
            sys.modules["gsplat.csrc"] = gsplat_cuda
        import gsplat
        from gsplat.cuda import _wrapper
        if gsplat.__version__ != "1.5.3" or torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("Expected gsplat 1.5.3 with TF32 disabled")
        self.gs = _wrapper
        self.model = args.model
        prefix, iteration, n, self.variant = MODELS[self.model]
        self.geometry = args.dataset == "dnerf"
        if self.geometry:
            if self.model == "d3dgs" or (self.model == "4dgs" and args.groups != "G"):
                raise ValueError("D-NeRF supports E-D3DGS and group G for 4DGS")
            iteration = 20000 if self.model == "4dgs" else 30000
        if self.geometry or args.scene != "flame_steak":
            if not args.gaussians or args.gaussians < 1:
                raise ValueError("Specify the expected number of Gaussians")
            n = args.gaussians
        self.iteration = iteration
        c = json.loads(args.camera.read_text())
        if self.geometry:
            camera = "test"
            self.width, self.height = w, h = 800, 800
            views, self.times = dnerf_views(c, self.model)
            self.views = tuple(views.cuda().split(1))
            self.view_cpu, self.view = views[:1], self.views[0]
            fx = fy = w/(2*math.tan(c["camera_angle_x"]/2))
        else:
            denom = 299 if self.model == "d3dgs" else 300
            if (c["scene"], c["camera"], c["model"], c["width"], c["height"]) != (
                    args.scene, "cam00", prefix, 1352, 1014) or c["times"] != [i/denom for i in range(300)]:
                raise ValueError("Wrong scene, model, resolution, camera or time sequence")
            camera = c["camera"]
            self.times = c["times"]
            self.width, self.height = w, h = c["width"], c["height"]
            rt = torch.eye(4)
            rt[:3, :3] = torch.tensor(c["R"]).T
            rt[:3, 3] = torch.tensor(c["T"])
            self.view_cpu = rt[None]
            self.view = self.view_cpu.cuda()
            fx = w/(2*math.tan(c["FoVx"]/2))
            fy = h/(2*math.tan(c["FoVy"]/2))
        self.K = self.view.new_tensor([[[fx, 0, w/2], [0, fy, h/2], [0, 0, 1]]])
        cfg_file = args.checkpoint / "cfg_args"
        expr = ast.parse(cfg_file.read_text().strip(), mode="eval").body
        self.cfg = cfg = SimpleNamespace(**{kw.arg: ast.literal_eval(kw.value) for kw in expr.keywords})
        self.bg = self.view.new_tensor([[float(cfg.white_background)]*3+[0.]])
        it = f"iteration_{iteration}"
        cloud = args.checkpoint / "point_cloud" / it / "point_cloud.ply"
        weights = (args.checkpoint / "deform" / it / "deform.pth" if self.model == "d3dgs"
                   else cloud.with_name("deformation.pth"))
        self.base = read_cloud(cloud, self.model)
        if cfg.sh_degree != 3 or len(self.base[0]) != n:
            raise ValueError("Unexpected cloud size or SH degree")
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.weights = {k: v.cuda() for k, v in state.items()}
        self.meta = dict(model=self.model, dataset=args.dataset, scene=args.scene, camera=camera, width=w,
                         active_heads=3 if self.geometry or self.model=="d3dgs" else 5,
                         height=h, gaussians=n, iteration=iteration, tf32=False, gsplat=gsplat.__version__,
                         device=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=torch.__version__,
                         checkpoint=str(args.checkpoint.resolve()), deform=self.variant,
                         sha256={k: sha256(p) for k, p in (("cloud", cloud), ("config", cfg_file),
                                 ("weights", weights), ("camera", args.camera))},
                         commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                 cwd=Path(__file__).resolve().parent, text=True).strip())
        if self.model == "4dgs":
            if any(getattr(cfg, k) for k in ("no_dx", "no_grid", "no_ds", "no_dr",
                       "apply_rotation", "empty_voxel", "static_mlp", "grid_pe")) or (
                           cfg.no_do, cfg.no_dshs) != (self.geometry, self.geometry):
                raise ValueError("Unsupported 4DGS mask, head or rotation option")
            self.weights = {k.split(".", 1)[1]: v for k, v in self.weights.items()
                            if k.startswith("deformation_net.")}
            self.packed = pack_geometry(self.weights) if self.geometry else pack(self.weights)
            stream = torch.cuda.Stream()
            self.slots = [HexPlaneSlot(self.base[0], self.weights, stream) for _ in range(2)]
            self.meta["prefix"] = "standalone two-slot HexPlane graph"
        elif self.model == "ed3dgs":
            if (cfg.defor_depth != (0 if self.geometry else 1) or
                    (cfg.no_do, cfg.no_dc) != (self.geometry, self.geometry) or
                    any(getattr(cfg, k) for k in ("no_coarse_deform","no_fine_deform","no_ds","no_dr")) or
                    iteration < max(cfg.c2f_temporal_iter, cfg.deform_from_iter+1000)):
                raise ValueError("Unexpected E-D3DGS training stage or geometry mask")
            offsets = self.weights["offsets"]
            self.offset = offsets.masked_select(offsets.ne(0)).mean().nan_to_num()
            self.axis = torch.arange(256, device="cuda", dtype=torch.float32)/255
            self.packed = ed_operands(self.base, self.weights, self.temporal(self.times[0]))[0]
            self.time_w = [self.weights[f"feature_out_{s}.0.weight"][:, :256].contiguous()
                           for s in "cf"]
            self.meta["prefix"] = "coarse/fine temporal interpolation"
        else:
            if cfg.is_blender or cfg.is_6dof:
                raise ValueError("Expected non-Blender non-6DoF")
            self.packed = d_operands(spatial_features(self.base[0][:1]), self.weights,
                                     self.encode_time(self.times[0]))[0][1:]
            self.meta["prefix"] = "63+21 positional encoding"
        torch.cuda.synchronize()

    def temporal(self, t):
        table = self.weights["weight"][None, None]
        coords = torch.stack([self.axis, (self.offset+t).expand_as(self.axis)], -1)
        grid = ((coords - .5)*2)[None, None]
        fine = self.cfg.max_embeddings
        sizes = (self.cfg.min_embeddings if self.cfg.use_coarse_temporal_embedding else fine, fine)
        return torch.stack([F.grid_sample(F.interpolate(table, (size, 256), mode="bilinear",
                            align_corners=True), grid, padding_mode="reflection",
                            align_corners=True).flatten() for size in sizes])

    def encode_time(self, t):
        time = self.base[0].new_full((1, 1), t)
        features = [time]
        for i in range(10):
            value = time * (2**i)
            features.extend((value.sin(), value.cos()))
        return torch.cat(features, 1)

    def prefix(self, frame, slot, native):
        t = self.times[frame]
        if self.model == "4dgs":
            x = self.slots[slot].replay(t)
            return "hexplane.graph", x if native else [x, *self.packed]
        if self.model == "ed3dgs":
            x = self.temporal(t)
            if native:
                return "temporal", x
            bias = torch.stack([F.linear(v, w, self.weights[f"feature_out_{s}.0.bias"])
                                for v, w, s in zip(x, self.time_w, "cf")])
            return "temporal", [*self.packed[:8], bias, *self.packed[9:]]
        xyz = self.base[0]
        x = torch.cat((spatial_features(xyz), self.encode_time(t).expand(len(xyz), -1)), 1)
        return "encoding", x if native else [F.pad(x.half(), (0, 12)), *self.packed]

    def native(self, x):
        w = self.weights
        if self.model == "4dgs":
            return reference(x, w, geometry=self.geometry)
        if self.model == "ed3dgs":
            state = list(self.base[:5])
            emb = self.base[5]
            for s, t in zip("cf", x):
                h = linear(torch.cat([t.expand(len(emb), -1), emb], 1), w, f"feature_out_{s}.0")
                for j, k in enumerate(E_HEADS[:3] if self.geometry else E_HEADS):
                    mid = linear(h.relu(), w, f"{k}_{s}.1")
                    state[j] = state[j] + linear(mid.relu(), w, f"{k}_{s}.3")
            active = (state[0], state[1].exp(), F.normalize(state[2], dim=-1))
            return active if self.geometry else (*active, state[3].sigmoid(), state[4])
        h = x
        for i in range(8):
            h = linear(h, w, f"linear.{i}").relu()
            if i == 4:
                h = torch.cat((x, h), 1)
        return tuple(linear(h, w, k) for k in D_HEADS)

    def finish(self, out):
        p, s, q, a, sh = self.base[:5]
        if self.model == "ed3dgs":
            return (*out, a.sigmoid(), sh) if self.geometry else tuple(out)
        if self.geometry:
            dp, ds, dq = out
            return p+dp, (s+ds).exp(), F.normalize(q+dq, dim=-1), a.sigmoid(), sh
        if self.model == "d3dgs":
            dp, dq, ds = out
            return p+dp, s.exp()+ds, F.normalize(q, dim=-1)+dq, a.sigmoid(), sh
        dp, ds, dq, da, dc = out
        return p+dp, (s+ds).exp(), F.normalize(q+dq, dim=-1), (a+da).sigmoid(), sh+dc

    def project(self, state, view):
        xyz, scales, quats, opacity, sh = state
        w, h = self.width, self.height
        opacity = opacity.flatten().contiguous()
        radii, means, depths, conics, _ = self.gs.fully_fused_projection(
            xyz, None, quats, scales, view, self.K, w, h, near_plane=.2,
            far_plane=1e10, eps2d=.3, packed=False, radius_clip=0, opacities=opacity)
        # For a rigid camera, center = -R^T t. Avoid a host sync from torch.inverse.
        center = -(view[:, :3, :3].transpose(1, 2) @ view[:, :3, 3:])
        dirs = xyz[None] - center.transpose(1, 2)
        rgb = self.gs.spherical_harmonics(3, dirs, sh.reshape(1, -1, 16, 3),
                                         masks=(radii > 0).all(dim=-1))
        colors = torch.cat(((rgb+.5).clamp_min(0), depths[..., None]), -1)
        tw, th = (w+15)//16, (h+15)//16
        _, hits, ids = self.gs.isect_tiles(means, radii, depths, 16, tw, th, packed=False)
        offsets = self.gs.isect_offset_encode(hits, 1, tw, th).reshape(1, th, tw)
        return [means, conics, colors, opacity[None], offsets, ids, self.bg], view
