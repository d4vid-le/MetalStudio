#!/usr/bin/env python3
"""Capture golden fixtures from Apple's reference MLX pipeline (dev-only tool).

Runs inside the reference checkout's pixi environment:

    cd .reference/ml-flito
    pixi run --as-is -e infer python ../../tools/capture_fixtures.py \
        --checkpoint /Users/dblab/Development/hub/apple-flito/flito_1step.ckpt \
        --out ../../Fixtures/golden_1step

The output directory holds `.safetensors` files (loadable by MLX Swift's
`loadArrays(url:)`) plus a `manifest.json` describing shapes, dtypes and the
sampling recipe. These are the numerical oracle for the Swift port.

License: this tool only orchestrates Apple's research code; the weights and
anything derived from them are research-use-only (Apple ML Research Model
License).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REF = os.path.join(REPO_ROOT, ".reference", "ml-flito")


def make_test_image(path: str):
    """Deterministic 640x480 RGBA image: transparent bg, shaded orange sphere + blue box."""
    from PIL import Image, ImageDraw

    w, h = 640, 480
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    cx, cy, r = 250.0, 240.0, 150.0
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inside = d2 < r * r
    nz = np.sqrt(np.clip(1.0 - d2 / (r * r), 0.0, 1.0))
    lx, ly, lz = -0.5, -0.6, 0.62
    lam = np.clip(((xx - cx) / r) * lx + ((yy - cy) / r) * ly + nz * lz, 0.0, 1.0)
    rgba[..., 0] = np.where(inside, (255 * (0.25 + 0.75 * lam)).astype(np.uint8), 0)
    rgba[..., 1] = np.where(inside, (255 * (0.12 + 0.55 * lam)).astype(np.uint8), 0)
    rgba[..., 2] = np.where(inside, (255 * (0.05 + 0.25 * lam)).astype(np.uint8), 0)
    rgba[..., 3] = np.where(inside, 255, 0).astype(np.uint8)
    img = Image.fromarray(rgba, mode="RGBA")
    draw = ImageDraw.Draw(img)
    draw.rectangle([400, 180, 560, 340], fill=(40, 90, 210, 255))
    draw.rectangle([400, 180, 560, 210], fill=(80, 140, 240, 255))
    img.save(path)
    return img


def mx_to_np(a):
    import mlx.core as mx

    mx.eval(a)
    return np.array(a.astype(mx.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=DEFAULT_REF, help="path to the ml-flito checkout")
    ap.add_argument("--checkpoint", required=True, help="path to a .ckpt (local)")
    ap.add_argument("--out", required=True, help="output fixture directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input-image", default=None, help="optional RGBA png (default: synthetic)")
    args = ap.parse_args()

    ref = os.path.abspath(args.reference)
    os.chdir(ref)
    sys.path.insert(0, os.path.join(ref, "demos", "flito"))

    import mlx.core as mx
    import mlx.utils as mlx_utils
    from mlx import nn as mxnn  # noqa: F401

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    import fastapi_flito_demo as demo  # noqa: E402

    # ---- 1. Input image + preprocessing -------------------------------------
    if args.input_image:
        from PIL import Image

        img = Image.open(args.input_image).convert("RGBA")
    else:
        img = make_test_image(os.path.join(out_dir, "input_rgba.png"))
    pre = demo.preprocess_image(img, crop=True, remove_bg=True, img_resolution=518)
    cond_rgba = pre["rgba"].float()  # (518, 518, 4) straight RGBA in [0, 1]
    assert tuple(cond_rgba.shape) == (518, 518, 4), cond_rgba.shape

    manifest = {"checkpoint": os.path.basename(args.checkpoint), "seed": args.seed, "stages": {}}
    mx.save_safetensors(
        os.path.join(out_dir, "cond_rgba.safetensors"),
        {"cond_rgba": mx.array(cond_rgba.numpy())},
    )
    manifest["stages"]["cond_rgba"] = {"shape": [1, 1, 518, 518, 4], "note": "straight RGBA [0,1]"}

    # ---- 2. Load the reference model ----------------------------------------
    t0 = time.time()
    slot = demo.load_model_slot(
        model_id="a",
        checkpoint_url=os.path.abspath(args.checkpoint),
        device=torch.device("mps"),
        gs_decoder_backend_arg="auto",
        dino_backend_arg="auto",
        compile_model=False,
    )
    print(f"[capture] model loaded in {time.time() - t0:.1f}s")
    m = slot.model
    st = slot.st_model
    recipe = slot.sampling_recipe
    manifest["recipe"] = recipe
    manifest["defaults"] = dict(
        inference_mode=slot.default_inference_mode,
        sampling_steps=slot.default_sampling_steps,
        ode_sampling_method=slot.default_ode_sampling_method,
        cfg_scale=slot.default_cfg_scale,
        cond_px=slot.cond_px,
    )
    print("[capture] recipe", recipe)

    cond_in = cond_rgba.unsqueeze(0).unsqueeze(0)  # (1,1,518,518,4)

    # ---- 3. Image conditioning (SpatialDinov2, MLX, fp32) -------------------
    t0 = time.time()
    with torch.no_grad():
        cond_tokens = m.inference_get_image_conditioning_mlx(
            straight_rgb=cond_in[..., :3],
            alpha=cond_in[..., 3:4],
            mlx_compute_dtype="float32",
            use_ema=recipe.get("use_ema", True),
        )
        mx.eval(cond_tokens)
    print(f"[capture] cond_tokens {cond_tokens.shape} {cond_tokens.dtype} in {time.time() - t0:.2f}s")
    mx.save_safetensors(os.path.join(out_dir, "cond_tokens.safetensors"), {"cond_tokens": cond_tokens})
    manifest["stages"]["cond_tokens"] = {"shape": list(cond_tokens.shape), "dtype": "float32"}

    # ---- 4. Sampling ---------------------------------------------------------
    # Deterministic noise: seed right before the call; the first normal draw inside
    # inference_sample_latent_*_mlx is x0 = normal((1, num_latent, dim_latent)).
    engine = recipe["engine"]
    steps = recipe["steps"]
    cfg_scale = recipe["cfg_scale"]
    use_ema = recipe.get("use_ema", True)
    num_latent, dim_latent = m.num_latent, m.dim_latent

    # Warm-build the MLX model first: nn.Linear weight init consumes the global MLX RNG stream.
    # Building before seeding makes the in-function x0 draw identical to the saved x0 below.
    _ = m._get_or_build_mlx_model(
        use_ema=use_ema, mlx_compute_dtype="float16", compile_mode="none",
        ode_method=None, use_cfg=(engine != "imf" and cfg_scale > 1.0),
    )
    mx.random.seed(args.seed)
    x0 = mx.random.normal((1, num_latent, dim_latent))
    mx.eval(x0)
    # Re-seed so the in-function draw produces the same x0.
    mx.random.seed(args.seed)

    t0 = time.time()
    with torch.no_grad():
        if engine == "imf":
            out_dict = m.inference_sample_latent_imf_mlx(
                cond_rgba=cond_in,
                ode_num_steps=steps,
                use_ema=use_ema,
                mlx_compute_dtype="float16",
                use_mlx_dino=True,
            )
        else:
            out_dict = m.inference_sample_latent_mlx(
                cond_rgba=cond_in,
                ode_sampling_method=recipe["method"],
                ode_num_steps=steps,
                cfg_scale=cfg_scale,
                use_ema=use_ema,
                mlx_compute_dtype="float16",
                compile_mode="none",
                use_mlx_dino=True,
            )
    print(f"[capture] sampling ({engine}, {steps} steps, cfg {cfg_scale}) in {time.time() - t0:.2f}s")
    unnorm = out_dict["unnormalized_latent"].float()
    latent_coord = out_dict.get("latent_coord", None)

    # Recompute the DiT forward at the first step for a forward-pass golden.
    t0 = time.time()
    mlx_model = m._get_or_build_mlx_model(
        use_ema=use_ema, mlx_compute_dtype="float16", compile_mode="none",
        ode_method=None, use_cfg=(engine != "imf" and cfg_scale > 1.0),
    )
    ts = mx.linspace(m.t_eps, 1.0, steps + 1)
    cond16 = cond_tokens.astype(mx.float16)
    x16 = x0.astype(mx.float16)
    if engine == "imf":
        b = 1
        outs = mlx_model(
            tokens=x16,
            t_start=mx.broadcast_to(ts[0], (b,)).astype(mx.float16),
            t_end=mx.broadcast_to(ts[1], (b,)).astype(mx.float16),
            cfg_scale=mx.full((b,), float(cfg_scale)),
            cfg_start_time=mx.full((b,), 0.0),
            cfg_end_time=mx.full((b,), 1.0),
            cond=cond16,
            cond_drop_mask=None,
            modality_idxs=[0],
        )
        velocity = outs[0].astype(mx.float32)
    else:
        use_cfg = cfg_scale > 1.0
        if use_cfg:
            xx = mx.concatenate([x0, x0], axis=0).astype(mx.float16)
            cc = mx.concatenate([cond16, cond16], axis=0)
            drop = mx.concatenate([mx.zeros((1,), dtype=mx.bool_), mx.ones((1,), dtype=mx.bool_)])
        else:
            xx, cc, drop = x16, cond16, None
        t0_arr = mx.broadcast_to(ts[0], (xx.shape[0],)).astype(mx.float16)
        if use_cfg:
            velocity = mlx_model.forward_with_cfg(
                tokens=xx, t=t0_arr, cond=cc, cfg_scale=cfg_scale, cond_drop_ids=drop
            ).astype(mx.float32)[:1]
        else:
            velocity = mlx_model(tokens=xx, t=t0_arr, cond=cc, cond_drop_ids=None).astype(mx.float32)
    mx.eval(velocity)
    print(f"[capture] DiT forward in {time.time() - t0:.2f}s, velocity {velocity.shape}")

    # Unnormalization parameters
    std = float(getattr(m, "latent_std", 1.0))
    mean = float(getattr(m, "latent_mean", 0.0))

    mx.save_safetensors(
        os.path.join(out_dir, "sampling.safetensors"),
        {
            "x0": x0,
            "velocity_step0": velocity,
            "unnormalized_latent": mx.array(unnorm.cpu().numpy()),
        },
    )
    manifest["stages"]["sampling"] = dict(
        engine=engine, steps=steps, cfg_scale=cfg_scale, use_ema=use_ema,
        method=recipe.get("method"), t_eps=float(m.t_eps),
        x0_shape=list(x0.shape), velocity_shape=list(velocity.shape),
        unnormalized_latent_shape=list(unnorm.shape),
        latent_std=std, latent_mean=mean,
        has_latent_coord=latent_coord is not None,
    )

    # ---- 5. Voxel decoder -> occupancy grid -> init coords ------------------
    t0 = time.time()
    with torch.no_grad():
        vdict = st.estimate_occ_grid(latent_token=unnorm, return_occ_grid=True, occ_grid_no_grad=True)
    occ_logit = vdict["est_occ_grid_logit"].float()
    occ_grid = vdict["est_occ_grid"].float()
    print(f"[capture] voxel decoder in {time.time() - t0:.2f}s, occ_logit {tuple(occ_logit.shape)}")

    t0 = time.time()
    with torch.no_grad():
        icd = st.inference_init_coords_for_decoder(fpoint_latent=unnorm, init_coord_src=recipe.get("init_coord_src", "voxel_decoder"))
    init_coord = icd["init_coord"]
    print(f"[capture] init coords in {time.time() - t0:.2f}s, n={tuple(init_coord.coord.shape)} seq_lens={init_coord.seq_lens.tolist()}")

    mx.save_safetensors(
        os.path.join(out_dir, "voxel_decoder.safetensors"),
        {
            "occ_logit": mx.array(occ_logit.cpu().numpy()),
            "occ_grid": mx.array(occ_grid.cpu().numpy()),
            "init_coord": mx.array(init_coord.coord.float().cpu().numpy()),
            "seq_lens": mx.array(init_coord.seq_lens.float().cpu().numpy()),
        },
    )
    manifest["stages"]["voxel_decoder"] = dict(
        occ_logit_shape=list(occ_logit.shape),
        init_coord_shape=list(init_coord.coord.shape),
        seq_lens=init_coord.seq_lens.tolist(),
    )

    # ---- 5b. Voxel attention structure + raw Gaussian decoder outputs --------
    import plibs.ppoint as ppoint  # noqa: E402

    perceiver = st.gs_decoder.perceiver
    init_coord_cpu = ppoint.PackedPoint(
        coord=init_coord.coord.detach().cpu().float(), seq_lens=init_coord.seq_lens.cpu())
    voxel_infos = []
    voxel_cache = {}
    voxel_arrays = {}
    voxel_meta = {}
    for block_idx in range(len(perceiver.blocks)):
        cw = float(perceiver.self_cell_widths[block_idx])
        block_infos = []
        for sa_idx in range(len(perceiver.blocks[0].sa_layers)):
            shift = float(0.5 * (sa_idx % 2) * cw)
            key = (cw, shift)
            if key not in voxel_cache:
                bijk = init_coord_cpu.get_bijk_info(
                    cell_width=cw, shift=shift, attn_backend="pytorch", save_to_cache=False)
                vi = {
                    "forward_idxs": mx.array(bijk["forward_idxs"].numpy().astype(np.int32)),
                    "backward_idxs": mx.array(bijk["backward_idxs"].numpy().astype(np.int32)),
                    "cu_seq_lens": [mx.array(cu.numpy().astype(np.int32)) for cu in bijk["cu_seq_lens"]],
                    "max_seq_lens": [int(x) for x in bijk["max_seq_lens"]],
                    "chunk_start_idxs": [int(x) for x in bijk["chunk_start_idxs"]],
                }
                voxel_cache[key] = vi
                tag = f"cw{cw:g}_sh{shift:g}"
                voxel_arrays[f"{tag}.forward_idxs"] = vi["forward_idxs"]
                voxel_arrays[f"{tag}.backward_idxs"] = vi["backward_idxs"]
                for ci, cu in enumerate(vi["cu_seq_lens"]):
                    voxel_arrays[f"{tag}.cu_seq_lens.{ci}"] = cu
                voxel_meta[tag] = dict(
                    cell_width=cw, shift=shift, num_chunks=len(vi["cu_seq_lens"]),
                    max_seq_lens=vi["max_seq_lens"], chunk_start_idxs=vi["chunk_start_idxs"],
                    total_cells=int(len(bijk["cell_counts"])), total_points=int(len(bijk["forward_idxs"])),
                )
            block_infos.append(voxel_cache[key])
        voxel_infos.append(block_infos)
    mx.save_safetensors(os.path.join(out_dir, "voxel_info.safetensors"), voxel_arrays)
    manifest["stages"]["voxel_info"] = voxel_meta
    print("[capture] voxel info combos:", {k: (v["total_cells"], v["max_seq_lens"], v["num_chunks"]) for k, v in voxel_meta.items()})

    mlx_decoder = st._get_or_build_mlx_gaussian_decoder()
    fpoint_latent_packed = unnorm.reshape(m.num_latent, m.dim_latent).detach().cpu().float().numpy()
    shape_out_mx, color_out_mx = mlx_decoder(
        latent=mx.array(fpoint_latent_packed),
        init_query_coord=mx.array(init_coord.coord.detach().cpu().float().numpy()),
        q_seq_lens=[int(init_coord.coord.shape[0])],
        kv_seq_lens=[int(m.num_latent)],
        voxel_infos_per_block=voxel_infos,
    )
    mx.eval(shape_out_mx, color_out_mx)
    print(f"[capture] raw decoder outputs: shape {shape_out_mx.shape}, color {color_out_mx.shape}")
    mx.save_safetensors(
        os.path.join(out_dir, "gaussian_decoder_raw.safetensors"),
        {"shape_out_raw": shape_out_mx, "color_out_raw": color_out_mx},
    )
    manifest["stages"]["gaussian_decoder_raw"] = {
        "shape_out_shape": list(shape_out_mx.shape), "color_out_shape": list(color_out_mx.shape)
    }

    # ---- 6. Gaussian decoder + final gaussians -------------------------------
    t0 = time.time()
    with torch.no_grad():
        gs_dicts = st.inference_estimate_gaussians_mlx(
            fpoint_latent=unnorm,
            latent_coord=latent_coord,
            init_coord_src=recipe.get("init_coord_src", "voxel_decoder"),
            steps_for_sample_xyz=50,
            mlx_compute_dtype="float16",
        )
    gs = gs_dicts[0]
    print(f"[capture] gaussian decode in {time.time() - t0:.2f}s")
    gs_arrays = {}
    for k, v in gs.items():
        if v is None:
            continue
        arr = v.float().cpu().numpy()
        gs_arrays[k] = mx.array(arr)
        print(f"   gs[{k}] {tuple(arr.shape)} {arr.dtype}")
    mx.save_safetensors(os.path.join(out_dir, "gaussians.safetensors"), gs_arrays)
    manifest["stages"]["gaussians"] = {k: list(map(int, v.shape)) for k, v in gs_arrays.items()}
    manifest["stages"]["gaussians"]["keys"] = sorted(gs_arrays.keys())

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("[capture] wrote", out_dir)


if __name__ == "__main__":
    main()
