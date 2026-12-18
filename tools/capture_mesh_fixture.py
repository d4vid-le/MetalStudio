#!/usr/bin/env python3
"""Capture golden outputs of Apple's reference SDF-mesh pipeline (dev-only tool).

Runs inside the reference checkout's pixi environment against an existing golden
generation fixture (its unnormalized latent, occupancy grid and Gaussians):

    cd .reference/ml-flito
    pixi run --as-is -e infer python ../../tools/capture_mesh_fixture.py \
        --checkpoint /path/to/flito_1step.ckpt \
        --golden ../../Fixtures/golden_1step \
        --out ../../Fixtures/golden_1step_mesh

Uses the reference's `MeshDecoder_v2` with `sparse_impl="lito"`, `conv_backend="torch"`,
`attn_backend="pytorch"` (Apple's macOS path without spconv/FlexGEMM) and the box FlexiCubes
extraction, then bakes vertex colours from the Gaussians and writes the GLB.

Outputs (`*.safetensors` + `manifest.json`):
    cells_ijk            (n, 3) int32 occupied 64^3 cells, lexicographic (x, y, z)
    init_query           (n, 512) float32 point_linear + point_mlp output
    perceiver_out        (n, 512) float32 perceiver output
    upsample0_out        (8n, 128) float32
    upsample1_out        (64n, 64) float32
    features             (64n, 101) float32 FlexiCubes features at 256^3 voxels (0, i, j, k)
    voxel_coords         (64n, 3) int32 the 256^3 voxel coordinates paired with `features`
    vertices             (v, 3) float32 LiTo frame [-1, 1]
    faces                (f, 3) int32
    vertex_rgb           (v, 3) float32 [0, 1] display colours
    mesh.glb             reference GLB (LiTo frame, Z up)

License: research-use-only (Apple ML Research Model License).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=DEFAULT_REF)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--golden", required=True, help="golden generation fixture directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--bf16", action="store_true", help="autocast the network to bfloat16 (Apple's Mac default)")
    args = ap.parse_args()

    ref = os.path.abspath(args.reference)
    os.chdir(ref)
    sys.path.insert(0, os.path.join(ref, "demos", "flito"))
    sys.path.insert(0, os.path.join(ref, "src"))

    from safetensors.numpy import load_file, save_file

    import fastapi_flito_demo as demo
    from lito.models import sdf_mesh, sparse_mesh_head
    from plibs.ppoint import PackedPoint

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    golden = os.path.abspath(args.golden)
    ckpt = os.path.abspath(args.checkpoint)
    device = torch.device(args.device)

    t0 = time.time()
    slot = demo.load_model_slot(
        model_id="a", checkpoint_url=ckpt, device=torch.device("cpu"),
        gs_decoder_backend_arg="auto", dino_backend_arg="auto", compile_model=False)
    st = slot.st_model
    cfg = st.mesh_decoder_config
    moc = getattr(st, "mesh_optim_config", None) or {}
    grid_min = float(moc.get("min_xyz_w", -1))
    grid_max = float(moc.get("max_xyz_w", 1))
    print(f"[mesh] slot loaded in {time.time() - t0:.1f}s, mesh_decoder_config loaded", flush=True)

    loaded = sdf_mesh.load_mesh_decoder(
        checkpoint_filename=ckpt, mesh_decoder_config=cfg, device=device,
        sparse_impl="lito", conv_backend="torch")
    dec = loaded["module"]
    print(f"[mesh] decoder on {device}, prefix={loaded['prefix']}, "
          f"params={sum(p.numel() for p in dec.parameters()) / 1e6:.1f}M", flush=True)

    lat_np = load_file(os.path.join(golden, "sampling.safetensors"))["unnormalized_latent"]
    occ_np = load_file(os.path.join(golden, "voxel_decoder.safetensors"))["occ_grid"]
    gs_np = load_file(os.path.join(golden, "gaussians.safetensors"))
    latent = torch.from_numpy(lat_np).float()
    occ = torch.from_numpy(occ_np).float()
    ijk = torch.nonzero((occ[0, 0] >= 0.5).permute(2, 1, 0), as_tuple=False).int()
    n = int(ijk.shape[0])
    print(f"[mesh] cells={n}, first={ijk[0].tolist()}, last={ijk[-1].tolist()}", flush=True)

    autocast_dtype = torch.bfloat16 if args.bf16 else None
    params = cfg["params"]
    grid_size = int(params["grid_size"])
    cw = (grid_max - grid_min) / grid_size
    occ_xyz = (ijk.float() + 0.5) * cw + grid_min  # (n, 3) world frame

    with torch.no_grad():
        # --- query init (point_linear + point_mlp) --------------------------------
        enc = dec.xyz_encoding(occ_xyz.to(device))
        init_query = dec.point_linear(enc)
        if dec.point_mlp is not None:
            init_query = dec.point_mlp(init_query)
        # --- perceiver ------------------------------------------------------------
        b = 1
        num_latent = latent.shape[1]
        coord_kv = PackedPoint(coord=torch.zeros(b * num_latent, 3, device=device), seq_lens=[num_latent])
        coord_q = PackedPoint(coord=occ_xyz.to(device), seq_lens=[n])
        t0 = time.time()
        with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
            query_latent = dec.perceiver(
                input_tokens=latent.to(device).reshape(b * num_latent, latent.shape[2]),
                latent_tokens=init_query,
                coord_input_tokens=coord_kv,
                coord_latents=coord_q,
                attn_backend="pytorch",
            )
        if device.type == "mps":
            torch.mps.synchronize()
        print(f"[mesh] perceiver: {tuple(query_latent.shape)} in {time.time() - t0:.1f}s", flush=True)

        # --- sparse upsample head -------------------------------------------------
        h_sp = sparse_mesh_head.LiteSparseTensor(
            feats=query_latent, coords=torch.cat([torch.zeros(n, 1, dtype=torch.int32, device=device), ijk.to(device)], dim=1))
        ups = []
        t0 = time.time()
        with torch.autocast(device_type=device.type, enabled=False):
            for block in dec.upsample:
                h_sp = block(h_sp.float())
                ups.append(h_sp.feats.detach().float().cpu())
        h_sp = dec.out_layer(h_sp)
        if device.type == "mps":
            torch.mps.synchronize()
        print(f"[mesh] upsample+out: {tuple(h_sp.feats.shape)} in {time.time() - t0:.1f}s", flush=True)
        feats = h_sp.to(dtype=torch.float32)

        # --- FlexiCubes box extraction (CPU, deterministic) ------------------------
        t0 = time.time()
        mesh = sdf_mesh.extract_mesh(dec, feats, crop=True, device=torch.device("cpu"))
        vertices = mesh["vertices"].float().cpu().numpy()
        faces = mesh["faces"].cpu().numpy().astype(np.int32)
        print(f"[mesh] flexicubes: v={len(vertices)} f={len(faces)} in {time.time() - t0:.1f}s", flush=True)

        # --- vertex colours from the Gaussians + GLB -------------------------------
        gs = {k: torch.from_numpy(gs_np[k]) for k in ["xyz_w", "rgb_sh", "opacity"]}
        gc = sdf_mesh.gaussian_colours(gs)
        vertex_rgb = sdf_mesh.bake_vertex_rgb(vertices, gc)
        glb = sdf_mesh.glb_bytes(vertices, faces, vertex_rgb)

    def save(name, arr):
        save_file({name: np.ascontiguousarray(arr)}, os.path.join(out_dir, f"{name}.safetensors"))

    save("cells_ijk", ijk.numpy().astype(np.int32))
    save("init_query", init_query.detach().float().cpu().numpy())
    save("perceiver_out", query_latent.detach().float().cpu().numpy())
    save("upsample0_out", ups[0].numpy())
    save("upsample1_out", ups[1].numpy())
    save("features", feats.feats.detach().float().cpu().numpy())
    save("voxel_coords", feats.coords[:, 1:].detach().cpu().numpy().astype(np.int32))
    save("vertices", vertices)
    save("faces", faces.reshape(-1))
    save("vertex_rgb", vertex_rgb)
    with open(os.path.join(out_dir, "mesh.glb"), "wb") as f:
        f.write(glb)

    manifest = {
        "checkpoint": os.path.basename(ckpt),
        "golden": os.path.basename(golden),
        "device": args.device,
        "bf16": bool(args.bf16),
        "grid_size": grid_size,
        "grid_min_xyz_w": grid_min,
        "grid_max_xyz_w": grid_max,
        "num_cells": n,
        "num_voxels": int(feats.feats.shape[0]),
        "num_vertices": int(len(vertices)),
        "num_faces": int(len(faces)),
        "glb_bytes": len(glb),
        "flexicubes": "box",
        "shapes": {
            "cells_ijk": list(ijk.shape), "init_query": list(init_query.shape),
            "perceiver_out": list(query_latent.shape), "upsample0_out": list(ups[0].shape),
            "upsample1_out": list(ups[1].shape), "features": list(feats.feats.shape),
            "vertices": list(vertices.shape), "faces": [len(faces), 3], "vertex_rgb": list(vertex_rgb.shape),
            "voxel_coords": [int(feats.coords.shape[0]), 3],
        },
        "mesh_decoder_config": cfg,
        "mesh_optim_config": {"min_xyz_w": grid_min, "max_xyz_w": grid_max},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"[mesh] wrote {out_dir}: v={len(vertices)} f={len(faces)} glb={len(glb)} bytes", flush=True)


if __name__ == "__main__":
    main()
