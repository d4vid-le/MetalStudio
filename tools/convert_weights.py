#!/usr/bin/env python3
"""Convert an Apple FLiTo checkpoint into MLX-Swift-loadable safetensors (dev-only tool).

Runs inside the reference checkout's pixi environment:

    cd .reference/ml-flito
    pixi run --as-is -e infer python ../../tools/convert_weights.py \
        --checkpoint /Users/dblab/Development/hub/apple-flito/flito_1step.ckpt \
        --out ../../weights/flito_1step

Outputs (per checkpoint):
    velocity_estimator.safetensors   MLX DiT / DiT-IMF weights (EMA or live per recipe)
    spatial_dino.safetensors         SpatialDinov2 + DINOv2 backbone (pos embed baked for 37x37)
    gaussian_decoder.safetensors     GaussianDecoderXv
    voxel_decoder.safetensors        SSLatentDecoder (PyTorch -> fp32 arrays, torch key names)
    sparse_structure_decoder.safetensors  TRELLIS sparse-structure conv3d decoder
    manifest.json                    recipe, defaults, architectures, checksums

The weights remain under Apple's ML Research Model License (research use only).
This tool creates a Model Derivative (format conversion only, no numerical changes);
redistribution must carry the license and a disclosure of the modification.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REF = os.path.join(REPO_ROOT, ".reference", "ml-flito")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_jsonable(obj, depth=0):
    if depth > 4:
        return None
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [safe_jsonable(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        return {str(k): safe_jsonable(v, depth + 1) for k, v in obj.items()}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=DEFAULT_REF)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-ph", type=int, default=37)
    ap.add_argument("--target-pw", type=int, default=37)
    args = ap.parse_args()

    ref = os.path.abspath(args.reference)
    os.chdir(ref)
    sys.path.insert(0, os.path.join(ref, "demos", "flito"))

    import mlx.core as mx
    import mlx.utils as mlx_utils

    import fastapi_flito_demo as demo  # noqa: E402
    from lito.mlx.convert import (  # noqa: E402
        _detect_mlp_ratio,
        _detect_norm_type,
        build_mlx_model,
    )
    from lito.mlx.convert_gaussian_decoder import _count_output_mlp_layers, build_mlx_gaussian_decoder  # noqa: E402
    from lito.mlx.convert_spatial_dino import build_mlx_spatial_dino  # noqa: E402

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    slot = demo.load_model_slot(
        model_id="a",
        checkpoint_url=os.path.abspath(args.checkpoint),
        device=torch.device("mps"),
        gs_decoder_backend_arg="auto",
        dino_backend_arg="auto",
        compile_model=False,
    )
    print(f"[convert] loaded {os.path.basename(args.checkpoint)} in {time.time() - t0:.1f}s")
    m, st = slot.model, slot.st_model
    recipe = slot.sampling_recipe
    use_ema = bool(recipe.get("use_ema", True))

    manifest = {
        "format": "metalstudio-flito-mlx-v1",
        "source_checkpoint": os.path.basename(args.checkpoint),
        "source_sha256": sha256(os.path.abspath(args.checkpoint)),
        "license": "Apple Machine Learning Research Model License (research use only). Model Derivative: converted from PyTorch .ckpt to MLX safetensors; no numerical changes.",
        "recipe": recipe,
        "defaults": {
            "inference_mode": slot.default_inference_mode,
            "sampling_steps": slot.default_sampling_steps,
            "ode_sampling_method": slot.default_ode_sampling_method,
            "cfg_scale": slot.default_cfg_scale,
            "cond_px": slot.cond_px,
            "display_name": slot.display_name,
            "iteration": slot.iteration,
        },
        "latent": {
            "num_latent": int(m.num_latent),
            "dim_latent": int(m.dim_latent),
            "t_eps": float(m.t_eps),
            "latent_std": float(getattr(m, "latent_std", 1.0)),
            "latent_mean": float(getattr(m, "latent_mean", 0.0)),
            "component_names": safe_jsonable(getattr(m, "latent_component_names", None)),
            "start_dim": safe_jsonable(getattr(m, "latent_start_dim_dict", None)),
            "num_dim": safe_jsonable(getattr(m, "latent_num_dim_dict", None)),
        },
        "files": {},
    }
    print("[convert] recipe", recipe)
    print("[convert] has view_idx_embed:", hasattr(m, "view_idx_embed") and getattr(m, "view_idx_embed") is not None)

    def save_params(name, module):
        mx.eval(module.parameters())
        flat = dict(mlx_utils.tree_flatten(module.parameters()))
        flat = {k: v for k, v in flat.items()}
        path = os.path.join(out_dir, name)
        mx.save_safetensors(path, flat)
        n = sum(int(v.size) for v in flat.values())
        manifest["files"][name] = {"tensors": len(flat), "params": n, "sha256": sha256(path)}
        print(f"[convert] {name}: {len(flat)} tensors, {n/1e6:.1f}M params")
        return flat

    def save_torch_state(name, module, key_remap=None):
        sd = {}
        for k, v in module.state_dict().items():
            if key_remap is not None:
                for a, b in key_remap.items():
                    if k.startswith(a):
                        k = b + k[len(a):]
            sd[k] = mx.array(v.detach().float().cpu().numpy())
        path = os.path.join(out_dir, name)
        mx.save_safetensors(path, sd)
        n = sum(int(v.size) for v in sd.values())
        manifest["files"][name] = {"tensors": len(sd), "params": n, "sha256": sha256(path)}
        print(f"[convert] {name}: {len(sd)} tensors, {n/1e6:.1f}M params")
        return sd

    # ---- velocity estimator (EMA or live) -----------------------------------
    t0 = time.time()
    torch_source = m.velocity_estimator_ema.module if use_ema else m.velocity_estimator
    vel_mlx = build_mlx_model(torch_source)
    vel_flat = save_params("velocity_estimator.safetensors", vel_mlx)
    print(f"[convert] velocity_estimator built in {time.time() - t0:.1f}s ({'EMA' if use_ema else 'live'} weights)")
    arch = None
    if hasattr(torch_source, "shared_blocks"):  # MultiHeadFullSelfDiffusionTransformer (imf)
        blk = torch_source.shared_blocks[0]
        use_swiglu = hasattr(blk.mlp, "w1")
        arch = {
            "kind": "imf",
            "num_latent": int(torch_source.num_latent),
            "dim_latent": int(torch_source.dim_latent),
            "dim_hidden": int(torch_source.dim_hidden),
            "dim_cond_token": int(torch_source.dim_cond_token) if torch_source.dim_cond_token is not None else None,
            "patch_size": int(torch_source.patch_size),
            "num_time_start_tokens": int(torch_source.num_time_start_tokens),
            "num_time_end_tokens": int(torch_source.num_time_end_tokens),
            "num_time_delta_tokens": int(torch_source.num_time_delta_tokens),
            "num_cfg_scale_tokens": int(torch_source.num_cfg_scale_tokens),
            "num_cfg_start_time_tokens": int(torch_source.num_cfg_start_time_tokens),
            "num_cfg_end_time_tokens": int(torch_source.num_cfg_end_time_tokens),
            "use_adaln_time_start": bool(torch_source.use_adaln_time_start),
            "use_adaln_time_end": bool(torch_source.use_adaln_time_end),
            "use_adaln_time_delta": bool(torch_source.use_adaln_time_delta),
            "use_adaln_cfg_scale": bool(torch_source.use_adaln_cfg_scale),
            "use_adaln_cfg_start_time": bool(torch_source.use_adaln_cfg_start_time),
            "use_adaln_cfg_end_time": bool(torch_source.use_adaln_cfg_end_time),
            "num_shared_blocks": len(torch_source.shared_blocks),
            "num_modality_blocks": len(torch_source.modality_blocks[0]) if torch_source.num_modalities > 0 else 0,
            "num_modalities": int(torch_source.num_modalities),
            "num_self_heads": int(blk.attn.num_heads),
            "use_rmsnorm": bool(hasattr(blk.attn, "rmsnorm_q")),
            "use_swiglu": bool(use_swiglu),
            "mlp_ratio": float(_detect_mlp_ratio(blk, torch_source.dim_hidden, use_swiglu)),
            "norm_type": _detect_norm_type(blk),
            "dim_output": int(torch_source.dim_output),
        }
    elif hasattr(torch_source, "blocks"):  # DiffusionTransformer (fm)
        blk = torch_source.blocks[0]
        use_swiglu = hasattr(blk.mlp, "w1")
        t_emb = torch_source.t_embedder
        arch = {
            "kind": "fm",
            "num_latent": int(torch_source.num_latent * torch_source.patch_size),
            "dim_latent": int(torch_source.dim_latent),
            "dim_hidden": int(torch_source.dim_hidden),
            "dim_cond_token": int(torch_source.dim_cond_token) if torch_source.dim_cond_token is not None else None,
            "patch_size": int(torch_source.patch_size),
            "num_blocks": len(torch_source.blocks),
            "num_self_heads": int(blk.attn.num_heads),
            "use_rmsnorm": bool(hasattr(blk.attn, "rmsnorm_q")),
            "use_swiglu": bool(use_swiglu),
            "mlp_ratio": float(blk.mlp.w1.weight.shape[0] * 3 / 2 / torch_source.dim_hidden) if use_swiglu else float(blk.mlp.fc1.weight.shape[0] / torch_source.dim_hidden),
            "dim_output": int(torch_source.dim_output),
            "fourier_embed": {
                "dim_pos": int(t_emb.dim_pos),
                "include_input": bool(t_emb.include_input),
                "min_freq_log2": float(t_emb.min_freq_log2),
                "max_freq_log2": float(t_emb.max_freq_log2),
                "num_freqs": int(t_emb.num_freqs),
                "log_sampling": bool(t_emb.log_sampling),
            },
            "has_pos_proj": bool(hasattr(torch_source, "pos_proj")),
            "init_pos_emb_dim": int(torch_source.init_pos_emb_dim) if hasattr(torch_source, "pos_proj") else None,
        }
    manifest["velocity_estimator"] = {
        "class": type(vel_mlx).__name__,
        "uses_ema": use_ema,
        "torch_class": type(torch_source).__name__,
        "arch": arch,
        "keys_sample": sorted(list(vel_flat.keys()))[:8],
    }

    # ---- spatial DINO --------------------------------------------------------
    t0 = time.time()
    dino_mlx = build_mlx_spatial_dino(m.patch_encoder, target_ph=args.target_ph, target_pw=args.target_pw)
    save_params("spatial_dino.safetensors", dino_mlx)
    print(f"[convert] spatial_dino built in {time.time() - t0:.1f}s")
    pe = m.patch_encoder
    bb = pe.dinov2_model.model
    pe_input_types = list(pe.learnable_model_params["input_types"]) if pe.learnable_model_type == "linear" else []
    manifest["spatial_dino"] = {
        "class": type(dino_mlx).__name__,
        "target_ph": args.target_ph,
        "target_pw": args.target_pw,
        "uses_camera": bool(pe.uses_camera),
        "patch_size": int(pe.dinov2_model.patch_size),
        "arch": {
            "embed_dim": int(bb.embed_dim),
            "patch_size": int(bb.patch_size),
            "num_heads": int(bb.num_heads),
            "num_blocks": len(bb.blocks),
            "num_register_tokens": int(getattr(bb, "num_register_tokens", 0)),
            "mlp_ratio": float(bb.blocks[0].mlp.fc1.weight.shape[0] / bb.embed_dim),
            "target_ph": args.target_ph,
            "target_pw": args.target_pw,
            "dino_layer_idxs": [int(i) for i in pe.dinov2_model.layer_idxs],
            "dino_normalize_tokens": bool(pe.dinov2_model.normalize),
            "dino_normalize_concat_tokens": bool(pe.dino_normalize_concat_tokens),
            "dino_use_cls": bool(pe.dino_use_cls),
            "dino_use_registers": bool(pe.dino_use_registers),
            "learnable_model_type": pe.learnable_model_type,
            "learnable_in_channels": int(pe.learnable_model.in_channels) if pe.learnable_model is not None else 0,
            "learnable_out_channels": int(pe.learnable_model.out_channels) if pe.learnable_model is not None else 0,
            "learnable_input_types": pe_input_types,
            "learnable_add_layer_norm": bool(pe.learnable_linear_layernorm is not None),
            "learnable_model_first_transforms_rgb": bool(pe.learnable_model_first_transforms_rgb),
            "learnable_add_joint_layernorm": bool(pe.learnable_joint_layernorm is not None),
            "append_patch_center_plucker": bool(pe.append_patch_center_plucker),
            "append_patch_center_pinhole": bool(pe.append_patch_center_pinhole),
            "num_extra_tokens": int(pe.num_extra_tokens),
        },
    }

    # ---- gaussian decoder ----------------------------------------------------
    t0 = time.time()
    gs_mlx = build_mlx_gaussian_decoder(st.gs_decoder)
    save_params("gaussian_decoder.safetensors", gs_mlx)
    print(f"[convert] gaussian_decoder built in {time.time() - t0:.1f}s")
    gd = st.gs_decoder
    p = gd.perceiver
    b0 = p.blocks[0]
    enc = gd.xyz_encoding
    manifest["gaussian_decoder"] = {
        "class": type(gs_mlx).__name__,
        "arch": {
            "xyz_dim_pos": int(enc.dim_pos), "xyz_include_input": bool(enc.include_input),
            "xyz_min_freq_log2": float(enc.min_freq_log2), "xyz_max_freq_log2": float(enc.max_freq_log2),
            "xyz_num_freqs": int(enc.num_freqs), "xyz_log_sampling": bool(enc.log_sampling),
            "given_point_inputs": [str(x) for x in gd.given_point_inputs],
            "perceiver_dim": int(p.dim_latent), "dim_token": int(gd.dim_latent), "num_blocks": len(p.blocks),
            "num_self_attn": len(b0.sa_layers), "num_self_heads": int(b0.sa_layers[0].num_heads),
            "num_cross_heads": int(b0.ca_layer.num_heads),
            "use_rms_norm": bool(hasattr(b0.ca_layer, "rmsnorm_q")),
            "add_bias": bool(b0.ca_layer.linear_q.bias is not None),
            "add_kv_linear": bool(b0.kv_linear is not None),
            "mlp_ratio": float((b0.ca_mlp.w12.weight.shape[0] / 2 if hasattr(b0.ca_mlp, "w12") else b0.ca_mlp.w1.weight.shape[0]) / p.dim_latent),
            "self_attn_type": str(b0.self_attn_type), "cross_attn_type": str(b0.cross_attn_type),
            "self_cell_widths": [float(x) for x in p.self_cell_widths] if p.self_cell_widths is not None else [],
            "gs_expansion_ratio": int(gd.gs_expansion_ratio),
            "num_point_mlp_layers": int(_count_output_mlp_layers(gd.point_mlp)) if gd.point_mlp is not None else 0,
            "num_shape_mlp_layers": int(_count_output_mlp_layers(gd.gs_output_shape_mlp)),
            "num_color_mlp_layers": int(_count_output_mlp_layers(gd.gs_output_color_mlp)),
            "dim_shape_out": int(gd.gs_output_shape_mlp[-1].linear.weight.shape[0]),
            "dim_color_out": int(gd.gs_output_color_mlp[-1].linear.weight.shape[0]),
            "region_scaling": float(gd.region_scaling), "scaling_logit_bias": float(gd.scaling_logit_bias),
            "scaling_scalar": float(gd.scaling_scalar), "min_scaling": float(gd.min_scaling),
            "opacity_logit_bias": float(gd.opacity_logit_bias), "opacity_logit_scale": float(gd.opacity_logit_scale),
            "min_opacity": float(gd.min_opacity), "max_opacity": float(gd.max_opacity),
            "use_unit_opacity": bool(gd.use_unit_opacity),
        },
        "gs_expansion_ratio": int(getattr(gd, "gs_expansion_ratio", 0)),
        "region_scaling": float(getattr(gd, "region_scaling", 0)),
        "use_unit_opacity": bool(getattr(gd, "use_unit_opacity", False)),
        "center_outputs": safe_jsonable(getattr(st, "center_outputs", None)),
        "attrs": safe_jsonable({k: getattr(gd, k) for k in dir(gd)
                                if not k.startswith("_") and isinstance(getattr(gd, k, None), (int, float, bool, str))}),
    }

    # ---- voxel decoder (SSLatentDecoder, PyTorch) ------------------------------
    vd = st.voxel_decoder
    save_torch_state("voxel_decoder.safetensors", vd)
    _vcfg = getattr(st, "voxel_decoder_config", None) or {}
    _vp = (_vcfg.get("params", {}) if isinstance(_vcfg, dict) else {}) or {}
    manifest["voxel_decoder"] = {
        "arch": {
            "num_blocks": int(_vp.get("num_blocks", 4)),
            "dim_latent": int(vd.dim_latent),
            "res_ss_latent": int(vd.res_ss_latent),
            "dim_ss_latent": int(vd.dim_ss_latent),
            "dim_perceiver": int(_vp.get("dim_perceiver", 512)),
            "dim_qkv": int(_vp.get("dim_qkv", 1024)),
            "num_self_attn": int(_vp.get("num_self_attn", 2)),
            "num_self_heads": int(_vp.get("num_self_heads", 8)),
            "num_cross_heads": int(_vp.get("num_cross_heads", 8)),
            "use_rmsnorm": bool(_vp.get("use_rmsnorm", True)),
            "mlp_ratio": float(_vp.get("mlp_ratio", 4)),
            "dim_input_linear": int(vd.dim_input_linear),
        },
        "torch_class": type(vd).__name__,
        "attrs": safe_jsonable({k: getattr(vd, k) for k in dir(vd)
                                if not k.startswith("_") and isinstance(getattr(vd, k, None), (int, float, bool, str))}),
        "config": safe_jsonable(getattr(st, "voxel_decoder_config", None)),
    }

    # ---- TRELLIS sparse structure decoder -------------------------------------
    try:
        ssd = st.voxel_ss_pipeline.models["sparse_structure_decoder"]
        # Normalize the torch Sequential's numeric keys so Swift Module key paths are stable:
        #   out_layer.0.* -> out_layer.norm.*, out_layer.2.* -> out_layer.conv.*
        save_torch_state("sparse_structure_decoder.safetensors", ssd,
                         key_remap={"out_layer.0.": "out_layer.norm.", "out_layer.2.": "out_layer.conv."})
        manifest["sparse_structure_decoder"] = {
            "torch_class": type(ssd).__name__,
            "repr": repr(ssd)[:4000],
        }
        # dump module tree with shapes for the port
        tree = []
        for name, mod in ssd.named_modules():
            if name == "":
                continue
            info = {"name": name, "type": type(mod).__name__}
            for attr in ("in_channels", "out_channels", "kernel_size", "stride", "padding", "bias", "groups"):
                if hasattr(mod, attr):
                    info[attr] = safe_jsonable(getattr(mod, attr))
            tree.append(info)
        manifest["sparse_structure_decoder"]["tree"] = tree
        print(f"[convert] sparse_structure_decoder: {len(tree)} modules")
    except Exception as e:  # noqa: BLE001
        print("[convert] WARNING: could not convert sparse_structure_decoder:", e)
        manifest["sparse_structure_decoder"] = {"error": str(e)}

    # ---- SDF mesh decoder (MeshDecoder_v2, sparse_impl="lito" parameter layout) ----
    # The mesh decoder lives in the checkpoint under `pretrained_tokenizer.mesh_decoder.*`.
    # Keys are remapped to the Swift module layout: Sequential output-MLP indices -> named
    # submodules, packed SwiGLU w12 -> w1/w2, and the upsample blocks' Sequential indices -> names.
    try:
        raw = torch.load(os.path.abspath(args.checkpoint), map_location="cpu", mmap=True, weights_only=False)["state_dict"]
        prefix = "pretrained_tokenizer.mesh_decoder."
        mesh_sd = {}
        for k, v in raw.items():
            if not k.startswith(prefix):
                continue
            rk = k[len(prefix):]
            a = v.detach().float().cpu().numpy()
            m = re.match(r"^point_mlp\.(\d+)\.(.*)$", rk)
            if m:
                idx, rest = int(m.group(1)), m.group(2)
                rk = {0: "point_mlp.norms.0.", 1: "point_mlp.mlps.0.", 2: "point_mlp.final_layer."}[idx] + rest
            m = re.match(r"^(.*)\.w12\.(weight|bias)$", rk)
            if m:
                base, kind = m.group(1), m.group(2)
                half = a.shape[0] // 2
                mesh_sd[f"{base}.w1.{kind}"] = mx.array(a[:half].copy())
                mesh_sd[f"{base}.w2.{kind}"] = mx.array(a[half:].copy())
                continue
            m = re.match(r"^upsample\.(\d+)\.(.*)$", rk)
            if m:
                bi, rest = m.group(1), m.group(2)
                for a_, b_ in [("act_layers.0.", "act_norm."),
                               ("out_layers.0.conv.", "out_conv0.conv."),
                               ("out_layers.1.", "out_norm."),
                               ("out_layers.3.conv.", "out_conv1.conv."),
                               ("skip_connection.conv.", "skip_conv.conv.")]:
                    if rest.startswith(a_):
                        rk = f"upsample.{bi}.{b_}{rest[len(a_):]}"
                        break
                else:
                    raise ValueError(f"unexpected upsample key {rk}")
            mesh_sd[rk] = mx.array(a)
        del raw
        if mesh_sd:
            path = os.path.join(out_dir, "mesh_decoder.safetensors")
            mx.save_safetensors(path, mesh_sd)
            n = sum(int(v.size) for v in mesh_sd.values())
            manifest["files"]["mesh_decoder.safetensors"] = {"tensors": len(mesh_sd), "params": n, "sha256": sha256(path)}
            print(f"[convert] mesh_decoder.safetensors: {len(mesh_sd)} tensors, {n/1e6:.1f}M params")
            mcfg = getattr(st, "mesh_decoder_config", None) or {}
            mp = mcfg.get("params", {}) if isinstance(mcfg, dict) else {}
            pe = mp.get("pos_enc_config", {}) or {}
            moc = getattr(st, "mesh_optim_config", None) or {}
            manifest["mesh_decoder"] = {
                "class": "MeshDecoderV2",
                "file": "mesh_decoder.safetensors",
                "arch": {
                    "dim_latent": int(mp.get("dim_latent", 32)),
                    "grid_size": int(mp.get("grid_size", 64)),
                    "perceiver_dim": int(mp.get("perceiver_dim", 512)),
                    "perceiver_num_blocks": int(mp.get("perceiver_num_blocks", 6)),
                    "perceiver_num_self_attn": int(mp.get("perceiver_num_self_attn", 2)),
                    "perceiver_self_attn_type": str(mp.get("perceiver_self_attn_type", "localized_voxel")),
                    "num_heads": int(mp.get("num_heads", 16)),
                    "mlp_ratio": float(mp.get("mlp_ratio", 4)),
                    "linear_in_attn_add_bias": bool(mp.get("linear_in_attn_add_bias", True)),
                    "mlp_add_bias": bool(mp.get("mlp_add_bias", True)),
                    "model_vertex_normal": bool(mp.get("model_vertex_normal", True)),
                    "num_given_mlp_layers": int(mp.get("num_given_mlp_layers", 1)),
                    "dim_pos": int(pe.get("dim_pos", 3)),
                    "include_input": bool(pe.get("include_input", True)),
                    "min_freq_log2": float(pe.get("min_freq_log2", 0)),
                    "max_freq_log2": float(pe.get("max_freq_log2", 12)),
                    "num_freqs": int(pe.get("num_freqs", 32)),
                    "log_sampling": bool(pe.get("log_sampling", True)),
                    "grid_min_xyz_w": float(moc.get("min_xyz_w", -1)),
                    "grid_max_xyz_w": float(moc.get("max_xyz_w", 1)),
                },
            }
        else:
            print("[convert] WARNING: checkpoint has no mesh decoder tensors")
    except Exception as e:  # noqa: BLE001
        print("[convert] WARNING: could not convert mesh_decoder:", e)
        manifest["mesh_decoder"] = {"error": str(e)}

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("[convert] wrote", out_dir)


if __name__ == "__main__":
    main()
