import os, sys, json
import numpy as np
import torch
import mlx.core as mx

ROOT = "/Users/dblab/Development/projects/MetalStudio/.reference/ml-flito"
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "demos", "flito"))
import fastapi_flito_demo as demo  # noqa: E402

G = "/Users/dblab/Development/projects/MetalStudio/Fixtures/golden_1step"
slot = demo.load_model_slot(model_id="a", checkpoint_url="/Users/dblab/Development/hub/apple-flito/flito_teacher_fm.ckpt",
                            device=torch.device("mps"), gs_decoder_backend_arg="auto", dino_backend_arg="auto", compile_model=False)
m = slot.model
recipe = slot.sampling_recipe
print("recipe", recipe)
cond_rgba = torch.from_numpy(np.array(mx.load(os.path.join(G, "cond_rgba.safetensors"))["cond_rgba"]))
cond_in = cond_rgba.unsqueeze(0).unsqueeze(0)
with torch.no_grad():
    cond_tokens = m.inference_get_image_conditioning_mlx(straight_rgb=cond_in[..., :3], alpha=cond_in[..., 3:4], mlx_compute_dtype="float32", use_ema=True)
    mx.eval(cond_tokens)
# warm-build MLX model (consumes RNG for init)
mlx_model = m._get_or_build_mlx_model(use_ema=True, mlx_compute_dtype="float16", compile_mode="none", ode_method=None, use_cfg=True)
mx.random.seed(42)
x0 = mx.random.normal((1, m.num_latent, m.dim_latent)); mx.eval(x0)
x2 = mx.concatenate([x0, x0], axis=0).astype(mx.float16)
c2 = mx.concatenate([cond_tokens, cond_tokens], axis=0).astype(mx.float16)
drop = mx.array([False, True])
t = mx.zeros((2,)).astype(mx.float16)
vel = mlx_model.forward_with_cfg(tokens=x2, t=t, cond=c2, cfg_scale=3.0, cond_drop_ids=drop).astype(mx.float32)
mx.eval(vel)
print("vel", vel.shape, float(vel[0].min()), float(vel[0].max()))
mx.save_safetensors("/Users/dblab/Development/projects/MetalStudio/Fixtures/golden_teacher_cfg.safetensors",
                    {"x0": x0, "cond_tokens": cond_tokens, "velocity_step0": vel})
print("saved")
