"""
ONNX Export Script for PointMLP Classification

Exports a trained PointMLP (or PointMLPElite) checkpoint to ONNX.

Usage
-----
    # From classification_ModelNet40/ directory:
    python onnx/export_classification.py \
        --checkpoint checkpoints/<run>/best_checkpoint.pth \
        --model pointMLP \
        --num_classes 40

    # Explicit output path:
    python onnx/export_classification.py \
        --checkpoint checkpoints/<run>/best_checkpoint.pth \
        --model pointMLP \
        --num_classes 40 \
        --output_path onnx/pointmlp_c40_n1024.onnx \
        --opset_version 17

Input shape : [B, 3, N]  (channels-first, same as pointnet2)
Output shape: [B, num_classes]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

BASE_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BASE_DIR))           # classification_ModelNet40/
sys.path.insert(0, str(BASE_DIR / "models"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("ONNX export for PointMLP classification")
    p.add_argument("--checkpoint", required=True,
                   help="Path to .pth checkpoint (best_checkpoint.pth or last_checkpoint.pth)")
    p.add_argument("--model", default="pointMLP", choices=["pointMLP", "pointMLPElite"],
                   help="Model variant (default: pointMLP)")
    p.add_argument("--num_classes", type=int, default=40,
                   help="Number of output classes (default: 40)")
    p.add_argument("--num_points", type=int, default=1024,
                   help="Number of input points (default: 1024)")
    p.add_argument("--output_path", default=None,
                   help="Output .onnx path (auto-named if omitted)")
    p.add_argument("--opset_version", type=int, default=17,
                   help="ONNX opset version (default: 17)")
    p.add_argument("--simplify", action="store_true",
                   help="Run onnx-simplifier after export (requires onnxsim)")
    return p.parse_args()


def build_model(model_name: str, num_classes: int):
    import models as model_zoo
    fn = getattr(model_zoo, model_name, None)
    if fn is None:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {[n for n in dir(model_zoo) if not n.startswith('_')]}"
        )
    return fn(num_classes=num_classes)


def load_checkpoint(model: torch.nn.Module, ckpt_path: str) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Checkpoint may be a raw state-dict or wrapped dict
    if isinstance(ckpt, dict) and "net" in ckpt:
        state = ckpt["net"]
        meta = {k: v for k, v in ckpt.items() if k != "net"}
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    elif isinstance(ckpt, dict) and any(k.startswith(("module.", "classifier.")) for k in ckpt):
        state = ckpt
        meta = {}
    else:
        state = ckpt
        meta = {}

    # Strip DataParallel 'module.' prefix if present
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}

    model.load_state_dict(state, strict=True)
    return meta


def export(args: argparse.Namespace) -> Path:
    print(f"\nBuilding model: {args.model}  (num_classes={args.num_classes})")
    model = build_model(args.model, args.num_classes)

    print(f"Loading checkpoint: {args.checkpoint}")
    meta = load_checkpoint(model, args.checkpoint)
    if meta:
        for k, v in meta.items():
            print(f"  {k}: {v}")

    model.eval()

    dummy = torch.randn(1, 3, args.num_points)

    # Auto output path: next to the checkpoint's log dir, under onnx/
    if args.output_path is None:
        ckpt_dir = Path(args.checkpoint).parent.parent   # .../checkpoints/../
        out_dir = ckpt_dir / "onnx"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{args.model.lower()}_c{args.num_classes}_n{args.num_points}.onnx"
        out_path = out_dir / fname
    else:
        out_path = Path(args.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nExporting to ONNX (opset {args.opset_version})...")
    print(f"  Input  : {list(dummy.shape)}  (B x 3 x N)")
    print(f"  Output : {args.output_path or out_path}")

    # Patch FPS with a static-index stub for export.
    # FPS uses torch.randint(0, N) where N is dynamic — TorchScript exporter
    # cannot handle dynamic 'high'; replace with arange slice for the trace only.
    import models.pointmlp as _pm
    _orig_fps = _pm.farthest_point_sample
    def _static_fps(xyz, npoint):
        B = xyz.shape[0]
        return torch.arange(npoint, device=xyz.device).unsqueeze(0).expand(B, -1)
    _pm.farthest_point_sample = _static_fps

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            export_params=True,
            opset_version=args.opset_version,
            do_constant_folding=False,
            dynamo=False,
            input_names=["point_cloud"],
            output_names=["logits"],
            dynamic_axes={
                "point_cloud": {0: "batch_size"},
                "logits":      {0: "batch_size"},
            },
        )

    _pm.farthest_point_sample = _orig_fps   # restore original FPS

    print(f"Exported: {out_path}")

    # Verify
    try:
        import onnx
        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
        opset = m.opset_import[0].version
        inputs  = [i.name for i in m.graph.input]
        outputs = [o.name for o in m.graph.output]
        print(f"\nONNX check passed  |  opset {opset}  |  in={inputs}  out={outputs}")
    except ImportError:
        print("onnx not installed — skipping verification.")
    except Exception as e:
        print(f"ONNX verification failed: {e}")

    # Optional simplify
    if args.simplify:
        try:
            import onnx
            from onnxsim import simplify as onnxsim
            print("\nSimplifying...")
            simplified, ok = onnxsim(onnx.load(str(out_path)))
            if ok:
                sim_path = out_path.with_stem(out_path.stem + "_simplified")
                onnx.save(simplified, str(sim_path))
                print(f"Simplified model: {sim_path}")
            else:
                print("Simplification check failed — original kept.")
        except ImportError:
            print("onnxsim not installed. pip install onnxsim")

    return out_path


def main() -> None:
    args = parse_args()

    if not Path(args.checkpoint).exists():
        print(f"Error: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    out = export(args)

    print("\n" + "=" * 60)
    print("Export complete.")
    print(f"ONNX model: {out}")
    print("=" * 60)
    print("\nQuick inference check:")
    print("  import onnxruntime as ort, numpy as np")
    print(f"  sess = ort.InferenceSession(r'{out}')")
    print("  pts  = np.random.randn(1, 3, 1024).astype(np.float32)")
    print("  out  = sess.run(None, {'point_cloud': pts})[0]  # shape [1, num_classes]")
    print()


if __name__ == "__main__":
    main()
 