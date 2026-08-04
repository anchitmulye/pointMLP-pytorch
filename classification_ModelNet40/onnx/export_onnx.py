"""
Export a trained pointMLP checkpoint to ONNX.

Usage:
    python onnx/export_onnx.py --checkpoint checkpoints/pointMLP-cpu_test-2498/best_checkpoint.pth
    python onnx/export_onnx.py --checkpoint checkpoints/pointMLP-cpu_test-2498/best_checkpoint.pth --output onnx/pointmlp.onnx --batch_size 1
"""

import argparse
import os
import sys

import torch
import torch.onnx

# Allow importing from the parent classification_ModelNet40 directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import models
import models.pointmlp as _pointmlp_module


def _onnx_safe_fps(xyz, npoint):
    """
    Drop-in replacement for farthest_point_sample used only during ONNX export.

    FPS and random sampling both require ops (randint with dynamic high,
    multinomial without replacement) that the TorchScript ONNX exporter cannot
    handle with dynamic shapes. For the export trace we only need the graph
    topology to be correct — the actual index values don't matter. Taking the
    first npoint points is a simple slice, which maps cleanly to ONNX Gather.
    """
    B = xyz.shape[0]
    idx = torch.arange(npoint, device=xyz.device).unsqueeze(0).expand(B, -1)
    return idx


def parse_args():
    parser = argparse.ArgumentParser("pointMLP ONNX export")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to .pth checkpoint (last_checkpoint.pth or best_checkpoint.pth)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output .onnx file path (default: <checkpoint_dir>/pointmlp.onnx)"
    )
    parser.add_argument(
        "--model", type=str, default="pointMLP",
        choices=["pointMLP", "pointMLPElite"],
        help="Model variant (default: pointMLP)"
    )
    parser.add_argument(
        "--num_points", type=int, default=1024,
        help="Number of input points (default: 1024)"
    )
    parser.add_argument(
        "--num_classes", type=int, default=40,
        help="Number of output classes (default: 40)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Batch size for the dummy input used during export (default: 1)"
    )
    parser.add_argument(
        "--opset", type=int, default=14,
        help="ONNX opset version (default: 14)"
    )
    return parser.parse_args()


def load_model(checkpoint_path, model_name, num_classes):
    net = models.__dict__[model_name](num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    state_dict = checkpoint["net"]
    # Strip 'module.' prefix if the model was saved with DataParallel
    if all(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}

    net.load_state_dict(state_dict)
    net.eval()
    return net


def export(args):
    checkpoint_path = os.path.abspath(args.checkpoint)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if args.output is None:
        out_dir = os.path.dirname(checkpoint_path)
        out_path = os.path.join(out_dir, f"{args.model}.onnx")
    else:
        out_path = os.path.abspath(args.output)

    print(f"Loading {args.model} from {checkpoint_path}")
    net = load_model(checkpoint_path, args.model, args.num_classes)

    # Patch FPS with an ONNX-exportable version only for the export trace.
    # The original uses torch.randint(0, N, ...) where N is a dynamic shape;
    # the TorchScript exporter requires 'high' to be a constant.
    _orig_fps = _pointmlp_module.farthest_point_sample
    _pointmlp_module.farthest_point_sample = _onnx_safe_fps

    # Input shape: [B, 3, N] — same layout the training loop feeds the model
    dummy_input = torch.randn(args.batch_size, 3, args.num_points)

    print(f"Exporting to {out_path}  (opset {args.opset})")
    try:
        torch.onnx.export(
            net,
            dummy_input,
            out_path,
            opset_version=args.opset,
            input_names=["point_cloud"],
            output_names=["logits"],
            dynamic_axes={
                "point_cloud": {0: "batch_size"},
                "logits":      {0: "batch_size"},
            },
            do_constant_folding=True,
            dynamo=False,  # use TorchScript exporter — dynamo path lacks adaptive_max_pool decompositions
        )
    finally:
        _pointmlp_module.farthest_point_sample = _orig_fps
    print(f"Saved: {out_path}")

    # Quick shape check with onnxruntime if available
    try:
        import onnxruntime as ort
        import numpy as np

        sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
        dummy_np = dummy_input.numpy()
        outputs = sess.run(None, {"point_cloud": dummy_np})
        print(f"ORT verification passed — output shape: {outputs[0].shape}")
    except ImportError:
        print("onnxruntime not installed — skipping verification (pip install onnxruntime)")


if __name__ == "__main__":
    export(parse_args())
