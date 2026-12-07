"""Phase 0, step 1: export the folded hdfyer-2x-s-r2 to LiteRT (.tflite), static shapes, FP32 and FP16.

    1x3x256x256    a test tile
    1x3x1400x876   a screenful: its 2x output is 1752x2800, the Tab S10+'s display in portrait

Same interface as production's network: NCHW, RGB, float in [0, 1] in and out (production clamps and rounds the
output itself; hdfyer.digest.engine). The model is loaded through spandrel and folded with
hdfyer.digest.model.fold_reparam, in FP32 on the CPU.

Route: litert-torch (formerly ai-edge-torch). If that fails: torch -> ONNX -> onnx2tf (--route onnx2tf forces it).
Three variants of the final pixel shuffle (x2), all exact:
    (plain)  litert-torch's own rank-4 rewrite of PixelShuffle: RESHAPE/TRANSPOSE with batch and channel folded
             together (tensors like 3x2x2x65536 at 256x256). NCHW in and out.
    _tconv   a 2x2 stride-2 transposed convolution with fixed one-hot weights, one group per colour: a single
             TRANSPOSE_CONV, batch 1 throughout. Same output (each output pixel is one input value times 1.0).
             NCHW in and out.
    _v2      NHWC in and out (no layout TRANSPOSE at either end) and the shuffle as one native DEPTH_TO_SPACE.
             The upsampler conv's output channels are reordered from PixelShuffle's (c, i, j) to DEPTH_TO_SPACE's
             (i, j, c), an exact reindexing of its weights. Every tensor is batch 1, and there is no TRANSPOSE or
             RESHAPE anywhere in the graph. Built for the GPU delegate: on the tablet the plain variant failed in
             OpenGL with "Batch size mismatch, expected 1 but got 3", _tconv with "No shader implementation for
             transpose".

FP16 = the FP32 graph with its weights cast to float16 (ai_edge_quantizer FLOAT_CASTING, weight-only): half the
size; on the GPU delegate the arithmetic precision is chosen at run time (benchmark_model --gpu_precision_loss_allowed).

    python export/export_tflite.py                  -> outputs/models/*.tflite + manifest.json
    python export/export_tflite.py --variants v2    -> only the _v2 files (the manifest keeps the others' entries)
    python export/export_tflite.py --variants v2 --shapes 384x720 384x800 384x876
                                                    -> other static shapes (input rows x columns); the app's strip
                                                       heights x width buckets
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

SHAPES = {"256x256": (1, 3, 256, 256), "1400x876": (1, 3, 1400, 876)}


def parse_shapes(tags):
    """["384x800", ...] -> {"384x800": (1, 3, 384, 800), ...}; None -> SHAPES."""
    if not tags:
        return SHAPES
    out = {}
    for t in tags:
        h, w = (int(v) for v in t.split("x"))
        out[t] = (1, 3, h, w)
    return out
NAME = "hdfyer-2x-s-r2"
VARIANTS = ("", "_tconv", "_v2", "_v2raw")
CHANNEL_LAST = {"_v2", "_v2raw"}  # variants whose .tflite takes and returns NHWC
# _v2raw: v2 without its final DEPTH_TO_SPACE. Output: the upsampler conv's 12 channels per input pixel, already in
# DEPTH_TO_SPACE order ((i*2 + j)*3 + c for output pixel (2y + i, 2x + j), colour c); the caller interleaves them.
# For the MediaTek NPU, whose compiler leaves DEPTH_TO_SPACE to the CPU.


class ShuffleAsTransposedConv:
    """Builds an nn.ConvTranspose2d equal to nn.PixelShuffle(r) on C*r*r channels: input channel c*r*r + i*r + j goes
    to output channel c at offset (i, j) of each r x r output block."""

    @staticmethod
    def make(channels_out, r):
        import torch
        conv = torch.nn.ConvTranspose2d(channels_out * r * r, channels_out, r, stride=r, groups=channels_out, bias=False)
        w = torch.zeros_like(conv.weight)          # (C*r*r, 1, r, r)
        for c in range(channels_out):
            for i in range(r):
                for j in range(r):
                    w[c * r * r + i * r + j, 0, i, j] = 1.0
        conv.weight.data.copy_(w)
        conv.weight.requires_grad_(False)
        return conv.eval()


def with_tconv_shuffle(model):
    """A copy of the model whose upsampler's PixelShuffle is the equivalent transposed convolution."""
    import copy, torch
    m = copy.deepcopy(model)
    conv, shuffle = m.upsampler[0], m.upsampler[1]
    r = shuffle.upscale_factor
    m.upsampler[1] = ShuffleAsTransposedConv.make(conv.out_channels // (r * r), r)
    x = torch.rand(1, 3, 64, 48)
    assert torch.equal(m(x), model(x)), "transposed-conv shuffle differs from PixelShuffle"
    return m


_d2s_registered = False


def register_depth_to_space():
    """Registers torch.ops.hdfyer.depth_to_space (NHWC, TFLite's channel order) and lowers it straight to TFL's
    DEPTH_TO_SPACE, the way litert-torch's own torch_tfl ops are lowered (a StableHLO custom_call named after the
    TFL op, which the converter turns into that builtin)."""
    global _d2s_registered
    if _d2s_registered:
        return
    import torch
    from litert_converter.mlir import ir
    from litert_torch.backend.experimental.torch_tfl._lowerings import _ir_operation
    from litert_torch.backend.lowerings import registry, utils as lowering_utils

    @torch.library.custom_op("hdfyer::depth_to_space", mutates_args=())
    def depth_to_space(x: torch.Tensor, block_size: int) -> torch.Tensor:
        # out[n, h*r + i, w*r + j, c] = x[n, h, w, (i*r + j)*C + c]
        n, h, w, c = x.shape
        r = block_size
        return (x.reshape(n, h, w, r, r, c // (r * r)).permute(0, 1, 3, 2, 4, 5)
                .reshape(n, h * r, w * r, c // (r * r)).clone())

    @depth_to_space.register_fake
    def _(x, block_size):
        n, h, w, c = x.shape
        return x.new_empty(n, h * block_size, w * block_size, c // (block_size * block_size))

    @registry.lower(torch.ops.hdfyer.depth_to_space.default)
    def _(lctx, x, block_size):
        return _ir_operation("tfl.depth_to_space", results=lowering_utils.node_meta_to_ir_types(lctx.node),
                             operands=[x], attributes={"block_size": ir.IntegerAttr.get(ir.IntegerType.get_signless(32),
                                                                                         block_size)})
    _d2s_registered = True


def with_depth_to_space_nhwc(model, keep_shuffle=True):
    """A copy of the model that takes and returns NHWC and ends in DEPTH_TO_SPACE instead of PixelShuffle. Inside,
    the network is still written NCHW; the converter cancels the permutes around DEPTH_TO_SPACE against its own
    NHWC layout, and to_channel_last_io's against the ones at the inputs and outputs, so none are left in the graph."""
    import copy, torch
    import litert_torch
    register_depth_to_space()

    class DepthToSpace(torch.nn.Module):
        def __init__(self, r):
            super().__init__()
            self.r = r

        def forward(self, x):
            return torch.ops.hdfyer.depth_to_space(x.permute(0, 2, 3, 1), self.r).permute(0, 3, 1, 2)

    m = copy.deepcopy(model)
    conv, shuffle = m.upsampler[0], m.upsampler[1]
    r = shuffle.upscale_factor
    c_out = conv.out_channels // (r * r)
    # PixelShuffle reads channel c*r*r + i*r + j for colour c at block offset (i, j); DEPTH_TO_SPACE reads (i*r + j)*C + c
    perm = [c * r * r + i * r + j for i in range(r) for j in range(r) for c in range(c_out)]
    conv.weight.data = conv.weight.data[perm].clone()
    if conv.bias is not None:
        conv.bias.data = conv.bias.data[perm].clone()
    m.upsampler[1] = DepthToSpace(r)
    x = torch.rand(1, 3, 64, 48)
    with torch.no_grad():
        d = (m(x) - model(x)).abs().max().item()
    assert d < 1e-5, f"DEPTH_TO_SPACE variant differs from PixelShuffle by {d}"
    if not keep_shuffle:
        m.upsampler[1] = torch.nn.Identity()       # the 12 conv channels, in DEPTH_TO_SPACE order
    return litert_torch.to_channel_last_io(m, args=[0], outputs=[0]).eval()


def nhwc(shape):
    n, c, h, w = shape
    return (n, h, w, c)


def load_model(folded_state=None):
    """r2 through spandrel, folded. folded_state: a checkpoint with "folded_state" (training/train/qat.py, QAT):
    weights for the FOLDED model under its module paths, loaded after folding (folding again would overwrite them)."""
    import torch
    from spandrel import ModelLoader
    from hdfyer.digest.model import fold_reparam
    d = ModelLoader().load_from_file(str(config.WEIGHTS))
    assert d.scale == 2, f"expected a 2x model, got {d.scale}x"
    model = d.model.float().eval()
    folded = fold_reparam(model)
    if folded_state:
        sd = torch.load(folded_state, map_location="cpu")["folded_state"]
        own = model.state_dict()
        unknown = sorted(set(sd) - set(own))
        assert not unknown, f"{folded_state}: weights for modules the model does not have: {unknown[:5]}"
        assert all(own[k].shape == v.shape for k, v in sd.items()), "shape mismatch"
        model.load_state_dict(sd, strict=False)
        print(f"loaded {len(sd)} folded tensors from {folded_state}")
    return model, folded


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export_litert_torch(model, shape, path):
    import torch
    import litert_torch
    edge = litert_torch.convert(model, (torch.rand(shape),))
    edge.export(str(path))


def export_onnx2tf(model, shape, path):
    import torch
    onnx_path = path.with_suffix(".onnx")
    torch.onnx.export(model, (torch.rand(shape),), str(onnx_path), opset_version=17, input_names=["input"],
                      output_names=["output"], dynamo=False)
    out_dir = path.parent / (path.stem + "_onnx2tf")
    subprocess.run(["onnx2tf", "-i", str(onnx_path), "-o", str(out_dir), "-kat", "input"], check=True)
    produced = out_dir / (onnx_path.stem + "_float32.tflite")
    produced.replace(path)


def fp16_from_fp32(fp32_path, fp16_path):
    from ai_edge_quantizer import quantizer, recipe_manager
    from ai_edge_quantizer.recipe import AlgorithmName, TFLOperationName
    rm = recipe_manager.RecipeManager()
    rm.add_weight_only_config(regex=".*", operation_name=TFLOperationName.ALL_SUPPORTED, num_bits=16,
                              algorithm_key=AlgorithmName.FLOAT_CASTING)
    qt = quantizer.Quantizer(str(fp32_path))
    qt.load_quantization_recipe(rm.get_quantization_recipe())
    qt.quantize().export_model(str(fp16_path), overwrite=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=["auto", "litert-torch", "onnx2tf"], default="auto")
    ap.add_argument("--variants", nargs="+", choices=[v.lstrip("_") or "plain" for v in VARIANTS],
                    default=[v.lstrip("_") or "plain" for v in VARIANTS])
    ap.add_argument("--shapes", nargs="+", help="HxW input shapes instead of the defaults (256x256, 1400x876)")
    ap.add_argument("--folded-state", help="QAT weights for the folded model (a QAT checkpoint, qat_best.pt)")
    ap.add_argument("--name", default=NAME, help="file name prefix (e.g. hdfyer-2x-s-qat for the QAT weights)")
    a = ap.parse_args()
    variants = [v for v in VARIANTS if (v.lstrip("_") or "plain") in a.variants]
    shapes = parse_shapes(a.shapes)
    config.check()
    config.MODELS_OUT.mkdir(parents=True, exist_ok=True)
    model, folded = load_model(a.folded_state)
    print(f"loaded {config.WEIGHTS.name}: {folded} convolutions folded, FP32 on CPU")
    import importlib.metadata as md
    versions = {p: md.version(p) for p in ("torch", "litert-torch", "ai-edge-litert", "ai-edge-quantizer", "spandrel")}
    manifest = config.MODELS_OUT / "manifest.json"
    files = json.load(open(manifest))["files"] if manifest.exists() else {}
    build = {"": lambda: model, "_tconv": lambda: with_tconv_shuffle(model), "_v2": lambda: with_depth_to_space_nhwc(model),
             "_v2raw": lambda: with_depth_to_space_nhwc(model, keep_shuffle=False)}
    models = {v: build[v]() for v in variants}
    for (tag, shape_nchw), var in [(t, v) for t in shapes.items() for v in variants]:
        model_v = models[var]
        shape = nhwc(shape_nchw) if var in CHANNEL_LAST else shape_nchw
        if var in CHANNEL_LAST and a.route == "onnx2tf":
            raise SystemExit("the _v2 variant needs litert-torch (its DEPTH_TO_SPACE lowering)")
        fp32 = config.MODELS_OUT / f"{a.name}_{tag}{var}_fp32.tflite"
        fp16 = config.MODELS_OUT / f"{a.name}_{tag}{var}_fp16.tflite"
        route = None
        t = time.time()
        if a.route in ("auto", "litert-torch"):
            try:
                export_litert_torch(model_v, shape, fp32); route = "litert-torch"
            except Exception as e:
                if a.route == "litert-torch" or var in CHANNEL_LAST:
                    raise
                print(f"litert-torch failed on {tag} ({type(e).__name__}: {e}); falling back to torch -> ONNX -> onnx2tf")
        if route is None:
            export_onnx2tf(model_v, shape, fp32); route = "onnx2tf"
        fp16_from_fp32(fp32, fp16)
        for p, prec in ((fp32, "fp32"), (fp16, "fp16")):
            _, c, h, w = shape_nchw
            files[p.name] = {"layout": "NHWC" if var in CHANNEL_LAST else "NCHW", "input_shape": list(shape),
                             "output_shape": ([1, h, w, c * 4] if var == "_v2raw" else [1, h * 2, w * 2, c]) if var in CHANNEL_LAST
                                             else [1, c, h * 2, w * 2],
                             "precision": prec, "route": route, "bytes": p.stat().st_size, "sha256": sha256(p),
                             "folded_state": a.folded_state,
                             "pixel_shuffle": {"": "litert-torch rank-4", "_tconv": "transposed conv",
                                               "_v2": "DEPTH_TO_SPACE", "_v2raw": "none (caller interleaves)"}[var]}
            print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB ({route}, {time.time() - t:.0f} s)")
    commit = subprocess.run(["git", "-C", str(config.TRAINING_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"source_weights": {"file": config.WEIGHTS.name, "sha256": sha256(config.WEIGHTS)},
               "commit": commit, "date": time.strftime("%Y-%m-%d %H:%M"),
               "interface": "RGB float32 in [0,1] in and out, NCHW or NHWC per file (layout); clamp/round outside the model",
               "folded_convolutions": folded, "versions": versions, "files": files},
              open(config.MODELS_OUT / "manifest.json", "w"), indent=1)
    print(f"wrote {config.MODELS_OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
