"""Export the fixed PyTorch graph to ONNX opset 11 and optionally ncnn."""

import argparse
from collections import Counter
import inspect
import io
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import torch

if __package__:
    from .model import IMAGE_SIZE, MobileNetV2DualHead, load_checkpoint, read_class_names
else:
    from model import IMAGE_SIZE, MobileNetV2DualHead, load_checkpoint, read_class_names


def remove_initializer_aliases(graph):
    # The legacy exporter often aliases equal BN-folded biases via Identity.
    # Materialize the initializer under each alias for older onnx2ncnn readers.
    weights = {item.name: item for item in graph.initializer}
    keep = []
    for node in graph.node:
        if node.op_type == "Identity" and node.input[0] in weights:
            weight = graph.initializer.add()
            weight.CopyFrom(weights[node.input[0]])
            weight.name = node.output[0]
            weights[weight.name] = weight
        else:
            keep.append(node)
    del graph.node[:]
    graph.node.extend(keep)


def export_onnx(model, num_classes, img_size=IMAGE_SIZE):
    import onnx

    options = dict(opset_version=11, do_constant_folding=True, input_names=["input"],
                   output_names=["cls_logits", "bbox_pred"])
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        options["dynamo"] = False
    buffer = io.BytesIO()
    model.cpu().eval()
    example = torch.zeros(1, 3, img_size, img_size)
    with torch.no_grad():
        torch.onnx.export(model, example, buffer, **options)
    buffer.seek(0)
    proto = onnx.load(buffer)
    remove_initializer_aliases(proto.graph)
    onnx.checker.check_model(proto)
    graph = proto.graph

    def signature(values):
        return [(value.name, [d.dim_value for d in value.type.tensor_type.shape.dim]) for value in values]

    if ([(op.domain, op.version) for op in proto.opset_import] != [("", 11)] or
            signature(graph.input) != [("input", [1, 3, 192, 192])] or
            signature(graph.output) != [("cls_logits", [1, num_classes]), ("bbox_pred", [1, 4])]):
        raise ValueError("ONNX opset、节点名或张量尺寸与部署契约不符")
    counts = Counter(node.op_type for node in graph.node)
    print("ONNX op             Count")
    for name, count in sorted(counts.items()):
        print(f"{name:<20}{count:5d}")
    extra = set(counts) - {"Conv", "BatchNormalization", "Relu", "Add", "Flatten", "Gemm", "Sigmoid"}
    producers = {output: node.op_type for node in graph.node for output in node.output}
    if extra or producers["bbox_pred"] != "Sigmoid" or producers["cls_logits"] != "Gemm":
        raise ValueError(f"ONNX 算子或输出层不符合部署契约: {counts}")
    return proto.SerializeToString()


def find_converter(explicit):
    for candidate in (explicit, os.getenv("ONNX2NCNN_BIN"), "onnx2ncnn"):
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        executable = shutil.which(str(path.resolve()) if path.is_file() else str(candidate))
        if executable:
            return executable
        if candidate == explicit:
            print(f"[WARN] 指定的 onnx2ncnn 不存在或不可执行，继续查找转换器: {candidate}")
    return None


def linux_path(path):
    value = path.as_posix()
    if len(value) > 2 and value[1:3] == ":/":
        return f"/mnt/{value[0].lower()}/{value[3:]}"
    return value


def find_pnnx():
    try:
        import pnnx
    except (ImportError, OSError):
        pass
    else:
        if callable(getattr(pnnx, "export", None)):
            return pnnx.export
    return shutil.which("pnnx") or shutil.which("pnnx", path=str(Path(sys.executable).parent))


def export_pnnx(converter, model, img_size, directory):
    pt = directory / "model.pt"
    model.cpu().eval()
    example = torch.zeros(1, 3, img_size, img_size)
    if callable(converter):
        converter(model, str(pt), example, fp16=False)
    else:
        torch.jit.trace(model, example).save(str(pt))
        subprocess.run([converter, pt.name, f"inputshape=[1,3,{img_size},{img_size}]", "fp16=0"],
                       cwd=directory, check=True)
    return pt.with_suffix(".ncnn.param"), pt.with_suffix(".ncnn.bin")


def check_param(path, rename=False):
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or lines[0].strip() != "7767517":
        raise RuntimeError("ncnn param 文件头无效")
    layer_count, blob_count = map(int, lines[1].split())
    mapping = {"in0": "input", "out0": "cls_logits", "out1": "bbox_pred"} if rename else {}
    tops = set()
    layers = 0
    for i in range(2, len(lines)):
        fields = lines[i].split()
        if not fields:
            continue
        # type name bottom_count top_count [bottoms...] [tops...] [params...]
        bottoms, outputs = map(int, fields[2:4])
        end = 4 + bottoms + outputs
        if min(bottoms, outputs) < 0 or len(fields) < end:
            raise RuntimeError(f"ncnn param 第 {i + 1} 行的 blob 数量无效")
        if rename:
            fields[4:end] = [mapping.get(name, name) for name in fields[4:end]]
            lines[i] = " ".join(fields)
        tops.update(fields[4 + bottoms:end])
        layers += 1
    if layers != layer_count or len(tops) != blob_count:
        raise RuntimeError("ncnn param 层数或 blob 数量与文件头不符")
    if not {"input", "cls_logits", "bbox_pred"} <= tops:
        raise RuntimeError("ncnn param 缺少约定的输入输出名称")
    if rename:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.no_grad()
def verify_ncnn(model, img_size, param, binary):
    try:
        import ncnn
    except ImportError:
        print("[INFO] 未安装 ncnn，跳过与 PyTorch 的数值对比")
        return

    net = ncnn.Net()
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.opt.use_fp16_packed = False
    if net.load_param(str(param)) != 0 or net.load_model(str(binary)) != 0:
        raise RuntimeError("ncnn 加载模型失败")
    sample = torch.randn(1, 3, img_size, img_size, generator=torch.Generator().manual_seed(42))
    expected = model.cpu().eval()(sample)
    extractor = net.create_extractor()
    if extractor.input("input", ncnn.Mat(sample[0].numpy()).clone()) != 0:
        raise RuntimeError("ncnn 输入 input 失败")
    errors = []
    for name, reference in zip(("cls_logits", "bbox_pred"), expected):
        status, output = extractor.extract(name)
        if status != 0:
            raise RuntimeError(f"ncnn 提取 {name} 失败")
        actual = torch.from_numpy(output.numpy()).flatten()
        if actual.numel() != reference.numel():
            raise RuntimeError(f"ncnn 输出 {name} 尺寸与 PyTorch 不一致")
        errors.append((actual - reference.flatten()).abs().max())
    max_error = torch.stack(errors).max().item()
    print(f"ncnn vs PyTorch max_abs_err={max_error:.8g}")
    if not max_error < 1e-2:
        raise AssertionError(f"ncnn 输出误差超限: {max_error} (要求 < 1e-2)")


def convert(model, img_size, onnx_path, param_path, bin_path, executable):
    pnnx_converter = None if executable else find_pnnx()
    if not executable and not pnnx_converter:
        print("[INFO] 未检测到 onnx2ncnn 或 pnnx，已完成 ONNX (opset=11) 导出与校验")
        print("WSL2/Ubuntu 在相同工作目录下执行：")
        print(shlex.join(["onnx2ncnn", *map(linux_path, (onnx_path, param_path, bin_path))]))
        return
    # Stage both outputs so stale files cannot make a failed conversion look valid.
    with tempfile.TemporaryDirectory(dir=param_path.parent.resolve()) as directory:
        if executable:
            param = Path(directory) / param_path.name
            binary = Path(directory) / bin_path.name
            subprocess.run([executable, str(onnx_path), str(param), str(binary)], check=True)
        else:
            print("[INFO] 未找到 onnx2ncnn，使用 pnnx (FP32) 转换")
            param, binary = export_pnnx(pnnx_converter, model, img_size, Path(directory))
        for path in (param, binary):
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"转换未生成有效的 {path.name}")
        check_param(param, rename=not executable)
        verify_ncnn(model, img_size, param, binary)
        param.replace(param_path)
        binary.replace(bin_path)
    for path in (param_path, bin_path):
        print(f"{path}: {path.stat().st_size:,} bytes")


def export_model(model, classes, img_size, out_dir, prefix="model", onnx2ncnn=None):
    data = export_onnx(model, classes, img_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path, param_path, bin_path = (out_dir / f"{prefix}.{ext}" for ext in ("onnx", "param", "bin"))
    onnx_path.write_bytes(data)
    print(f"{onnx_path}: {len(data):,} bytes, opset=11, num_classes={classes}")
    convert(model, img_size, onnx_path, param_path, bin_path, find_converter(onnx2ncnn))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dummy", action="store_true")
    source.add_argument("--ckpt", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--num-classes", type=int)
    parser.add_argument("--img-size", type=int, choices=[IMAGE_SIZE], default=IMAGE_SIZE)
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--prefix", default="model")
    parser.add_argument("--onnx2ncnn")
    args = parser.parse_args()
    if not args.prefix or Path(args.prefix).name != args.prefix or args.prefix in (".", ".."):
        parser.error("--prefix 只能是文件名前缀")
    names = read_class_names(args.labels) if args.labels else None
    if args.ckpt:
        model, state = load_checkpoint(args.ckpt, names)
        classes = state["num_classes"]
    else:
        classes = len(names) if names else (4 if args.num_classes is None else args.num_classes)
        model = MobileNetV2DualHead(classes)
    if args.num_classes is not None and args.num_classes != classes:
        parser.error("--num-classes 与标签或权重不一致")
    export_model(model, classes, args.img_size, args.out_dir, args.prefix, args.onnx2ncnn)


if __name__ == "__main__":
    main()
