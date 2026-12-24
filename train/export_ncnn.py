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
    extra = set(counts) - {"Conv", "BatchNormalization", "Relu", "Flatten", "Gemm", "Sigmoid"}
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
            raise FileNotFoundError(f"指定的 onnx2ncnn 不存在或不可执行: {candidate}")
    return None


def linux_path(path):
    value = path.as_posix()
    if len(value) > 2 and value[1:3] == ":/":
        return f"/mnt/{value[0].lower()}/{value[3:]}"
    return value


def convert(onnx_path, param_path, bin_path, executable):
    if not executable:
        print("[INFO] 未在 PATH 中检测到 onnx2ncnn，已完成 ONNX (opset=11) 导出与校验")
        print("WSL2/Ubuntu 在相同工作目录下执行：")
        print(shlex.join(["onnx2ncnn", *map(linux_path, (onnx_path, param_path, bin_path))]))
        return
    # Stage both outputs so stale files cannot make a failed conversion look valid.
    with tempfile.TemporaryDirectory(dir=param_path.parent) as directory:
        param = Path(directory) / param_path.name
        binary = Path(directory) / bin_path.name
        subprocess.run([executable, str(onnx_path), str(param), str(binary)], check=True)
        for path in (param, binary):
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"转换未生成有效的 {path.name}")
        tokens = param.read_text(encoding="utf-8").split()
        if not tokens or tokens[0] != "7767517" or not {"input", "cls_logits", "bbox_pred"} <= set(tokens):
            raise RuntimeError("ncnn param 缺少有效文件头或约定的输入输出名称")
        param.replace(param_path)
        binary.replace(bin_path)
    for path in (param_path, bin_path):
        print(f"{path}: {path.stat().st_size:,} bytes")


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
    data = export_onnx(model, classes, args.img_size)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path, param_path, bin_path = (args.out_dir / f"{args.prefix}.{ext}"
                                       for ext in ("onnx", "param", "bin"))
    onnx_path.write_bytes(data)
    print(f"{onnx_path}: {len(data):,} bytes, opset=11, num_classes={classes}")
    convert(onnx_path, param_path, bin_path, find_converter(args.onnx2ncnn))


if __name__ == "__main__":
    main()
