"""ONNX export for the transparent reference-difference detector."""

from __future__ import annotations

from pathlib import Path


def export_reference_detector_onnx(output_path: Path, opset: int = 17) -> Path:
    """Export an ONNX graph computing heatmap and top-256 anomaly score.

    Inputs are float32 NCHW tensors in [0, 1] named ``image`` and
    ``reference``. Outputs are ``heatmap`` (NCHW, one channel) and ``score``
    (N). Box extraction remains a small host-side post-processing step.
    """

    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError as exc:
        raise RuntimeError(
            "Install optional dependencies with: pip install 'pcb-defect-inspector[onnx]'"
        ) from exc

    image = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, None, None])
    reference = helper.make_tensor_value_info(
        "reference", TensorProto.FLOAT, [1, 3, None, None]
    )
    heatmap = helper.make_tensor_value_info(
        "heatmap", TensorProto.FLOAT, [1, 1, None, None]
    )
    score = helper.make_tensor_value_info("score", TensorProto.FLOAT, [1])
    scale = helper.make_tensor("scale", TensorProto.FLOAT, [1], [1.8])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
    one = helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])
    topk = helper.make_tensor("topk", TensorProto.INT64, [1], [256])
    squeeze_axes = helper.make_tensor("squeeze_axes", TensorProto.INT64, [1], [1])

    nodes = [
        helper.make_node("Sub", ["image", "reference"], ["difference"]),
        helper.make_node("Mul", ["difference", "difference"], ["squared"]),
        helper.make_node(
            "ReduceMean", ["squared"], ["mean_squared"], axes=[1], keepdims=1
        ),
        helper.make_node("Sqrt", ["mean_squared"], ["rms_difference"]),
        helper.make_node("Mul", ["rms_difference", "scale"], ["scaled"]),
        helper.make_node("Clip", ["scaled", "zero", "one"], ["heatmap"]),
        helper.make_node("Flatten", ["heatmap"], ["flat"], axis=1),
        helper.make_node("TopK", ["flat", "topk"], ["top_values", "top_indices"], axis=1),
        helper.make_node(
            "ReduceMean", ["top_values"], ["score_2d"], axes=[1], keepdims=1
        ),
        helper.make_node("Squeeze", ["score_2d", "squeeze_axes"], ["score"]),
    ]
    graph = helper.make_graph(
        nodes,
        "pcb-reference-difference-detector",
        [image, reference],
        [heatmap, score],
        initializer=[scale, zero, one, topk, squeeze_axes],
    )
    model = helper.make_model(
        graph,
        producer_name="pcb-defect-inspector",
        opset_imports=[helper.make_opsetid("", opset)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output_path)
    return output_path
