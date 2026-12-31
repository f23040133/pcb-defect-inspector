"""ONNX export for the transparent reference-difference detector."""

from __future__ import annotations

from pathlib import Path


def export_reference_detector_onnx(output_path: Path, opset: int = 17) -> Path:
    """Export an ONNX graph computing smoothed heatmap and top-k anomaly score.

    Matches :func:`pcb_defect_inspector.detector.inspect_against_reference`:
    RMS RGB difference -> 5x5 edge-padded box blur (AveragePool) -> scale by
    1.8 -> clip to [0, 1] -> mean of the ``min(256, H*W)`` largest pixels.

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
    # Edge-pad 2 pixels on top, left, bottom, right for a 5x5 box blur (radius=2).
    pads = helper.make_tensor("blur_pads", TensorProto.INT64, [8], [0, 0, 2, 2, 0, 0, 2, 2])
    scale = helper.make_tensor("scale", TensorProto.FLOAT, [1], [1.8])
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [1], [0.0])
    one = helper.make_tensor("one", TensorProto.FLOAT, [1], [1.0])
    max_k = helper.make_tensor("max_k", TensorProto.INT64, [1], [256])
    shape_1d = helper.make_tensor("shape_1d", TensorProto.INT64, [1], [1])
    squeeze_axes = helper.make_tensor("squeeze_axes", TensorProto.INT64, [1], [1])

    nodes = [
        helper.make_node("Sub", ["image", "reference"], ["difference"]),
        helper.make_node("Mul", ["difference", "difference"], ["squared"]),
        helper.make_node(
            "ReduceMean", ["squared"], ["mean_squared"], axes=[1], keepdims=1
        ),
        helper.make_node("Sqrt", ["mean_squared"], ["rms_difference"]),
        helper.make_node(
            "Pad", ["rms_difference", "blur_pads"], ["padded_rms"], mode="edge"
        ),
        helper.make_node(
            "AveragePool",
            ["padded_rms"],
            ["blurred"],
            kernel_shape=[5, 5],
            strides=[1, 1],
        ),
        helper.make_node("Mul", ["blurred", "scale"], ["scaled"]),
        helper.make_node("Clip", ["scaled", "zero", "one"], ["heatmap"]),
        helper.make_node("Flatten", ["heatmap"], ["flat"], axis=1),
        # Guard TopK for tiny images where H*W < 256.
        helper.make_node("Size", ["flat"], ["num_pixels_scalar"]),
        helper.make_node("Reshape", ["num_pixels_scalar", "shape_1d"], ["num_pixels"]),
        helper.make_node("Min", ["num_pixels", "max_k"], ["topk"]),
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
        initializer=[pads, scale, zero, one, max_k, shape_1d, squeeze_axes],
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
