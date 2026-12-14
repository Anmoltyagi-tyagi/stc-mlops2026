"""Train, export and benchmark a compact AI4I MLP on a common encoded input."""

import json
from pathlib import Path
import time

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score, precision_recall_curve, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

DATA = Path("data/processed")
OUT = Path("outputs/assignment4")
TARGET = "Machine failure"
FEATURES = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
            "Torque [Nm]", "Tool wear [min]"]


def encode(frame):
    numerical = frame[FEATURES].to_numpy(dtype=np.float32)
    types = (frame["Type"].to_numpy()[:, None] == np.array(["H", "L", "M"])).astype(np.float32)
    return np.ascontiguousarray(np.column_stack((numerical, types)))


def export(pipeline, destination):
    scaler, mlp = pipeline.steps[0][1], pipeline.steps[1][1]
    nodes = [helper.make_node("Sub", ["features", "mean"], ["centered"]),
             helper.make_node("Div", ["centered", "scale"], ["scaled"])]
    weights = [numpy_helper.from_array(array.astype(np.float32), name)
               for name, array in [("mean", scaler.mean_), ("scale", scaler.scale_)]]
    input_name = "scaled"
    for index, (kernel, bias) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        w, b = f"W{index}", f"B{index}"
        weights.extend([numpy_helper.from_array(kernel.astype(np.float32), w),
                        numpy_helper.from_array(bias.astype(np.float32), b)])
        product, shifted = f"product{index}", f"shifted{index}"
        nodes.extend([helper.make_node("MatMul", [input_name, w], [product]),
                      helper.make_node("Add", [product, b], [shifted])])
        final = index == len(mlp.coefs_) - 1
        input_name = "probability" if final else f"relu{index}"
        nodes.append(helper.make_node("Sigmoid" if final else "Relu", [shifted], [input_name]))
    graph = helper.make_graph(
        nodes, "ai4i-small-mlp",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 8])],
        [helper.make_tensor_value_info("probability", TensorProto.FLOAT, [None, 1])],
        initializer=weights,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(onnx.shape_inference.infer_shapes(model), destination)


def runtime(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

    def predict(values):
        return session.run(["probability"], {"features": values})[0][:, 0]

    return predict


def profile(predict, values):
    for x in values[:50]:
        predict(x[None, :])
    durations = []
    for x in values[:1000]:
        started = time.perf_counter_ns()
        predict(x[None, :])
        durations.append((time.perf_counter_ns() - started) / 1e6)
    return {"calls": len(durations), "mean_ms": float(np.mean(durations)),
            "p95_ms": float(np.percentile(durations, 95))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, test = [pd.read_csv(DATA / f"{split}.csv") for split in ("train", "test")]
    x_fit, x_val, y_fit, y_val = train_test_split(
        encode(train), train[TARGET], test_size=.25, stratify=train[TARGET], random_state=7,
    )
    pipeline = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(48, 24), alpha=.01, random_state=7, max_iter=450,
        early_stopping=True, n_iter_no_change=30, validation_fraction=.15,
    ))
    pipeline.fit(x_fit, y_fit, mlpclassifier__sample_weight=compute_sample_weight("balanced", y_fit))
    precision, recall, thresholds = precision_recall_curve(y_val, pipeline.predict_proba(x_val)[:, 1])
    scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(scores)])
    original, fp32, int8 = [OUT / f"edge-{name}" for name in ("original.joblib", "fp32.onnx", "int8.onnx")]
    joblib.dump({"model": pipeline, "threshold": threshold}, original)
    export(pipeline, fp32)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    quant_ops = [node.op_type for node in onnx.load(int8).graph.node]
    assert quant_ops.count("MatMulInteger") == len(pipeline.steps[-1][1].coefs_)
    x_test = encode(test)
    assert len(x_test) >= 1000
    actual = test[TARGET]

    def predict_original(values):
        return pipeline.predict_proba(values)[:, 1]

    results, all_probs = [], []
    for name, path, predict in [
        ("Original sklearn", original, predict_original),
        ("FP32 ONNX", fp32, runtime(fp32)),
        ("Dynamic INT8 ONNX", int8, runtime(int8)),
    ]:
        probs = predict(x_test)
        labels = probs >= threshold
        results.append({"name": name, "bytes": path.stat().st_size, **profile(predict, x_test),
                        "f1": float(f1_score(actual, labels)),
                        "recall": float(recall_score(actual, labels)),
                        "missed_failures": int(((actual == 1) & ~labels).sum())})
        all_probs.append(probs)
    labels = [probs >= threshold for probs in all_probs]
    np.testing.assert_allclose(all_probs[0], all_probs[1], atol=2e-6, rtol=0)
    np.testing.assert_array_equal(labels[0], labels[1])
    report = {"test_rows": len(test), "positive_rows": int(actual.sum()), "threshold": threshold,
              "fp32_max_error": float(np.max(np.abs(all_probs[0] - all_probs[1]))),
              "fp32_label_mismatches": 0,
              "int8_label_mismatches": int(np.count_nonzero(labels[0] != labels[2])),
              "quantized_matmuls": quant_ops.count("MatMulInteger"), "models": results}
    (OUT / "edge.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
