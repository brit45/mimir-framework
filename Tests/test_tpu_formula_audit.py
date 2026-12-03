#!/usr/bin/env python3
"""Independent formula/gradient checks for the TPU worker, executed on JAX CPU.

This verifies the worker's arithmetic and never claims physical TPU execution.
The argument is the native Mimir RuntimeTest.TpuCpuFixture executable.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mimir_formula_worker", ROOT / "src/runtimes/tpu/worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

with tempfile.TemporaryDirectory(prefix="mimir-tpu-formulas-") as temporary:
    target = Path(temporary) / "fixture.json"
    subprocess.run([sys.argv[1], str(target)], check=True)
    fixture = json.loads(target.read_text())
BASE = next(case["layer"] for case in fixture if case["layer"]["type"] == "Linear")


def layer(kind, **fields):
    return dict(BASE, type=kind, **fields)


def compare(actual, expected, label, atol=2e-5, rtol=2e-4):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape or not np.all(np.isfinite(actual)) or not np.allclose(actual, expected, atol=atol, rtol=rtol):
        raise AssertionError(f"{label}: actual={actual}, expected={expected}")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def recurrent_oracle(kind, x, weights, steps=4, inputs=2, hidden=3):
    gates = {"RNN": 1, "GRU": 3, "LSTM": 4}[kind]
    split = gates * hidden * inputs
    recurrent_end = split + gates * hidden * hidden
    wi = weights[:split].reshape(gates * hidden, inputs)
    wh = weights[split:recurrent_end].reshape(gates * hidden, hidden)
    bi = weights[recurrent_end:recurrent_end + gates * hidden]
    bh = weights[recurrent_end + gates * hidden:]
    previous = np.zeros(hidden)
    cell = np.zeros(hidden)
    result = []
    for row in x.reshape(steps, inputs):
        projected = wi @ row + bi
        recurrent = wh @ previous + bh
        if kind == "RNN":
            state = np.tanh(projected + recurrent)
        elif kind == "GRU":
            reset = sigmoid(projected[:hidden] + recurrent[:hidden])
            update = sigmoid(projected[hidden:2 * hidden] + recurrent[hidden:2 * hidden])
            candidate = np.tanh(projected[2 * hidden:] + wh[2 * hidden:] @ (reset * previous) + bh[2 * hidden:])
            state = (1 - update) * candidate + update * previous
        else:
            ingate, forget, candidate, outgate = np.split(projected + recurrent, 4)
            cell = sigmoid(forget) * cell + sigmoid(ingate) * np.tanh(candidate)
            state = sigmoid(outgate) * np.tanh(cell)
        result.append(state)
        previous = state
    return np.asarray(result).ravel()


def gradients(config, inputs, weights, training=True, expected=None, check_parameters=True):
    arrays = tuple(jnp.asarray(x, dtype=jnp.float32) for x in inputs)
    weights = jnp.asarray(weights, dtype=jnp.float32)
    noise = jnp.zeros_like(arrays[0])
    forward = jax.jit(lambda xs, w: worker.forward(xs, w, config, training, noise, False)[0])
    output = forward(arrays, weights)
    upstream = jnp.asarray(np.sin(np.arange(output.size) * 0.63 + 0.2), dtype=jnp.float32)
    backward = jax.jit(lambda xs, w: worker.backward(xs, w, (upstream,), forward(xs, w), jnp.empty((0,), jnp.float32), config, training))
    gx, gw = backward(arrays, weights)
    if expected is not None:
        compare(output, expected, config["type"] + " independent forward")
    epsilon = 0.002
    owned = [np.asarray(x, dtype=np.float32).copy() for x in arrays]
    parameter = np.asarray(weights).copy()

    def loss():
        value = forward(tuple(jnp.asarray(x) for x in owned), jnp.asarray(parameter))
        return float(np.dot(np.asarray(value, dtype=np.float64), np.asarray(upstream, dtype=np.float64)))

    for index, values in enumerate(owned + ([parameter] if check_parameters else [])):
        actual = np.asarray(gx[index]) if index < len(owned) else np.asarray(gw)
        numerical = np.zeros(values.size)
        for coordinate in range(values.size):
            before = float(values[coordinate])
            values[coordinate] = before + epsilon
            plus = loss()
            values[coordinate] = before - epsilon
            minus = loss()
            values[coordinate] = before
            numerical[coordinate] = (plus - minus) / (2 * epsilon)
        compare(actual, numerical, f"{config['type']} finite differences input/parameter {index}", atol=0.002, rtol=0.006)
    return np.asarray(output), gx, np.asarray(gw)


for kind in ["BatchNorm1d", "BatchNorm2d", "LayerNorm", "RMSNorm", "GroupNorm", "InstanceNorm2d"]:
    for epsilon in [-1.0, float("nan"), float("inf")]:
        try:
            worker.normalize(jnp.array([1.0, 2.0]), jnp.empty((0,), jnp.float32), layer(kind, eps=epsilon), False)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kind} accepted invalid epsilon {epsilon}")

# Closed form independent of both native CPU and the worker's own autodiff.
config = layer("LogSoftmax", shape=[2, 2], axis=-1)
x = jnp.zeros((4,), jnp.float32)
go = jnp.array([1.0, 0.0, 0.0, -2.0], jnp.float32)
gx, _ = worker.backward((x,), jnp.empty((0,), jnp.float32), (go,), x, jnp.empty((0,), jnp.float32), config, True)
compare(gx[0], [0.5, -0.5, 1.0, -1.0], "LogSoftmax exact adjoint")

for kind in ["RNN", "GRU", "LSTM"]:
    config = layer(kind, seq_len=4, in_features=2, out_features=3, use_bias=True)
    count = {"RNN": 1, "GRU": 3, "LSTM": 4}[kind] * (6 + 9 + 6)
    weights = 0.35 * np.sin(np.arange(count) * 0.47 + 0.3)
    x = 0.6 * np.cos(np.arange(8) * 0.39)
    gradients(config, [x], weights, expected=recurrent_oracle(kind, x, weights))

config = layer("BatchNorm2d", in_channels=2, input_height=1, input_width=2,
               affine=True, use_bias=True, track_running_stats=True,
               running_mean=[0.7, -0.2], running_var=[1.3, 0.4])
x = np.array([0.1, 0.5, -0.3, 0.8, 0.2, 0.9, -0.4, 0.6])
weights = np.array([1.2, 0.8, 0.1, -0.2])
expected = (((x.reshape(2, 2, 2) - np.array([0.7, -0.2])[None, :, None]) /
             np.sqrt(np.array([1.3, 0.4])[None, :, None] + config["eps"])) *
            weights[:2][None, :, None] + weights[2:][None, :, None]).ravel()
gradients(config, [x], weights, training=False, expected=expected)
gradients(config, [x], weights, training=True)

config = layer("GroupNorm", in_channels=4, input_height=1, input_width=2,
               num_groups=2, affine=True, use_bias=True)
x = 0.6 * np.sin(np.arange(24) * 0.29 + 0.3)
weights = np.array([1.2, 0.8, 0.9, 1.1, 0.1, -0.2, 0.05, 0.3])
grouped = x.reshape(3, 2, 4)
centered = grouped - grouped.mean(axis=-1, keepdims=True)
expected = (centered / np.sqrt(np.mean(centered ** 2, axis=-1, keepdims=True) + config["eps"])).reshape(3, 4, 2)
expected = (expected * weights[:4][None, :, None] + weights[4:][None, :, None]).ravel()
gradients(config, [x], weights, expected=expected)

config = layer("InstanceNorm2d", in_channels=2, input_height=1, input_width=3,
               affine=True, use_bias=False, eps=0.0)
_, _, gw = gradients(config, [[0.1, -0.3, 0.7, 0.2, -0.4, 0.9]], [1.2, 0.8, 0.3, -0.1])
compare(worker.bias_gradient(jnp.asarray(gw), config), gw[2:], "InstanceNorm beta mirror with use_bias false")

for kind in ["SelfAttention", "CrossAttention"]:
    config = layer(kind, seq_len=3, embed_dim=4, in_features=4, num_heads=2, causal=True, use_bias=True)
    weights = 0.2 * np.sin(np.arange(80 if kind == "SelfAttention" else 68) * 0.31)
    xs = [0.4 * np.cos(np.arange(12) * 0.19)]
    if kind == "CrossAttention":
        xs.append(0.5 * np.sin(np.arange(20) * 0.23))
    gradients(config, xs, weights)

config = layer("SelfAttention", seq_len=2, embed_dim=1, in_features=1,
               num_heads=1, causal=True, use_bias=False)
xs = (jnp.array([1.0, 2.0], jnp.float32),)
weights = jnp.array([1.0, -1e10, 1.0, 1.0], jnp.float32)
output = worker.forward(xs, weights, config, False, jnp.zeros_like(xs[0]), False)[0]
compare(output, [1.0, 1.0], "Causal attention excludes future keys below -1e9")

config = layer("RMSNorm", in_features=3, affine=True, use_bias=True)
_, _, gw = gradients(config, [[0.4, -0.3, 1.2, -0.8, 0.2, 0.7]], [0.8, 1.2, 1.1, 0.3, 0.4, 0.5])
compare(gw[3:], np.zeros(3), "RMSNorm does not invent beta gradients")

config = layer("GELU")
x = jnp.array([-1e20, -20.0, -10.0, 10.0, 20.0, 1e20], jnp.float32)
y = worker.forward((x,), jnp.empty((0,), jnp.float32), config, True, jnp.zeros_like(x), False)[0]
gx, _ = worker.backward((x,), jnp.empty((0,), jnp.float32), (jnp.ones_like(x),), y, jnp.empty((0,), jnp.float32), config, True)
compare(gx[0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], "GELU finite saturated derivatives")

config = layer("Divide")
xs = (jnp.array([1e-8, -2e-8], jnp.float32), jnp.array([2e-10, -3e-10], jnp.float32))
gx, _ = worker.backward(xs, jnp.empty((0,), jnp.float32), (jnp.ones((2,), jnp.float32),), xs[0], jnp.empty((0,), jnp.float32), config, True)
compare(gx[1], [0.0, 0.0], "Divide denominator derivative inside constant clamp")

print("TPU_FORMULA_CPU_REFERENCE_OK: exact oracles, numerical gradients, recurrence, attention, inference and saturated tails", file=sys.stderr)
