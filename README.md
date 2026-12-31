# LSTM Policy (Godot GDExtension)

A small C++ GDExtension for [Godot 4](https://godotengine.org) that runs the
neural-network policy of the reinforcement-learning agents in
[Raccoon Racing](https://github.com/manuu1311/RaccoonRacing).

## Performance

Local single inference step:

| Implementation | Time per step |
|---|---|
| GDScript | ~7.6 ms |
| C++ (this extension) | ~0.1 ms |

**≈70x speedup.**

## Network

```
obs (384) → Linear 256 + ReLU → Linear 256 + ReLU
          → LSTM (128) → Linear 128 + ReLU → Linear 8
```

Output heads (8 logits): throttle (3), steer (3), special (2).

## Usage

```gdscript
var agent := LSTMPolicy.new()
agent.load_weights("res://Assets/agents/racing_agent.bin")

var obs := PackedFloat32Array()   # 384 floats
var action := agent.act_from_obs(obs)            # greedy
var action2 := agent.sample_from_obs(obs, 0.75)  # sampled, special threshold 0.75
# -> {"throttle": 0..2, "steer": 0..2, "special": 0..1}

agent.reset_state()  # call when an episode / race restarts
```

| Method | Description |
|---|---|
| `load_weights(path) -> bool` | Loads a flat float32 weight file |
| `reset_state()` | Zeroes the LSTM hidden/cell state |
| `step(obs) -> PackedFloat32Array` | Raw 8 logits, advances the LSTM state |
| `act_continuous(obs)` | First 4 outputs clamped to [-1, 1] |
| `act_from_obs(obs, special_threshold = 0.5)` | Argmax per head |
| `sample_from_obs(obs, special_threshold = 0.5)` | Sample per head |

`special` is only chosen when its probability exceeds `special_threshold`
(in both the greedy and sampled variants).
Each agent needs its own instance. 

## Weight file format

Raw float32, in this order (PyTorch layout, LSTM gate order i, f, g, o):

`w0, b0, w1, b1, w_ih, w_hh, b_ih, b_hh, wd, bd, wa, ba`

## Installation

Copy `addons/lstm_policy/` into your project and restart Godot.
Prebuilt libraries: Windows x86_64, Linux x86_64, Android arm64.

For exports, add `*.bin` to *Filters to export non-resource files*
in the export preset, or the weights will not be packaged.

## Building

Requires Godot 4.6, [SCons](https://scons.org) and a C++ compiler.

```bash
git clone --recurse-submodules LINK_TO_THIS_REPO
scons platform=linux target=template_release
```

GitHub Actions builds all platforms (run the *make_build* workflow manually and
download the artifact).
