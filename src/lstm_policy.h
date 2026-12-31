#pragma once

#include <godot_cpp/classes/ref_counted.hpp>
#include <godot_cpp/variant/dictionary.hpp>
#include <godot_cpp/variant/packed_float32_array.hpp>
#include <godot_cpp/variant/string.hpp>

#include <vector>

namespace godot {

	class LSTMPolicy : public RefCounted {
		GDCLASS(LSTMPolicy, RefCounted)

		static constexpr int OBS = 384;
		static constexpr int H = 256;
		static constexpr int HID = 128;
		static constexpr int DEC = 128;
		static constexpr int OUT = 8;

		std::vector<float> w0, b0, w1, b1, w_ih, w_hh, b_ih, b_hh, wd, bd, wa, ba;
		float h[HID];
		float c[HID];
		bool loaded = false;

		// scratch buffers (avoid allocating every step)
		float x0[H], x1[H], gates[4 * HID], d[DEC], out[OUT];

		void step_raw(const float *obs);

	protected:
		static void _bind_methods();

	public:
		LSTMPolicy();

		void reset_state();
		bool load_weights(const String &path);

		PackedFloat32Array step(const PackedFloat32Array &obs);
		PackedFloat32Array act_continuous(const PackedFloat32Array &obs);
		Dictionary act_from_obs(const PackedFloat32Array &obs, float special_threshold = 0.5f);
		Dictionary sample_from_obs(const PackedFloat32Array &obs, float special_threshold = 0.5f);
	};

} // namespace godot
