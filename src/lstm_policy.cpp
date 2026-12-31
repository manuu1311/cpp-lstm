#include "lstm_policy.h"

#include <godot_cpp/classes/file_access.hpp>
#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/variant/utility_functions.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace godot;

static const int SPLITS[3] = { 3, 3, 2 };

static inline float sigmoidf(float v) { return 1.0f / (1.0f + std::exp(-v)); }

static inline float special_prob(const float *o) {
	return sigmoidf(o[1] - o[0]); // o points at the special slice (out + 6)
}

static void linear(const float *w, const float *b, const float *x, float *y,
				   int out_n, int in_n, bool relu) {
	for (int i = 0; i < out_n; i++) {
		float s = b[i];
		const float *row = w + (size_t)i * in_n;
		for (int j = 0; j < in_n; j++) {
			s += row[j] * x[j];
		}
		y[i] = relu ? std::max(s, 0.0f) : s;
	}
				   }

				   LSTMPolicy::LSTMPolicy() {
					   reset_state();
				   }

				   void LSTMPolicy::reset_state() {
					   std::fill(h, h + HID, 0.0f);
					   std::fill(c, c + HID, 0.0f);
				   }

				   bool LSTMPolicy::load_weights(const String &path) {
					   loaded = false;
					   Ref<FileAccess> f = FileAccess::open(path, FileAccess::READ);
					   if (f.is_null()) {
						   UtilityFunctions::push_error("Cannot open ", path);
						   return false;
					   }
					   PackedByteArray bytes = f->get_buffer(f->get_length());

					   const int64_t expected = (int64_t)(H * OBS + H) + (H * H + H) + (4 * HID * H) +
					   (4 * HID * HID) + 4 * HID + 4 * HID + (DEC * HID + DEC) + (OUT * DEC + OUT);

					   if (bytes.size() != expected * (int64_t)sizeof(float)) {
						   UtilityFunctions::push_error("Size mismatch: got ", bytes.size() / 4,
														" floats, expected ", expected);
						   return false;
					   }

					   const float *p = reinterpret_cast<const float *>(bytes.ptr());
					   auto take = [&p](std::vector<float> &dst, int n) {
						   dst.assign(p, p + n);
						   p += n;
					   };

					   take(w0, H * OBS);       take(b0, H);
					   take(w1, H * H);         take(b1, H);
					   take(w_ih, 4 * HID * H); take(w_hh, 4 * HID * HID);
					   take(b_ih, 4 * HID);     take(b_hh, 4 * HID);
					   take(wd, DEC * HID);     take(bd, DEC);
					   take(wa, OUT * DEC);     take(ba, OUT);

					   loaded = true;
					   reset_state();
					   return true;
				   }

				   void LSTMPolicy::step_raw(const float *obs) {
					   linear(w0.data(), b0.data(), obs, x0, H, OBS, true);
					   linear(w1.data(), b1.data(), x0, x1, H, H, true);

					   // LSTM, PyTorch gate order: i, f, g, o
					   for (int k = 0; k < 4 * HID; k++) {
						   float s = b_ih[k] + b_hh[k];
						   const float *wi = &w_ih[(size_t)k * H];
						   for (int j = 0; j < H; j++) s += wi[j] * x1[j];
						   const float *wh = &w_hh[(size_t)k * HID];
						   for (int j = 0; j < HID; j++) s += wh[j] * h[j];
						   gates[k] = s;
					   }
					   for (int j = 0; j < HID; j++) {
						   float gi = sigmoidf(gates[j]);
						   float gf = sigmoidf(gates[HID + j]);
						   float gg = std::tanh(gates[2 * HID + j]);
						   float go = sigmoidf(gates[3 * HID + j]);
						   c[j] = gf * c[j] + gi * gg;
						   h[j] = go * std::tanh(c[j]);
					   }

					   linear(wd.data(), bd.data(), h, d, DEC, HID, true);
					   linear(wa.data(), ba.data(), d, out, OUT, DEC, false);
				   }

				   PackedFloat32Array LSTMPolicy::step(const PackedFloat32Array &obs) {
					   PackedFloat32Array res;
					   if (!loaded) {
						   UtilityFunctions::push_error("LSTMPolicy: weights not loaded");
						   return res;
					   }
					   if (obs.size() != OBS) {
						   UtilityFunctions::push_error("LSTMPolicy: obs size must be ", OBS);
						   return res;
					   }
					   step_raw(obs.ptr());
					   res.resize(OUT);
					   std::memcpy(res.ptrw(), out, sizeof(float) * OUT);
					   return res;
				   }

				   PackedFloat32Array LSTMPolicy::act_continuous(const PackedFloat32Array &obs) {
					   PackedFloat32Array a;
					   if (!loaded || obs.size() != OBS) {
						   UtilityFunctions::push_error("LSTMPolicy: not loaded or bad obs size");
						   return a;
					   }
					   step_raw(obs.ptr());
					   for (int i = 0; i < OUT / 2; i++) {
						   a.append(std::clamp(out[i], -1.0f, 1.0f));
					   }
					   return a;
				   }

				   Dictionary LSTMPolicy::act_from_obs(const PackedFloat32Array &obs, float special_threshold) {
					   Dictionary r;
					   if (!loaded || obs.size() != OBS) {
						   UtilityFunctions::push_error("LSTMPolicy: not loaded or bad obs size");
						   return r;
					   }
					   step_raw(obs.ptr());
					   int res[3];
					   int s = 0;
					   for (int g = 0; g < 3; g++) {
						   int best = 0;
						   for (int i = 0; i < SPLITS[g]; i++) {
							   if (out[s + i] > out[s + best]) best = i;
						   }
						   res[g] = best;
						   s += SPLITS[g];
					   }
					   res[2] = special_prob(out + 6) > special_threshold ? 1 : 0;
					   r["throttle"] = res[0];
					   r["steer"] = res[1];
					   r["special"] = res[2];
					   return r;
				   }

				   Dictionary LSTMPolicy::sample_from_obs(const PackedFloat32Array &obs, float special_threshold) {
					   Dictionary r;
					   if (!loaded || obs.size() != OBS) {
						   UtilityFunctions::push_error("LSTMPolicy: not loaded or bad obs size");
						   return r;
					   }
					   step_raw(obs.ptr());
					   int res[3];
					   int s = 0;
					   for (int g = 0; g < 3; g++) {
						   int n = SPLITS[g];
						   float mx = out[s];
						   for (int i = 0; i < n; i++) mx = std::max(mx, out[s + i]);
						   float exps[3], total = 0.0f;
						   for (int i = 0; i < n; i++) {
							   exps[i] = std::exp(out[s + i] - mx);
							   total += exps[i];
						   }
						   float rv = (float)UtilityFunctions::randf() * total;
						   int pick = n - 1;
						   for (int i = 0; i < n; i++) {
							   rv -= exps[i];
							   if (rv <= 0.0f) { pick = i; break; }
						   }
						   res[g] = pick;
						   s += n;
					   }
					   res[2] = special_prob(out + 6) > special_threshold ? 1 : 0;
					   r["throttle"] = res[0];
					   r["steer"] = res[1];
					   r["special"] = res[2];
					   return r;
				   }

				   void LSTMPolicy::_bind_methods() {
					   ClassDB::bind_method(D_METHOD("reset_state"), &LSTMPolicy::reset_state);
					   ClassDB::bind_method(D_METHOD("load_weights", "path"), &LSTMPolicy::load_weights);
					   ClassDB::bind_method(D_METHOD("step", "obs"), &LSTMPolicy::step);
					   ClassDB::bind_method(D_METHOD("act_continuous", "obs"), &LSTMPolicy::act_continuous);
					   ClassDB::bind_method(D_METHOD("act_from_obs", "obs", "special_threshold"), &LSTMPolicy::act_from_obs, DEFVAL(0.5f));
					   ClassDB::bind_method(D_METHOD("sample_from_obs", "obs", "special_threshold"), &LSTMPolicy::sample_from_obs, DEFVAL(0.5f));
				   }
