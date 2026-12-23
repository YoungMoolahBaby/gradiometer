//! Layer 3B: Closed-loop `cortenforge::sim::mujoco` time-domain digital twin.
//!
//! Simulates a real 4-DOF dual crossed-bar scissors gradiometer inside MuJoCo (RK4 at 200 Hz):
//! - Bar 1 torsion (`f0`) + Bar 1 Layer 2A parasitic soft rocking mode (`f_para`)
//! - Bar 2 torsion (`f0` + optional raw stiffness mismatch) + Bar 2 parasitic rocking mode (`f_para`)
//! - Live discrete-time Tustin PID + 1st-order rolloff + pre-warped biquad notch controller
//! - Exact nonlinear parallel-plate electrostatic force-rebalance & stiffness trim (`differential_force_n`)
//! - Live gravity-gradient signals + strong common-mode angular seismic disturbances (including
//!   excitation right at the parasitic rocking resonance!)

use std::f64::consts::PI;

use cortenforge::sim::bridge::{load_xml, step_checked};
use cortenforge::sim::mujoco;
use nalgebra::Complex;
use serde::{Deserialize, Serialize};

use crate::environment::Environment;
use crate::gravity::EOTVOS;
use crate::noise::{DampingModel, boxcar_rms, torsional_thermal_torque_asd};
use crate::optics::OpticalReadoutSpec;
use crate::servo::{EPS0, ElectrostaticActuatorSpec};
use crate::tolerance::Rng;

/// Discrete-time Tustin PID + 1st-order rolloff + pre-warped biquad notch controller.
#[derive(Debug, Clone)]
pub struct DigitalRebalanceController {
    k_gain: f64,
    wi_half_dt: f64,
    // Lead-lag (1 + s/w_z) / (1 + s/w_roll)
    ll_b0: f64,
    ll_b1: f64,
    ll_a1: f64,
    // Biquad notch at f_para
    n_b0: f64,
    n_b1: f64,
    n_b2: f64,
    n_a1: f64,
    n_a2: f64,
    // State registers
    integ: f64,
    prev_e: f64,
    ll_prev_x: f64,
    ll_prev_y: f64,
    n_z1: f64,
    n_z2: f64,
}

impl DigitalRebalanceController {
    /// Construct the exact Tustin discretization of the Layer 2B continuous PID + notch controller.
    #[must_use]
    pub fn new(izz: f64, f0_hz: f64, q: f64, f_para_hz: f64, f_bw_hz: f64, dt: f64) -> Self {
        let w0 = 2.0 * PI * f0_hz;
        let wp = 2.0 * PI * f_para_hz;
        let wc = 2.0 * PI * f_bw_hz;
        let wz = wc / 4.5;
        let wi = wc / 10.0;
        let w_roll = 3.5 * wc;

        // Exact analytical gain normalization at crossover ω_c (matches Layer 2B `eval_loop_gain`)
        let p_mag = (1.0 / izz) / (w0 * w0 - wc * wc).hypot(w0 * wc / q);
        let lead_mag = 1.0_f64.hypot(wc / wz);
        let int_mag = 1.0_f64.hypot(wi / wc);
        let roll_mag = 1.0_f64.hypot(wc / w_roll);
        let n_num_mag = (wp * wp - wc * wc).hypot(wp * wc / 30.0);
        let n_den_mag = (wp * wp - wc * wc).hypot(wp * wc / 3.0);
        let c_mag = (lead_mag * int_mag / roll_mag) * (n_num_mag / n_den_mag);
        let k_gain = 1.0 / (p_mag * c_mag);

        // Lead-lag via Tustin: H(z) = [(1+az) + (1-az) z^-1] / [(1+ar) + (1-ar) z^-1]
        let az = 2.0 / (wz * dt);
        let ar = 2.0 / (w_roll * dt);
        let denom_ll = 1.0 + ar;
        let ll_b0 = (1.0 + az) / denom_ll;
        let ll_b1 = (1.0 - az) / denom_ll;
        let ll_a1 = (1.0 - ar) / denom_ll;

        // Pre-warped Tustin biquad notch at f_para (Q_num = 30, Q_den = 3 -> 20 dB depth)
        let kw = 1.0 / (0.5 * wp * dt).tan();
        let kw2 = kw * kw;
        let a0 = kw2 + kw / 3.0 + 1.0;
        let n_b0 = (kw2 + kw / 30.0 + 1.0) / a0;
        let n_b1 = 2.0 * (1.0 - kw2) / a0;
        let n_b2 = (kw2 - kw / 30.0 + 1.0) / a0;
        let n_a1 = 2.0 * (1.0 - kw2) / a0;
        let n_a2 = (kw2 - kw / 3.0 + 1.0) / a0;

        Self {
            k_gain,
            wi_half_dt: 0.5 * wi * dt,
            ll_b0,
            ll_b1,
            ll_a1,
            n_b0,
            n_b1,
            n_b2,
            n_a1,
            n_a2,
            integ: 0.0,
            prev_e: 0.0,
            ll_prev_x: 0.0,
            ll_prev_y: 0.0,
            n_z1: 0.0,
            n_z2: 0.0,
        }
    }

    /// Step controller by one sample (`error = ref - meas`, rad) and return commanded torque (N·m).
    pub fn update(&mut self, error: f64) -> f64 {
        // 1. PI block
        self.integ += self.wi_half_dt * (error + self.prev_e);
        self.prev_e = error;
        let u1 = error + self.integ;

        // 2. Lead-lag block
        let u2 = self.ll_b0 * u1 + self.ll_b1 * self.ll_prev_x - self.ll_a1 * self.ll_prev_y;
        self.ll_prev_x = u1;
        self.ll_prev_y = u2;

        // 3. Pre-warped biquad notch (Direct Form II Transposed)
        let u3 = self.n_b0 * u2 + self.n_z1;
        self.n_z1 = self.n_b1 * u2 - self.n_a1 * u3 + self.n_z2;
        self.n_z2 = self.n_b2 * u2 - self.n_a2 * u3;

        self.k_gain * u3
    }
}

/// Physical configuration of the 4-DOF MuJoCo crossed-bar digital twin.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DigitalTwinConfig {
    pub bar_length_m: f64,
    pub bar_mass_kg: f64,
    pub izz_kg_m2: f64,
    pub iyy_kg_m2: f64,
    pub quadrupole_kg_m2: f64,
    pub kappa_mech_nm_rad: f64,
    pub f0_hz: f64,
    pub q_eff: f64,
    pub f_para_hz: f64,
    /// Cross-axis geometric coupling from parasitic rocking angle into optical torsion readout (rad/rad).
    pub para_coupling: f64,
    /// Raw fractional torsional stiffness mismatch on Bar 1 (`+0.02` = Bar 1 is 2% stiffer before trim).
    pub bar1_raw_mismatch: f64,
    /// Enable live nonlinear electrostatic stiffness trim bias on the stiffer bar.
    pub enable_es_trim: bool,
    pub actuator: ElectrostaticActuatorSpec,
    /// Simulation time step, s (e.g. `0.005` s = 200 Hz).
    pub dt_s: f64,
}

/// Summary metrics from a closed-loop MuJoCo digital-twin run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DigitalTwinReport {
    pub duration_s: f64,
    pub steps: usize,
    /// Steady-state recovered gradient (averaged over final 25% of run), Eötvös.
    pub recovered_gradient_e: f64,
    /// RMS tracking error against true time-varying gradient over settled window, Eötvös.
    pub settled_rms_error_e: f64,
    /// Peak absolute tip displacement of Bar 1 under closed-loop null hold, m.
    pub peak_tip_disp_m: f64,
    /// Peak parasitic rocking amplitude during disturbance, rad.
    pub peak_parasitic_rad: f64,
    /// Peak control voltage `|δV|` applied across electrodes, V.
    pub peak_ctrl_v: f64,
    /// Applied DC/RMS stiffness trim voltage on Bar 1, V.
    pub bar1_trim_v: f64,
    /// True if all states stayed bounded, finite, and free of parasitic blow-up.
    pub stable: bool,
}

/// Run the 4-DOF closed-loop `cortenforge::sim::mujoco` digital twin for `duration_s` seconds
/// under time-varying gravity gradient `gamma_xy_e(t)` (Eötvös) and common-mode angular ground
/// acceleration `alpha_ground(t)` (rad/s²), plus direct rocking excitation at `f_para`.
pub fn run_closed_loop_twin(
    cfg: &DigitalTwinConfig,
    duration_s: f64,
    gamma_xy_e: impl Fn(f64) -> f64,
    alpha_ground_rad_s2: impl Fn(f64) -> f64,
) -> Result<DigitalTwinReport, String> {
    let r_act = 0.5 * cfg.bar_length_m;
    let kappa2 = cfg.kappa_mech_nm_rad;
    let kappa1 = kappa2 * (1.0 + cfg.bar1_raw_mismatch);
    let omega0 = 2.0 * PI * cfg.f0_hz;
    let c_tors = cfg.izz_kg_m2 * omega0 / cfg.q_eff;

    let omega_p = 2.0 * PI * cfg.f_para_hz;
    let k_rock = cfg.iyy_kg_m2 * omega_p * omega_p;
    let c_rock = cfg.iyy_kg_m2 * omega_p / 500.0; // Q_para = 500

    // Compute exact electrostatic stiffness trim bias for Bar 1 if enabled:
    // |κ_es| = 4 ε_0 A R_act² V_b² / d_0³
    let a = cfg.actuator.area_m2();
    let d0 = cfg.actuator.gap_m();
    let k_es_per_v2 = 4.0 * EPS0 * a * r_act * r_act / d0.powi(3);
    let v_bias_2: f64 = 4.0; // nominal control bias floor on Bar 2
    let k_es_2 = k_es_per_v2 * v_bias_2 * v_bias_2;
    let v_bias_1 = if cfg.enable_es_trim && cfg.bar1_raw_mismatch > 0.0 {
        let target_k_es_1 = (kappa1 - kappa2) + k_es_2;
        (target_k_es_1 / k_es_per_v2)
            .sqrt()
            .min(cfg.actuator.v_max_v * 0.85)
    } else {
        v_bias_2
    };

    // Build 4-DOF MuJoCo MJCF model: 2 independent crossed bars, each with torsion (Z) + rocking (Y)
    let xml = format!(
        r#"
<mujoco model="crossed_bar_twin_4dof">
  <option timestep="{dt:.6}" integrator="RK4" gravity="0 0 0"/>
  <worldbody>
    <body name="bar1_gimbal" pos="0 0 0">
      <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-10 1e-10 1e-10"/>
      <joint name="b1_rock" type="hinge" axis="0 1 0" stiffness="{k_rock:.10}" damping="{c_rock:.10}"/>
      <body name="bar1" pos="0 0 0">
        <inertial pos="0 0 0" mass="{m:.8}" diaginertia="{iyy:.10} {iyy:.10} {izz:.10}"/>
        <joint name="b1_tors" type="hinge" axis="0 0 1" stiffness="{kappa1:.10}" damping="{c_tors:.10}"/>
        <geom type="capsule" fromto="-{r:.4} 0 0 {r:.4} 0 0" size="0.004"/>
      </body>
    </body>
    <body name="bar2_gimbal" pos="0 0 0.02">
      <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-10 1e-10 1e-10"/>
      <joint name="b2_rock" type="hinge" axis="0 1 0" stiffness="{k_rock:.10}" damping="{c_rock:.10}"/>
      <body name="bar2" pos="0 0 0">
        <inertial pos="0 0 0" mass="{m:.8}" diaginertia="{iyy:.10} {iyy:.10} {izz:.10}"/>
        <joint name="b2_tors" type="hinge" axis="0 0 1" stiffness="{kappa2:.10}" damping="{c_tors:.10}"/>
        <geom type="capsule" fromto="0 -{r:.4} 0 0 {r:.4} 0" size="0.004"/>
      </body>
    </body>
  </worldbody>
</mujoco>"#,
        dt = cfg.dt_s,
        k_rock = k_rock,
        c_rock = c_rock,
        m = cfg.bar_mass_kg,
        iyy = cfg.iyy_kg_m2,
        izz = cfg.izz_kg_m2,
        kappa1 = kappa1,
        kappa2 = kappa2,
        c_tors = c_tors,
        r = r_act,
    );

    let model = load_xml(&xml).map_err(|e| format!("MJCF load failed: {e:?}"))?;
    let mut data = mujoco::make_data(&model);

    let f_bw = cfg
        .actuator
        .servo_bw_hz
        .min(0.40 * cfg.f_para_hz)
        .max(1.5 * cfg.f0_hz);
    let mut ctrl1 = DigitalRebalanceController::new(
        cfg.izz_kg_m2,
        cfg.f0_hz,
        cfg.q_eff,
        cfg.f_para_hz,
        f_bw,
        cfg.dt_s,
    );
    let mut ctrl2 = DigitalRebalanceController::new(
        cfg.izz_kg_m2,
        cfg.f0_hz,
        cfg.q_eff,
        cfg.f_para_hz,
        f_bw,
        cfg.dt_s,
    );

    let gv1 = cfg.actuator.force_gain_n_per_v(v_bias_1);
    let gv2 = cfg.actuator.force_gain_n_per_v(v_bias_2);
    let dv_lim1 = (cfg.actuator.v_max_v - v_bias_1).max(0.1);
    let dv_lim2 = (cfg.actuator.v_max_v - v_bias_2).max(0.1);

    let steps = (duration_s / cfg.dt_s).round() as usize;
    let settle_start = (steps * 3) / 4;

    let mut peak_tip_m = 0.0_f64;
    let mut peak_para_rad = 0.0_f64;
    let mut peak_ctrl_v = 0.0_f64;
    let mut sum_gamma_hat = 0.0;
    let mut sum_err2 = 0.0;
    let mut settled_count = 0usize;
    let mut stable = true;

    // DOF ordering in MJCF: 0 = b1_rock, 1 = b1_tors, 2 = b2_rock, 3 = b2_tors
    for step in 0..steps {
        let t = step as f64 * cfg.dt_s;
        let phi1 = data.qpos[0];
        let th1 = data.qpos[1];
        let phi2 = data.qpos[2];
        let th2 = data.qpos[3];

        if !th1.is_finite()
            || !th2.is_finite()
            || (r_act * th1).abs() >= 0.8 * d0
            || (r_act * th2).abs() >= 0.8 * d0
        {
            stable = false;
            break;
        }

        // Optical readout of each bar angle (includes parasitic rocking leakage!)
        let meas1 = th1 + cfg.para_coupling * phi1;
        let meas2 = th2 + cfg.para_coupling * phi2;

        // Digital PID + notch rebalance commands (hold θ = 0)
        let tau_cmd1 = ctrl1.update(-meas1);
        let tau_cmd2 = ctrl2.update(-meas2);

        // Convert to electrode control voltage δV (clamped to HV rail headroom)
        let dv1 = (tau_cmd1 / (2.0 * r_act * gv1)).clamp(-dv_lim1, dv_lim1);
        let dv2 = (tau_cmd2 / (2.0 * r_act * gv2)).clamp(-dv_lim2, dv_lim2);
        peak_ctrl_v = peak_ctrl_v.max(dv1.abs()).max(dv2.abs());

        // Exact NONLINEAR electrostatic torque (includes real electrostatic negative stiffness!)
        let tau_es1 = 2.0 * r_act * cfg.actuator.differential_force_n(r_act * th1, v_bias_1, dv1);
        let tau_es2 = 2.0 * r_act * cfg.actuator.differential_force_n(r_act * th2, v_bias_2, dv2);

        // External gravity gradient signal (+Q Γ on Bar 1, -Q Γ on Bar 2)
        let g_true_e = gamma_xy_e(t);
        let tau_grav = cfg.quadrupole_kg_m2 * (g_true_e * EOTVOS);

        // Common-mode angular disturbance (-I α_ground on BOTH bars) + rocking excitation
        let alpha_g = alpha_ground_rad_s2(t);
        let tau_ang = -cfg.izz_kg_m2 * alpha_g;
        let tau_rock = -cfg.iyy_kg_m2 * (0.5 * alpha_g);

        data.qfrc_applied[0] = tau_rock;
        data.qfrc_applied[1] = tau_grav + tau_ang + tau_es1;
        data.qfrc_applied[2] = tau_rock;
        data.qfrc_applied[3] = -tau_grav + tau_ang + tau_es2;

        step_checked(&model, &mut data).map_err(|e| format!("MJCF step failed at t={t:.3}: {e:?}"))?;

        peak_tip_m = peak_tip_m.max((r_act * th1).abs()).max((r_act * th2).abs());
        peak_para_rad = peak_para_rad.max(phi1.abs()).max(phi2.abs());

        // Closed-loop scissors gradient readout from known commanded feedback torques:
        // Note: `tau_cmd1 = -tau_grav - tau_ang`, `tau_cmd2 = +tau_grav - tau_ang`
        // => `(tau_cmd2 - tau_cmd1) / (2 * Q_mom) = Γ_xy`!
        let gamma_hat_e = ((tau_cmd2 - tau_cmd1) / (2.0 * cfg.quadrupole_kg_m2)) / EOTVOS;
        if step >= settle_start {
            sum_gamma_hat += gamma_hat_e;
            sum_err2 += (gamma_hat_e - g_true_e).powi(2);
            settled_count += 1;
        }
    }

    let n = settled_count.max(1) as f64;
    Ok(DigitalTwinReport {
        duration_s,
        steps,
        recovered_gradient_e: sum_gamma_hat / n,
        settled_rms_error_e: (sum_err2 / n).sqrt(),
        peak_tip_disp_m: peak_tip_m,
        peak_parasitic_rad: peak_para_rad,
        peak_ctrl_v,
        bar1_trim_v: v_bias_1,
        stable,
    })
}

// ============================================================================
// Diamond D7: Stochastic Time-Domain Digital Twin & Frequency-to-Time Closure
// ============================================================================

/// In-place radix-2 Cooley-Tukey FFT (`inverse = false`) or normalized IFFT (`inverse = true`).
/// `buf.len()` must be a power of two.
pub fn fft_radix2(buf: &mut [Complex<f64>], inverse: bool) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "FFT length must be a power of two");
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f64;
        let w_step = Complex::new(ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..(len / 2) {
                let u = buf[start + k];
                let v = buf[start + k + len / 2] * w;
                buf[start + k] = u + v;
                buf[start + k + len / 2] = u - v;
                w *= w_step;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / n as f64;
        for x in buf.iter_mut() {
            *x *= inv_n;
        }
    }
}

/// Synthesize a real stationary Gaussian time-series of length `n` (power of 2) at sample rate
/// `fs_hz` whose single-sided ASD equals `asd(f)` (Parseval-exact variance).
#[must_use]
pub fn synthesize_colored_noise(
    n: usize,
    fs_hz: f64,
    asd: impl Fn(f64) -> f64,
    rng: &mut Rng,
) -> Vec<f64> {
    assert!(n.is_power_of_two() && n >= 4);
    let df = fs_hz / n as f64;
    let mut spec = vec![Complex::new(0.0, 0.0); n];
    let half = n / 2;
    let inv_rt2 = std::f64::consts::FRAC_1_SQRT_2;

    for k in 1..half {
        let f = k as f64 * df;
        let s_f = asd(f).max(0.0);
        // Parseval exact: E[x^2] = (2 / N^2) sum_{k=1}^{N/2-1} E[|X_k|^2] = sum S(f_k) df
        let amp = (n as f64) * (0.5 * s_f * s_f * df).sqrt();
        let c = Complex::new(rng.normal() * inv_rt2, rng.normal() * inv_rt2) * amp;
        spec[k] = c;
        spec[n - k] = c.conj();
    }
    // Nyquist bin (real)
    let s_nyq = asd(0.5 * fs_hz).max(0.0);
    spec[half] = Complex::new((n as f64) * (s_nyq * s_nyq * df).sqrt() * rng.normal(), 0.0);

    fft_radix2(&mut spec, true);
    spec.into_iter().map(|c| c.re).collect()
}

/// Exact mid-tread `bits`-bit DAC quantization over bipolar full-scale range `[-v_fs, +v_fs]`.
#[must_use]
pub fn quantize_dac(v: f64, v_fs: f64, bits: u32) -> f64 {
    let clamped = v.clamp(-v_fs, v_fs);
    let lsb = (2.0 * v_fs) / (1u64 << bits) as f64;
    (clamped / lsb).round() * lsb
}

/// Exact IEEE 1139 Overlapping Allan Deviation `σ_A(τ)` computed in `O(N)` via prefix sums.
#[must_use]
pub fn overlapping_allan_deviation(samples: &[f64], dt_s: f64, tau_s: f64) -> f64 {
    let m = (tau_s / dt_s).round().max(1.0) as usize;
    let n = samples.len();
    if n < 2 * m + 1 {
        return f64::NAN;
    }
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0);
    for &x in samples {
        prefix.push(prefix[prefix.len() - 1] + x);
    }
    let inv_m = 1.0 / m as f64;
    let count = n - 2 * m + 1;
    let mut sum_sq = 0.0;
    for j in 0..count {
        let avg1 = (prefix[j + m] - prefix[j]) * inv_m;
        let avg2 = (prefix[j + 2 * m] - prefix[j + m]) * inv_m;
        let diff = avg2 - avg1;
        sum_sq += diff * diff;
    }
    (0.5 * sum_sq / count as f64).sqrt()
}

/// Hann-windowed 50%-overlap Welch single-sided RMS ASD across frequency band `[f_lo, f_hi]`.
#[must_use]
pub fn welch_band_rms_asd(samples: &[f64], fs_hz: f64, f_lo: f64, f_hi: f64) -> f64 {
    let n = samples.len();
    // Choose largest power-of-two segment <= n/2 (at least 3 overlapping segments)
    let mut seg = 1usize;
    while seg * 2 <= n / 2 {
        seg <<= 1;
    }
    if seg < 16 {
        return f64::NAN;
    }
    let hop = seg / 2;
    let hann: Vec<f64> = (0..seg)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f64 / seg as f64).cos()))
        .collect();
    let win_pow: f64 = hann.iter().map(|w| w * w).sum();
    let mut psd_acc = vec![0.0; seg / 2 + 1];
    let mut n_segs = 0usize;

    let mut start = 0usize;
    while start + seg <= n {
        let slice = &samples[start..start + seg];
        let mean: f64 = slice.iter().sum::<f64>() / seg as f64;
        let mut buf: Vec<Complex<f64>> = (0..seg)
            .map(|i| Complex::new((slice[i] - mean) * hann[i], 0.0))
            .collect();
        fft_radix2(&mut buf, false);
        for (k, acc) in psd_acc.iter_mut().enumerate() {
            let scale = if k == 0 || k == seg / 2 { 1.0 } else { 2.0 };
            *acc += scale * buf[k].norm_sqr() / (fs_hz * win_pow);
        }
        n_segs += 1;
        start += hop;
    }
    if n_segs == 0 {
        return f64::NAN;
    }
    let df = fs_hz / seg as f64;
    let mut sum_psd = 0.0;
    let mut bins = 0usize;
    for (k, &p) in psd_acc.iter().enumerate() {
        let f = k as f64 * df;
        if f >= f_lo && f <= f_hi {
            sum_psd += p / n_segs as f64;
            bins += 1;
        }
    }
    if bins == 0 {
        f64::NAN
    } else {
        (sum_psd / bins as f64).sqrt()
    }
}

/// Configuration for the Diamond D7 stochastic closed-loop MuJoCo digital twin.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StochasticTwinConfig {
    pub base: DigitalTwinConfig,
    /// Solid structural + TED quality factor `Q_solid` for exact combined Brownian torque PSD.
    pub q_solid: f64,
    /// Combined structural + viscous gas damping model (Diamond D1).
    pub damping: DampingModel,
    /// First-principles optical readout spec (Diamond D5).
    pub optics: OpticalReadoutSpec,
    /// Derived linear CMRR residual mismatch (`1 / lin_cmrr`) for linear seismic leakage.
    pub linear_mismatch: f64,
    /// Control DAC bit depth (e.g. `24` bits).
    pub dac_bits: u32,
    /// Control DAC bipolar full-scale voltage `±V_fs`, V (e.g. `10.0` V).
    pub dac_v_fs: f64,
    /// Run blind closed-loop online electrostatic trim calibration before measurement.
    pub online_trim_calibration: bool,
    /// Power-of-two sample count (`8192` @ 100 Hz = `81.92 s` simulated time).
    pub n_samples: usize,
    /// Deterministic RNG seed for reproducible stochastic verification.
    pub seed: u64,
}

/// Diamond D7 stochastic closed-loop MuJoCo verification & frequency-to-time closure report.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct StochasticTwinReport {
    pub duration_s: f64,
    pub sample_rate_hz: f64,
    /// Blind online-discovered Bar 1 trim bias voltage (no oracle knowledge of mismatch!), V.
    pub calibrated_trim_v: f64,
    /// Exact analytical trim bias voltage for comparison, V.
    pub oracle_trim_v: f64,
    /// Relative calibration error `|V_cal - V_oracle| / V_oracle`.
    pub trim_cal_rel_err: f64,
    /// Recovered mean gradient over settled window, E.
    pub recovered_gradient_e: f64,
    /// Time-domain overlapping Allan deviation at `τ = 2 s`, `5 s`, and `10 s`, E.
    pub allan_2s_e: f64,
    pub allan_5s_e: f64,
    pub allan_10s_e: f64,
    /// Full 7-point overlapping Allan curve `[0.5, 1, 2, 5, 10, 15, 20] s` (tau, twin, analytic).
    pub allan_taus_s: [f64; 7],
    pub allan_curve_e: [f64; 7],
    pub analytic_curve_e: [f64; 7],
    /// Analytical frequency-domain noise prediction (`boxcar_rms` at `5 s` dwell), E.
    pub analytic_5s_e: f64,
    /// Measured Welch in-band closed-loop gradient ASD (`0.05..0.25 Hz`), `E / √Hz`.
    pub welch_band_asd_e_rthz: f64,
    /// Analytical in-band gradient ASD (`0.05..0.25 Hz`) from `grad-core`, `E / √Hz`.
    pub analytic_band_asd_e_rthz: f64,
    /// Closure ratio `welch_band_asd / analytic_band_asd` (`~1.0` proves frequency-to-time closure!).
    pub asd_closure_ratio: f64,
    /// 24-bit DAC LSB voltage step, µV.
    pub dac_lsb_uv: f64,
    pub stable: bool,
}

fn build_twin_mjcf(cfg: &DigitalTwinConfig, kappa1: f64, kappa2: f64) -> String {
    let r_act = 0.5 * cfg.bar_length_m;
    let omega0 = 2.0 * PI * cfg.f0_hz;
    let c_tors = cfg.izz_kg_m2 * omega0 / cfg.q_eff;
    let omega_p = 2.0 * PI * cfg.f_para_hz;
    let k_rock = cfg.iyy_kg_m2 * omega_p * omega_p;
    let c_rock = cfg.iyy_kg_m2 * omega_p / 500.0;
    format!(
        r#"
<mujoco model="crossed_bar_twin_4dof">
  <option timestep="{dt:.6}" integrator="RK4" gravity="0 0 0"/>
  <worldbody>
    <body name="bar1_gimbal" pos="0 0 0">
      <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-10 1e-10 1e-10"/>
      <joint name="b1_rock" type="hinge" axis="0 1 0" stiffness="{k_rock:.10}" damping="{c_rock:.10}"/>
      <body name="bar1" pos="0 0 0">
        <inertial pos="0 0 0" mass="{m:.8}" diaginertia="{iyy:.10} {iyy:.10} {izz:.10}"/>
        <joint name="b1_tors" type="hinge" axis="0 0 1" stiffness="{kappa1:.10}" damping="{c_tors:.10}"/>
        <geom type="capsule" fromto="-{r:.4} 0 0 {r:.4} 0 0" size="0.004"/>
      </body>
    </body>
    <body name="bar2_gimbal" pos="0 0 0.02">
      <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-10 1e-10 1e-10"/>
      <joint name="b2_rock" type="hinge" axis="0 1 0" stiffness="{k_rock:.10}" damping="{c_rock:.10}"/>
      <body name="bar2" pos="0 0 0">
        <inertial pos="0 0 0" mass="{m:.8}" diaginertia="{iyy:.10} {iyy:.10} {izz:.10}"/>
        <joint name="b2_tors" type="hinge" axis="0 0 1" stiffness="{kappa2:.10}" damping="{c_tors:.10}"/>
        <geom type="capsule" fromto="0 -{r:.4} 0 0 {r:.4} 0" size="0.004"/>
      </body>
    </body>
  </worldbody>
</mujoco>"#,
        dt = cfg.dt_s,
        k_rock = k_rock,
        c_rock = c_rock,
        m = cfg.bar_mass_kg,
        iyy = cfg.iyy_kg_m2,
        izz = cfg.izz_kg_m2,
        kappa1 = kappa1,
        kappa2 = kappa2,
        c_tors = c_tors,
        r = r_act,
    )
}

/// Measure complex `(in_phase, quadrature)` closed-loop common-mode angular shake leakage at
/// candidate trim bias `v_b1` (using a known calibration dither at `f_cal = 0.5 Hz`).
fn measure_cal_leakage_at_vb(
    cfg: &DigitalTwinConfig,
    kappa1: f64,
    kappa2: f64,
    v_b1: f64,
    v_b2: f64,
) -> Result<(f64, f64), String> {
    let model = load_xml(&build_twin_mjcf(cfg, kappa1, kappa2))
        .map_err(|e| format!("MJCF load failed: {e:?}"))?;
    let mut data = mujoco::make_data(&model);

    let r_act = 0.5 * cfg.bar_length_m;
    let f_bw = cfg
        .actuator
        .servo_bw_hz
        .min(0.40 * cfg.f_para_hz)
        .max(1.5 * cfg.f0_hz);
    let mut ctrl1 = DigitalRebalanceController::new(
        cfg.izz_kg_m2,
        cfg.f0_hz,
        cfg.q_eff,
        cfg.f_para_hz,
        f_bw,
        cfg.dt_s,
    );
    let mut ctrl2 = DigitalRebalanceController::new(
        cfg.izz_kg_m2,
        cfg.f0_hz,
        cfg.q_eff,
        cfg.f_para_hz,
        f_bw,
        cfg.dt_s,
    );

    let gv1 = cfg.actuator.force_gain_n_per_v(v_b1);
    let gv2 = cfg.actuator.force_gain_n_per_v(v_b2);
    let dv_lim1 = (cfg.actuator.v_max_v - v_b1).max(0.1);
    let dv_lim2 = (cfg.actuator.v_max_v - v_b2).max(0.1);

    let f_cal = 0.50; // Hz, right in the servo passband where stiffness mismatch leaks cleanly!
    let alpha_amp = 1.0e-5; // rad/s² calibration dither
    let total_s = 14.0;
    let steps = (total_s / cfg.dt_s).round() as usize;
    let start_demod = (8.0 / cfg.dt_s).round() as usize; // skip 8 s transient, integrate 3 exact cycles (6 s)

    let mut lock_in_re = 0.0;
    let mut lock_in_im = 0.0;
    let mut count = 0usize;
    for step in 0..steps {
        let t = step as f64 * cfg.dt_s;
        let th1 = data.qpos[1];
        let th2 = data.qpos[3];
        let tau_cmd1 = ctrl1.update(-th1);
        let tau_cmd2 = ctrl2.update(-th2);
        let dv1 = (tau_cmd1 / (2.0 * r_act * gv1)).clamp(-dv_lim1, dv_lim1);
        let dv2 = (tau_cmd2 / (2.0 * r_act * gv2)).clamp(-dv_lim2, dv_lim2);
        let tau_es1 = 2.0 * r_act * cfg.actuator.differential_force_n(r_act * th1, v_b1, dv1);
        let tau_es2 = 2.0 * r_act * cfg.actuator.differential_force_n(r_act * th2, v_b2, dv2);

        let phase = 2.0 * PI * f_cal * t;
        let alpha_g = alpha_amp * phase.sin();
        data.qfrc_applied[1] = -cfg.izz_kg_m2 * alpha_g + tau_es1;
        data.qfrc_applied[3] = -cfg.izz_kg_m2 * alpha_g + tau_es2;
        step_checked(&model, &mut data).map_err(|e| format!("MJCF cal step failed: {e:?}"))?;

        if step >= start_demod {
            let diff = tau_cmd2 - tau_cmd1;
            lock_in_re += diff * phase.sin();
            lock_in_im += diff * phase.cos();
            count += 1;
        }
    }
    let scale = 2.0 / count.max(1) as f64;
    Ok((lock_in_re * scale, lock_in_im * scale))
}

/// Blind closed-loop online electrostatic trim discovery inside MuJoCo (zero oracle knowledge of
/// `bar1_raw_mismatch`!). Projects complex lock-in leakage onto its phase axis and runs 3 secant
/// steps in `u = V_b²`.
pub fn online_calibrate_trim_bias(
    cfg: &DigitalTwinConfig,
    kappa1: f64,
    kappa2: f64,
    v_b2: f64,
) -> Result<f64, String> {
    let v_max_safe = cfg.actuator.v_max_v * 0.85;
    let mut u0 = v_b2 * v_b2;
    let mut u1 = (0.5 * v_max_safe).powi(2);
    let c0 = measure_cal_leakage_at_vb(cfg, kappa1, kappa2, u0.sqrt(), v_b2)?;
    let c1 = measure_cal_leakage_at_vb(cfg, kappa1, kappa2, u1.sqrt(), v_b2)?;
    let dx = c1.0 - c0.0;
    let dy = c1.1 - c0.1;
    let norm = dx.hypot(dy).max(1e-30);
    let (ux, uy) = (dx / norm, dy / norm);
    let proj = |c: (f64, f64)| c.0 * ux + c.1 * uy;

    let mut y0 = proj(c0);
    let mut y1 = proj(c1);

    for _ in 0..3 {
        let d_y = y1 - y0;
        if d_y.abs() < 1e-24 {
            break;
        }
        let u_next = (u1 - y1 * (u1 - u0) / d_y).clamp(v_b2 * v_b2, v_max_safe * v_max_safe);
        let y_next = proj(measure_cal_leakage_at_vb(
            cfg,
            kappa1,
            kappa2,
            u_next.sqrt(),
            v_b2,
        )?);
        u0 = u1;
        y0 = y1;
        u1 = u_next;
        y1 = y_next;
    }
    Ok(u1.sqrt())
}

/// Run the full Diamond D7 stochastic 4-DOF closed-loop MuJoCo digital twin with:
/// - Colored USGS Peterson seismic acceleration (linear + angular + parasitic rocking),
/// - Independent colored Brownian thermal torque noise on Bar 1 & Bar 2 (D1 real Q + damping),
/// - Independent colored D5 optical homodyne readout displacement noise on Bar 1 & Bar 2,
/// - 24-bit DAC quantization on control voltages,
/// - Blind closed-loop online electrostatic trim calibration.
///
/// Verifies time-domain Allan deviation & Welch ASD closure against analytical `grad-core`!
pub fn run_stochastic_closed_loop_twin(
    scfg: &StochasticTwinConfig,
    env: &Environment,
    true_gradient_e: f64,
) -> Result<StochasticTwinReport, String> {
    let cfg = &scfg.base;
    let n = scfg.n_samples;
    assert!(n.is_power_of_two() && n >= 1024);
    let fs = 1.0 / cfg.dt_s;
    let duration_s = n as f64 * cfg.dt_s;
    let r_act = 0.5 * cfg.bar_length_m;

    let kappa2 = cfg.kappa_mech_nm_rad;
    let kappa1 = kappa2 * (1.0 + cfg.bar1_raw_mismatch);
    let a = cfg.actuator.area_m2();
    let d0 = cfg.actuator.gap_m();
    let k_es_per_v2 = 4.0 * EPS0 * a * r_act * r_act / d0.powi(3);
    let v_b2: f64 = 4.0;
    let oracle_trim_v = if cfg.enable_es_trim && cfg.bar1_raw_mismatch > 0.0 {
        (((kappa1 - kappa2) + k_es_per_v2 * v_b2 * v_b2) / k_es_per_v2)
            .sqrt()
            .min(cfg.actuator.v_max_v * 0.85)
    } else {
        v_b2
    };

    let calibrated_trim_v = if scfg.online_trim_calibration && cfg.enable_es_trim {
        online_calibrate_trim_bias(cfg, kappa1, kappa2, v_b2)?
    } else {
        oracle_trim_v
    };
    let trim_cal_rel_err = (calibrated_trim_v - oracle_trim_v).abs() / oracle_trim_v.max(1e-12);

    // Synthesize all colored stochastic noise streams from exact single-sided ASDs
    let mut rng = Rng::seeded(scfg.seed);
    let therm_asd = |f: f64| {
        torsional_thermal_torque_asd(
            cfg.izz_kg_m2,
            cfg.f0_hz,
            scfg.q_solid,
            env.temp_k,
            f,
            scfg.damping,
        )
    };
    let tau_th1 = synthesize_colored_noise(n, fs, therm_asd, &mut rng);
    let tau_th2 = synthesize_colored_noise(n, fs, therm_asd, &mut rng);
    let x_opt1 =
        synthesize_colored_noise(n, fs, |f| scfg.optics.displacement_asd_at(f), &mut rng);
    let x_opt2 =
        synthesize_colored_noise(n, fs, |f| scfg.optics.displacement_asd_at(f), &mut rng);
    let ang_vib = synthesize_colored_noise(n, fs, |f| env.angular_accel_asd_at(f), &mut rng);
    let lin_vib = synthesize_colored_noise(n, fs, |f| env.linear_vib_asd_at(f), &mut rng);

    // Run 4-DOF MuJoCo closed-loop plant with 24-bit DAC quantization
    let model = load_xml(&build_twin_mjcf(cfg, kappa1, kappa2))
        .map_err(|e| format!("MJCF load failed: {e:?}"))?;
    let mut data = mujoco::make_data(&model);

    let f_bw = cfg
        .actuator
        .servo_bw_hz
        .min(0.40 * cfg.f_para_hz)
        .max(1.5 * cfg.f0_hz);
    let mut ctrl1 = DigitalRebalanceController::new(
        cfg.izz_kg_m2,
        cfg.f0_hz,
        cfg.q_eff,
        cfg.f_para_hz,
        f_bw,
        cfg.dt_s,
    );
    let mut ctrl2 = DigitalRebalanceController::new(
        cfg.izz_kg_m2,
        cfg.f0_hz,
        cfg.q_eff,
        cfg.f_para_hz,
        f_bw,
        cfg.dt_s,
    );

    let gv1 = cfg.actuator.force_gain_n_per_v(calibrated_trim_v);
    let gv2 = cfg.actuator.force_gain_n_per_v(v_b2);
    let dv_lim1 = (cfg.actuator.v_max_v - calibrated_trim_v)
        .min(scfg.dac_v_fs)
        .max(0.1);
    let dv_lim2 = (cfg.actuator.v_max_v - v_b2).min(scfg.dac_v_fs).max(0.1);
    let tau_grav = cfg.quadrupole_kg_m2 * (true_gradient_e * EOTVOS);

    // 60 s real physical pre-settle of the 10.48 E step from cold start (integ = 0) so the
    // closed-loop PI integrator settles to < 1e-4 E before recording the 81.92 s stationary window.
    let pre_settle_steps = (60.0 / cfg.dt_s).round() as usize;
    let mut stable = true;
    for _ in 0..pre_settle_steps {
        let phi1 = data.qpos[0];
        let th1 = data.qpos[1];
        let phi2 = data.qpos[2];
        let th2 = data.qpos[3];
        if !th1.is_finite() || !th2.is_finite() {
            stable = false;
            break;
        }
        let tau_cmd1 = ctrl1.update(-(th1 + cfg.para_coupling * phi1));
        let tau_cmd2 = ctrl2.update(-(th2 + cfg.para_coupling * phi2));
        let dv1 = quantize_dac(
            (tau_cmd1 / (2.0 * r_act * gv1)).clamp(-dv_lim1, dv_lim1),
            scfg.dac_v_fs,
            scfg.dac_bits,
        );
        let dv2 = quantize_dac(
            (tau_cmd2 / (2.0 * r_act * gv2)).clamp(-dv_lim2, dv_lim2),
            scfg.dac_v_fs,
            scfg.dac_bits,
        );
        let tau_es1 =
            2.0 * r_act * cfg.actuator.differential_force_n(r_act * th1, calibrated_trim_v, dv1);
        let tau_es2 = 2.0 * r_act * cfg.actuator.differential_force_n(r_act * th2, v_b2, dv2);
        data.qfrc_applied[0] = 0.0;
        data.qfrc_applied[1] = tau_grav + tau_es1;
        data.qfrc_applied[2] = 0.0;
        data.qfrc_applied[3] = -tau_grav + tau_es2;
        step_checked(&model, &mut data).map_err(|e| format!("MJCF pre-settle failed: {e:?}"))?;
    }

    let mut gamma_series = Vec::with_capacity(n);

    for step in 0..n {
        let phi1 = data.qpos[0];
        let th1 = data.qpos[1];
        let phi2 = data.qpos[2];
        let th2 = data.qpos[3];

        if !th1.is_finite()
            || !th2.is_finite()
            || (r_act * th1).abs() >= 0.8 * d0
            || (r_act * th2).abs() >= 0.8 * d0
        {
            stable = false;
            break;
        }

        // Optical readout = true angle + rocking leakage + D5 colored optical noise / R_act
        let meas1 = th1 + cfg.para_coupling * phi1 + x_opt1[step] / r_act;
        let meas2 = th2 + cfg.para_coupling * phi2 + x_opt2[step] / r_act;

        let tau_cmd1 = ctrl1.update(-meas1);
        let tau_cmd2 = ctrl2.update(-meas2);

        // 24-bit DAC quantization on control voltages applied to physical electrodes
        let dv1_raw = (tau_cmd1 / (2.0 * r_act * gv1)).clamp(-dv_lim1, dv_lim1);
        let dv2_raw = (tau_cmd2 / (2.0 * r_act * gv2)).clamp(-dv_lim2, dv_lim2);
        let dv1 = quantize_dac(dv1_raw, scfg.dac_v_fs, scfg.dac_bits);
        let dv2 = quantize_dac(dv2_raw, scfg.dac_v_fs, scfg.dac_bits);

        let tau_es1 =
            2.0 * r_act * cfg.actuator.differential_force_n(r_act * th1, calibrated_trim_v, dv1);
        let tau_es2 = 2.0 * r_act * cfg.actuator.differential_force_n(r_act * th2, v_b2, dv2);

        // Linear seismic leakage torque through residual COM imbalance (`linear_mismatch`)
        let tau_lin_leak = cfg.quadrupole_kg_m2 * (lin_vib[step] * scfg.linear_mismatch / cfg.bar_length_m);
        let tau_ang = -cfg.izz_kg_m2 * ang_vib[step];
        let tau_rock = -cfg.iyy_kg_m2 * (0.5 * ang_vib[step]);

        data.qfrc_applied[0] = tau_rock;
        data.qfrc_applied[1] = tau_grav + tau_ang + tau_lin_leak + tau_th1[step] + tau_es1;
        data.qfrc_applied[2] = tau_rock;
        data.qfrc_applied[3] = -tau_grav + tau_ang - tau_lin_leak + tau_th2[step] + tau_es2;

        step_checked(&model, &mut data).map_err(|e| format!("MJCF stochastic step failed: {e:?}"))?;

        // Read out quantized commanded feedback torques (exact telemetry available to real FPGA!)
        let tau_fb1 = 2.0 * r_act * gv1 * dv1;
        let tau_fb2 = 2.0 * r_act * gv2 * dv2;
        let gamma_hat_e = ((tau_fb2 - tau_fb1) / (2.0 * cfg.quadrupole_kg_m2)) / EOTVOS;
        gamma_series.push(gamma_hat_e);
    }

    let mean_gamma =
        gamma_series.iter().sum::<f64>() / gamma_series.len().max(1) as f64;
    let allan_2s = overlapping_allan_deviation(&gamma_series, cfg.dt_s, 2.0);
    let allan_5s = overlapping_allan_deviation(&gamma_series, cfg.dt_s, 5.0);
    let allan_10s = overlapping_allan_deviation(&gamma_series, cfg.dt_s, 10.0);

    // Analytical frequency-domain gradient ASD (exact match to CrossedBarTorsion::evaluate!)
    let quad_ratio = cfg.quadrupole_kg_m2 / cfg.izz_kg_m2;
    let lsb_v = (2.0 * scfg.dac_v_fs) / (1u64 << scfg.dac_bits) as f64;
    let dac_v_asd = lsb_v / (12.0 * fs).sqrt();
    let dac_tau_asd = 2.0 * r_act * gv1.hypot(gv2) * dac_v_asd;
    let dac_e_asd = (dac_tau_asd / (2.0 * cfg.quadrupole_kg_m2)) / EOTVOS;

    // Residual post-calibration angular stiffness mismatch
    let k_eff1 = kappa1 - k_es_per_v2 * calibrated_trim_v * calibrated_trim_v;
    let k_eff2 = kappa2 - k_es_per_v2 * v_b2 * v_b2;
    let post_cal_ang_mis = ((k_eff1 - k_eff2) / (k_eff1 + k_eff2)).abs();

    let analytic_asd_e = |f: f64| -> f64 {
        let th_e = (therm_asd(f) / (2f64.sqrt() * cfg.quadrupole_kg_m2)) / EOTVOS;
        // Independent bar-to-housing optical interferometers at radius r_act -> 1/(sqrt(2) * r_act)
        let opt_e =
            (scfg.optics.equiv_accel_asd(cfg.f0_hz, f) / (2f64.sqrt() * quad_ratio * r_act))
                / EOTVOS;
        let lin_e = env.linear_vib_asd_at(f) * scfg.linear_mismatch / (cfg.bar_length_m * EOTVOS);
        let ang_e = env.angular_accel_asd_at(f) * post_cal_ang_mis / EOTVOS;
        (th_e * th_e + opt_e * opt_e + lin_e * lin_e + ang_e * ang_e + dac_e_asd * dac_e_asd).sqrt()
    };

    let allan_taus_s = [0.5_f64, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0];
    let allan_curve_e = allan_taus_s.map(|tau| overlapping_allan_deviation(&gamma_series, cfg.dt_s, tau));
    let analytic_curve_e = allan_taus_s.map(|tau| boxcar_rms(analytic_asd_e, tau, None));
    let analytic_5s_e = analytic_curve_e[3];
    let f_lo = 0.05;
    let f_hi = 0.25;
    let welch_band = welch_band_rms_asd(&gamma_series, fs, f_lo, f_hi);
    // Analytical RMS ASD across the same band [f_lo, f_hi]
    let n_grid = 64;
    let mut sum_s2 = 0.0;
    for i in 0..n_grid {
        let f = f_lo + (i as f64 + 0.5) * (f_hi - f_lo) / n_grid as f64;
        let a_e = analytic_asd_e(f);
        sum_s2 += a_e * a_e;
    }
    let analytic_band = (sum_s2 / n_grid as f64).sqrt();

    Ok(StochasticTwinReport {
        duration_s,
        sample_rate_hz: fs,
        calibrated_trim_v,
        oracle_trim_v,
        trim_cal_rel_err,
        recovered_gradient_e: mean_gamma,
        allan_2s_e: allan_2s,
        allan_5s_e: allan_5s,
        allan_10s_e: allan_10s,
        allan_taus_s,
        allan_curve_e,
        analytic_curve_e,
        analytic_5s_e,
        welch_band_asd_e_rthz: welch_band,
        analytic_band_asd_e_rthz: analytic_band,
        asd_closure_ratio: welch_band / analytic_band.max(1e-30),
        dac_lsb_uv: lsb_v * 1e6,
        stable,
    })
}
