//! Layer 2B: First-principles electrostatic force-rebalance actuator, stiffness trim,
//! DAC + patch-potential back-action noise, calibration-dither CMRR derivation, and
//! closed-loop PID stability analysis against Layer 2A parasitic modes.
//!
//! Citations:
//! - Speake, Class. Quantum Grav. 13, A291 (1996) (surface patch potential force noise).
//! - Armano et al. (LISA Pathfinder), PRL 116, 231101 (2016) (electrostatic actuation & wide gaps).
//! - Analog Devices ADR1000 / LTZ1000 buried-Zener reference datasheets (0.5 ppm/K, ~1 µVpp 0.1-10 Hz).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::environment::Environment;
use crate::gravity::{EOTVOS, MM};
use crate::noise::boxcar_rms;

/// Vacuum permittivity `ε_0`, F/m (SI exact).
pub const EPS0: f64 = 8.854_187_812_8e-12;

/// Hardware specification of a differential parallel-plate electrostatic actuator & electronics chain.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ElectrostaticActuatorSpec {
    /// Area of each single electrode pad, mm².
    pub pad_area_mm2: f64,
    /// Nominal symmetric gap `d_0` between proof mass / bar and each plate, mm.
    pub gap_mm: f64,
    /// Maximum DAC / HV amplifier output rail `V_max`, V.
    pub v_max_v: f64,
    /// DAC resolution in bits (e.g. 24-bit sigma-delta / R2R trim DAC).
    pub dac_bits: u32,
    /// Voltage reference temperature coefficient `α_V`, 1/K (ADR1000/LTZ1000 ≈ 5e-7 /K).
    pub vref_tc_per_k: f64,
    /// White voltage noise ASD of DAC + HV buffer, `V / sqrt(Hz)` (precision low-noise ≈ 30 nV/√Hz).
    pub dac_white_v_per_rthz: f64,
    /// `1/f` corner frequency of DAC + reference voltage noise, Hz.
    pub dac_corner_hz: f64,
    /// Gold-coated electrode surface patch-potential ASD at 1 Hz, `V / sqrt(Hz)` (Speake 1996 / LPF).
    /// Scales as `1 / sqrt(f)` (reddish patch-field fluctuation).
    pub patch_asd_at_1hz_v: f64,
    /// Residual static patch-potential voltage asymmetry `V_patch_dc`, V (typical gold ~ 10-50 mV,
    /// compensated to ~1 mV during initial nulling).
    pub patch_residual_dc_v: f64,
    /// Field calibration piezo shaker angular dither amplitude `α_cal`, rad/s².
    pub cal_ang_dither_rad_s2: f64,
    /// Field calibration piezo shaker linear dither amplitude `a_cal`, m/s².
    pub cal_lin_dither_m_s2: f64,
    /// Duration of automated field self-calibration dither, s.
    pub cal_duration_s: f64,
    /// Closed-loop rebalance servo target bandwidth `f_bw`, Hz.
    pub servo_bw_hz: f64,
    /// Optional AC carrier frequency (Hz) for electrostatic actuation/stiffness trim (LISA PF / GOCE
    /// technique). When `Some(f_c)`, the stiffness-trim voltage runs at `f_c` (zero DC bias!),
    /// so low-frequency patch noise couples only to `patch_residual_dc_v` (~2 mV) instead of `V_b`!
    pub ac_carrier_hz: Option<f64>,
}

impl ElectrostaticActuatorSpec {
    /// High-tier room-temp precision electronics: 1 kHz AC-carrier electrostatic actuation on
    /// 250 mm² gold guard-ring electrodes at 0.85 mm gap, 24-bit DAC, ADR1000 reference, 15 s self-cal.
    pub const PRECISION_GOLD_WIDE_GAP: Self = Self {
        pad_area_mm2: 250.0,          // 16 x 16 mm gold electrode flanking each tungsten end-bob
        gap_mm: 0.85,                 // clean clearance + high trim authority at <=100 V
        v_max_v: 100.0,               // ±100 V precision HV buffer (Apex PA98 / LT6090 class)
        dac_bits: 24,
        vref_tc_per_k: 5.0e-7,        // 0.5 ppm/K (ADR1000 / LTZ1000 class)
        dac_white_v_per_rthz: 3.0e-8, // 30 nV/√Hz
        dac_corner_hz: 0.5,
        patch_asd_at_1hz_v: 3.0e-6,   // 3 µV/√Hz at 1 Hz (baked/UV-cleaned gold in vacuum, Speake/LPF)
        patch_residual_dc_v: 2.0e-3,  // 2 mV residual uncompensated patch offset
        cal_ang_dither_rad_s2: 2.0e-3,
        cal_lin_dither_m_s2: 5.0e-2,  // ~5 mg horizontal piezo shaker
        cal_duration_s: 15.0,
        servo_bw_hz: 0.65,            // above 0.30 Hz torsion, well below 1.88 Hz rocking parasitic
        ac_carrier_hz: Some(1000.0),  // 1 kHz AC carrier decouples low-f patch noise from V_bias!
    };

    /// Electrode area in m².
    #[must_use]
    pub fn area_m2(&self) -> f64 {
        self.pad_area_mm2 * MM * MM
    }

    /// Nominal gap in m.
    #[must_use]
    pub fn gap_m(&self) -> f64 {
        self.gap_mm * MM
    }

    /// Exact nonlinear net force of one differential parallel-plate pair (`+` plate at `d0 - x`
    /// with `V_b + dV`, `-` plate at `d0 + x` with `V_b - dV`), in N.
    #[must_use]
    pub fn differential_force_n(&self, x_m: f64, v_bias: f64, dv_ctrl: f64) -> f64 {
        let a = self.area_m2();
        let d0 = self.gap_m();
        assert!(x_m.abs() < d0, "displacement exceeds electrode gap");
        let vp = v_bias + dv_ctrl;
        let vm = v_bias - dv_ctrl;
        0.5 * EPS0 * a * (vp * vp / (d0 - x_m).powi(2) - vm * vm / (d0 + x_m).powi(2))
    }

    /// Linearized force gain `∂F/∂(dV) = 2 ε_0 A V_b / d_0²`, in N/V.
    #[must_use]
    pub fn force_gain_n_per_v(&self, v_bias: f64) -> f64 {
        2.0 * EPS0 * self.area_m2() * v_bias / self.gap_m().powi(2)
    }

    /// Magnitude of electrostatic negative stiffness `|k_es| = 2 ε_0 A V_b² / d_0³`, in N/m.
    #[must_use]
    pub fn neg_stiffness_n_per_m(&self, v_bias: f64) -> f64 {
        2.0 * EPS0 * self.area_m2() * v_bias * v_bias / self.gap_m().powi(3)
    }

    /// Combined force-noise ASD of one differential electrode pair at `freq_hz` for bias `v_bias`,
    /// in `N / sqrt(Hz)`.
    ///
    /// - DC bias (`ac_carrier_hz == None`): both DAC noise and surface patch-potential noise multiply `V_bias`.
    /// - AC carrier (`Some(f_c)`): DAC sideband noise at `f_c` multiplies `V_bias`, while low-frequency
    ///   surface patch-potential noise multiplies only `patch_residual_dc_v` (LISA Pathfinder principle!).
    #[must_use]
    pub fn force_noise_asd(&self, v_bias: f64, freq_hz: f64) -> f64 {
        let f = freq_hz.max(1e-4);
        let patch = self.patch_asd_at_1hz_v / f.sqrt();
        let coeff = 2.0 * EPS0 * self.area_m2() / self.gap_m().powi(2);
        match self.ac_carrier_hz {
            Some(f_c) => {
                let dac_at_fc = self.dac_white_v_per_rthz
                    * (1.0 + self.dac_corner_hz / f_c.max(1.0)).sqrt();
                let term_dac = v_bias * dac_at_fc;
                let term_patch = self.patch_residual_dc_v * patch;
                coeff * term_dac.hypot(term_patch)
            }
            None => {
                let dac = self.dac_white_v_per_rthz * (1.0 + self.dac_corner_hz / f).sqrt();
                let v_eff = v_bias.hypot(self.patch_residual_dc_v);
                coeff * v_eff * dac.hypot(patch)
            }
        }
    }
}

/// Complete first-principles servo, trim, back-action, and stability report for a crossed-bar pair.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ServoTrimReport {
    /// Required DC trim bias voltage `V_b` to pull the stiffer bar onto the softer bar's frequency, V.
    pub trim_bias_v: f64,
    /// Electrostatic negative-stiffness fraction `|κ_es| / κ_mech` (must stay `< 0.35` vs pull-in).
    pub pull_in_ratio: f64,
    /// Derived residual angular mismatch `ε_ang` after electrostatic trim + self-cal (replaces magic `1e-3`).
    pub derived_ang_mismatch: f64,
    /// Derived residual linear mismatch `ε_lin` after automated trim-mass + shaker self-cal.
    pub derived_lin_mismatch: f64,
    /// Derived angular CMRR (`1 / derived_ang_mismatch`).
    pub derived_ang_cmrr: f64,
    /// Derived linear CMRR (`1 / derived_lin_mismatch`).
    pub derived_lin_cmrr: f64,
    /// Electrostatic back-action noise (DAC + patch potential force noise) over dwell, Eötvös.
    pub back_action_noise_e: f64,
    /// Closed-loop PID phase margin at unity-gain crossover, degrees (target >= 45°).
    pub phase_margin_deg: f64,
    /// Closed-loop gain margin at the lowest Layer 2A parasitic mode, dB (target >= 12 dB).
    pub parasitic_gain_margin_db: f64,
    /// Unity-gain crossover frequency achieved by the closed-loop PID controller, Hz.
    pub crossover_hz: f64,
    /// Maximum trackable gravity gradient before DAC voltage rail saturation, Eötvös.
    pub max_gradient_range_e: f64,
    /// True if all hardware feasibility checks pass (voltage rail, pull-in, PM >= 45°, GM >= 12 dB).
    pub hardware_feasible: bool,
}

/// Complex number helper (minimal, zero external deps) for exact Bode loop evaluation.
#[derive(Clone, Copy)]
struct C64(f64, f64);

impl C64 {
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn norm(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn arg_deg(self) -> f64 {
        self.1.atan2(self.0).to_degrees()
    }
}

/// Evaluate exact open-loop frequency response `L(jω) = C(jω) * P(jω)` of a PID-with-rolloff
/// force-rebalance controller around a torsion bar `(I_zz, f0, Q)` with parasitic mode
/// `(f_para, Q_para, coupling_eps)`.
///
/// Controller design (standard lead-lag / PID for a 2nd-order inertial plant above resonance):
/// - Desired crossover `ω_c = 2π f_bw` (placed above `ω_0` and well below `ω_para`)
/// - Proportional + derivative lead zero at `ω_z = ω_c / 3` -> provides ~60° phase lead at `ω_c`
/// - Integral zero at `ω_i = ω_c / 6` -> infinite DC stiffness (exact null hold)
/// - 2nd-order low-pass rolloff at `ω_p = 3 ω_c` -> attenuates parasitic modes cleanly!
fn eval_loop_gain(
    freq_hz: f64,
    izz: f64,
    f0_hz: f64,
    q: f64,
    f_para_hz: f64,
    para_coupling: f64,
    f_bw_hz: f64,
) -> C64 {
    let w = 2.0 * PI * freq_hz;
    let w0 = 2.0 * PI * f0_hz;
    let wp = 2.0 * PI * f_para_hz;
    let wc = 2.0 * PI * f_bw_hz;

    // Plant P(s) = 1 / [I (s² + (w0/Q) s + w0²)] + para_coupling / [I (s² + (wp/Qp) s + wp²)]
    let denom0 = C64(w0 * w0 - w * w, w0 * w / q);
    let p0 = C64(1.0 / izz, 0.0).div(denom0);
    let q_para = 500.0; // conservatively damped parasitic mode (or moderate vacuum)
    let denom_p = C64(wp * wp - w * w, wp * w / q_para);
    let pp = C64(para_coupling / izz, 0.0).div(denom_p);
    let plant = p0.add(pp);

    // Controller C(s) = K * (1 + s/w_z) * (1 + w_i/s) / (1 + s/w_roll) * Notch(s; w_p)
    // - Lead zero at w_c/4.5 -> +77.5° phase lead at crossover
    // - Integrator at w_c/10 -> exact DC null hold (-5.7° at crossover)
    // - 1st-order rolloff at 3.5*w_c -> attenuates high-f readout noise (-15.9° at crossover)
    // - Narrow biquad notch right at the lowest parasitic mode w_p (depth 20 dB, Q_n = 3)
    let wz = wc / 4.5;
    let wi = wc / 10.0;
    let w_roll = 3.5 * wc;

    let eval_ctrl_unscaled = |ww: f64| -> C64 {
        let ss = C64(0.0, ww);
        let lead = C64(1.0, ww / wz);
        let integ = C64(1.0, 0.0).add(C64(wi, 0.0).div(ss));
        let roll = C64(1.0, ww / w_roll);
        // Biquad notch: (s² + (wp/Q_num)s + wp²) / (s² + (wp/Q_den)s + wp²), Q_num=30, Q_den=3 -> 20 dB depth
        let n_num = C64(wp * wp - ww * ww, wp * ww / 30.0);
        let n_den = C64(wp * wp - ww * ww, wp * ww / 3.0);
        let notch = n_num.div(n_den);
        lead.mul(integ).div(roll).mul(notch)
    };

    // Normalize gain K analytically at w_c so unity-gain crossover lands on f_bw_hz
    let p_at_c = C64(1.0 / izz, 0.0).div(C64(w0 * w0 - wc * wc, w0 * wc / q));
    let c_at_c = eval_ctrl_unscaled(wc);
    let k_gain = 1.0 / (p_at_c.norm() * c_at_c.norm());

    let ctrl = C64(k_gain, 0.0).mul(eval_ctrl_unscaled(w));
    ctrl.mul(plant)
}

/// Derive first-principles trim bias, back-action noise, achievable linear/angular CMRR,
/// and closed-loop PID stability margins for a crossed-bar torsion pair.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn analyze_crossed_bar_servo(
    spec: &ElectrostaticActuatorSpec,
    env: &Environment,
    dwell_s: f64,
    bar_length_m: f64,
    izz_kg_m2: f64,
    quadrupole_kg_m2: f64,
    kappa_mech_nm_rad: f64,
    f0_hz: f64,
    q_eff: f64,
    min_parasitic_hz: f64,
    raw_ang_mismatch_p95: f64,
    raw_lin_mismatch_p95: f64,
    base_sensor_floor_1s_e: f64,
) -> ServoTrimReport {
    let r_act = 0.5 * bar_length_m;
    let a = spec.area_m2();
    let d0 = spec.gap_m();

    // 1. Electrostatic stiffness trim: pull stiffer bar's κ down by Δκ = (2 * raw_ang_mismatch_p95) * κ
    //    (factor 2 because raw_ang_mismatch = 0.5 * |Δω²/ω²|). Add a minimum 2 V control bias floor
    //    so linearized rebalance actuator always has clean torque authority.
    let delta_kappa = (2.0 * raw_ang_mismatch_p95).min(0.30) * kappa_mech_nm_rad;
    // Two differential electrode pairs at ±R_act: |κ_es| = 4 ε_0 A R_act² V_b² / d_0³
    let kappa_es_per_v2 = 4.0 * EPS0 * a * r_act * r_act / d0.powi(3);
    let v_req = (delta_kappa / kappa_es_per_v2).sqrt().max(2.0);
    let v_bias = v_req.min(spec.v_max_v);
    let kappa_es = kappa_es_per_v2 * v_bias * v_bias;
    let pull_in_ratio = kappa_es / kappa_mech_nm_rad;

    // 2. Derived angular mismatch ε_ang after electrostatic frequency matching:
    //    (a) Residual if voltage rail clipped before reaching delta_kappa
    let rail_residual = ((delta_kappa - kappa_es).max(0.0) / kappa_mech_nm_rad) * 0.5;
    //    (b) 24-bit DAC quantization step on V_b: δκ/κ = 2 (κ_es/κ) (ΔV_LSB / V_b)
    let dv_lsb = (2.0 * spec.v_max_v) / (1u64 << spec.dac_bits) as f64;
    let dac_step_err = (kappa_es / kappa_mech_nm_rad) * (dv_lsb / v_bias);
    //    (c) Voltage reference thermal drift over dwell ΔT: δκ/κ = 2 (κ_es/κ) α_V ΔT
    let vref_drift_err = (kappa_es / kappa_mech_nm_rad) * spec.vref_tc_per_k * env.delta_temp_k;
    //    (d) Automated field self-calibration dither floor: σ_cal / α_dither
    let sigma_cal_s2 = (base_sensor_floor_1s_e / spec.cal_duration_s.sqrt()) * EOTVOS;
    let cal_ang_err = sigma_cal_s2 / spec.cal_ang_dither_rad_s2;
    //    (e) Residual slow mechanical hysteresis / trim floor (~1e-6 practical room-temp floor)
    let floor_ang: f64 = 1.0e-6;
    let derived_ang_mismatch = (rail_residual.powi(2)
        + dac_step_err.powi(2)
        + vref_drift_err.powi(2)
        + cal_ang_err.powi(2)
        + floor_ang.powi(2))
    .sqrt()
    .min(raw_ang_mismatch_p95);

    // 3. Derived linear mismatch ε_lin after automated trim-mass / electrostatic balance against
    //    horizontal piezo shaker dither `cal_lin_dither_m_s2`:
    //    - Calibration SNR floor: (σ_cal_s2 * L) / a_dither
    //    - Piezo/stepper trim mass resolution (~10 nm COM trim step on L -> 40 nm / L)
    let cal_lin_err = (sigma_cal_s2 * bar_length_m) / spec.cal_lin_dither_m_s2;
    let trim_mech_err = (10.0e-9 * 4.0) / bar_length_m; // 10 nm trim-mass positioning repeatability
    let derived_lin_mismatch = cal_lin_err
        .hypot(trim_mech_err)
        .min(raw_lin_mismatch_p95);

    // 4. Electrostatic actuator back-action force noise (DAC + gold patch potentials):
    //    Two independent end pads at ±R_act per bar -> sqrt(2) * R_act * F_noise_asd;
    //    2 independent bars averaged in scissors mode -> / sqrt(2) => net R_act * F_noise_asd.
    let back_action_noise_e = boxcar_rms(
        |f| {
            let tau_asd = r_act * spec.force_noise_asd(v_bias, f);
            (tau_asd / quadrupole_kg_m2) / EOTVOS
        },
        dwell_s,
        None,
    );

    // 5. Closed-loop PID stability check against Layer 2A plant + lowest parasitic mode:
    //    Find actual crossover frequency, phase margin, and gain margin at `min_parasitic_hz`.
    let f_bw = spec.servo_bw_hz.min(0.40 * min_parasitic_hz).max(1.5 * f0_hz);
    let para_coupling = 1.0e-3; // 1 mrad cross-axis geometric misalignment to lowest rocking mode

    // Scan around [0.7*f_bw, 1.4*f_bw] for the unity-gain crossover (avoiding the f0 & f_para peaks)
    let mut best_fc = f_bw;
    let mut best_err = f64::INFINITY;
    for i in 0..200 {
        let f = (0.7 * f_bw) * (2.0_f64).powf(i as f64 / 199.0);
        let mag = eval_loop_gain(f, izz_kg_m2, f0_hz, q_eff, min_parasitic_hz, para_coupling, f_bw)
            .norm();
        let err = (mag - 1.0).abs();
        if err < best_err {
            best_err = err;
            best_fc = f;
        }
    }
    let l_cross = eval_loop_gain(
        best_fc,
        izz_kg_m2,
        f0_hz,
        q_eff,
        min_parasitic_hz,
        para_coupling,
        f_bw,
    );
    // Phase margin = 180° + arg(L(jω_c)), wrapped cleanly into (-180, 180]
    let mut pm = 180.0 + l_cross.arg_deg();
    while pm > 180.0 {
        pm -= 360.0;
    }
    while pm <= -180.0 {
        pm += 360.0;
    }

    // Peak loop gain right at the lowest parasitic resonance `min_parasitic_hz`:
    let l_para = eval_loop_gain(
        min_parasitic_hz,
        izz_kg_m2,
        f0_hz,
        q_eff,
        min_parasitic_hz,
        para_coupling,
        f_bw,
    )
    .norm();
    let parasitic_gain_margin_db = -20.0 * l_para.max(1e-12).log10();

    // 6. Dynamic range before DAC rail saturation (`dV_max = v_max - v_bias`):
    let dv_headroom = (spec.v_max_v - v_bias).max(0.0);
    let max_torque = 2.0 * r_act * spec.force_gain_n_per_v(v_bias) * dv_headroom;
    let max_gradient_range_e = (max_torque / quadrupole_kg_m2) / EOTVOS;

    let hardware_feasible = v_req <= spec.v_max_v
        && pull_in_ratio <= 0.35
        && pm >= 45.0
        && parasitic_gain_margin_db >= 12.0
        && max_gradient_range_e >= 1_000.0;

    ServoTrimReport {
        trim_bias_v: v_bias,
        pull_in_ratio,
        derived_ang_mismatch,
        derived_lin_mismatch,
        derived_ang_cmrr: 1.0 / derived_ang_mismatch.max(1e-15),
        derived_lin_cmrr: 1.0 / derived_lin_mismatch.max(1e-15),
        back_action_noise_e,
        phase_margin_deg: pm,
        parasitic_gain_margin_db,
        crossover_hz: best_fc,
        max_gradient_range_e,
        hardware_feasible,
    }
}
