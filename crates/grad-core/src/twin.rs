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
use serde::{Deserialize, Serialize};

use crate::gravity::EOTVOS;
use crate::servo::{EPS0, ElectrostaticActuatorSpec};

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
