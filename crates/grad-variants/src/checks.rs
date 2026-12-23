//! Physics verification checks for all 4 gradiometer variations.

use nalgebra::{Matrix3, Point3, Vector3};

use grad_core::checks::Check;
use grad_core::environment::Environment;
use grad_core::gravity::{EOTVOS, G0, Lumps, MM};
use grad_core::variant::GradiometerVariant;

use crate::crossed_bar::CrossedBarTorsion;
use crate::fabrication::{
    analyze_assembly_self_gravity, analyze_rag_assembly_self_gravity,
    analyze_triaxial_inter_chamber_gravity, build_fabrication_package,
    build_rag_fabrication_package,
};
use crate::gas::GeometricAntiSpring;
use crate::linear::LinearVertical;
use crate::quantum_atom::{ColdAtomQuantum, RB87_K_EFF};
use crate::rag::RotatingAccelerometer;
use crate::superconducting::SuperconductingSgg;

/// Run all variation-level physics checks.
#[must_use]
pub fn all() -> Vec<Check> {
    let mut checks = Vec::new();

    // 1. Crossed-bar scissors mode: verify CortenForge 3D bar torque equals exact Eötvös quadrupole
    //    AND verify two orthogonal bars get exact opposite torques (+τ and -τ) from Γ_xy!
    let cb = CrossedBarTorsion::portable_fused_silica();
    let bar_x_lumps = Lumps::new(&cb.single_bar_solid(), cb.mass_material.density, 1.5);
    let rot90 = nalgebra::UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f64::consts::FRAC_PI_2);
    let bar_y_lumps = Lumps::new(
        &cb.single_bar_solid().rotate(rot90),
        cb.mass_material.density,
        1.5,
    );
    let g_xy = 40.0 * EOTVOS;
    let field = |p: &Point3<f64>| {
        let r = p.coords * MM;
        Vector3::new(g_xy * r.y, g_xy * r.x, 0.0)
    };
    let tau_x = bar_x_lumps.torque_about(&Point3::origin(), field).z;
    let tau_y = bar_y_lumps.torque_about(&Point3::origin(), field).z;
    // Exact scissors symmetry: tau_x == -tau_y!
    checks.push(Check {
        what: "crossed-bar scissors: orthogonal bars get opposite Γ_xy torque",
        off: ((tau_x + tau_y) / tau_x).abs(),
        limit: 1e-3,
    });
    // Linear common-mode acceleration produces zero torque on balanced CortenForge bar!
    let uniform_accel = |_: &Point3<f64>| Vector3::new(1.5, -2.3, 9.81);
    let tau_lin = bar_x_lumps.torque_about(&Point3::origin(), uniform_accel).norm();
    let scale_tau = bar_x_lumps.mass() * 2.3 * (0.5 * cb.bar_length_m);
    checks.push(Check {
        what: "crossed-bar: balanced CortenForge bar rejects linear accel",
        off: tau_lin / scale_tau,
        limit: 1e-12,
    });

    // 2. Geometric Anti-Spring: f0 = f_el / sqrt(η), Q_eff = Q_mat / η, sag = g0 / ω_el²
    let gas = GeometricAntiSpring::elinvar_portable();
    let expected_f0 = gas.bare_f_el_hz / gas.softening_eta.sqrt();
    let expected_q = gas.flexure_material.q_factor() / gas.softening_eta;
    checks.push(Check {
        what: "GAS: effective f0 = f_el / sqrt(eta) and Q_eff = Q_mat / eta",
        off: ((gas.effective_f0_hz() / expected_f0 - 1.0).abs())
            .max((gas.effective_q() / expected_q - 1.0).abs()),
        limit: 1e-12,
    });

    // 3. Linear vertical: 1000 Hz study nominal sag matches 9.80665 / (2π 1000)²
    let lin = LinearVertical::study_nominal();
    let exact_sag_mm = (9.806_65 / (2.0 * std::f64::consts::PI * 1000.0).powi(2)) * 1e3;
    checks.push(Check {
        what: "linear vertical: 1000 Hz static sag vs exact g0/ω0²",
        off: (lin.sag_mm() / exact_sag_mm - 1.0).abs(),
        limit: 1e-12,
    });

    // 4. RAG time-domain 2ω lock-in demodulation:
    //    Must recover exact Γ_xy and (Γ_xx - Γ_yy)/2 while completely rejecting huge DC bias,
    //    10 m/s² linear acceleration, and 5 rad/s² angular acceleration!
    let rag = RotatingAccelerometer::ftg_precision();
    let true_gxy = 37.5 * EOTVOS;
    let true_gxx = 24.0 * EOTVOS;
    let true_gyy = -62.0 * EOTVOS;
    let gamma = Matrix3::new(
        true_gxx, true_gxy, 11.0 * EOTVOS,
        true_gxy, true_gyy, -7.0 * EOTVOS,
        11.0 * EOTVOS, -7.0 * EOTVOS, -(true_gxx + true_gyy),
    );
    let (gxy_hat, half_diff_hat) = rag.simulate_disk_demod(
        &gamma,
        &Vector3::new(12.3, -8.7, 9.81), // massive linear accel
        5.4,                              // massive angular accel
        [0.05, -0.03, 0.11, -0.07],       // huge DC biases (10^7 E equivalent!)
        4,
        256,
    );
    let true_half_diff = 0.5 * (true_gxx - true_gyy);
    // Dynamic range is ~12 m/s² / (37.5 E * 0.15 m) ≈ 2e9, so f64 cancellation floor is ~5e-7.
    checks.push(Check {
        what: "RAG 2w demod recovers Γ_xy under 10 m/s² vib + DC bias",
        off: ((gxy_hat - true_gxy) / true_gxy).abs(),
        limit: 1e-6,
    });
    checks.push(Check {
        what: "RAG 2w demod recovers (Γ_xx-Γ_yy)/2 under 5 rad/s² ang accel",
        off: ((half_diff_hat - true_half_diff) / true_half_diff).abs(),
        limit: 1e-6,
    });

    // 4b. Diamond D10: Full RAG physics hardening (k_2 2ω rectification, 3 f_spin heterodyne
    //     mixing, stochastic recovery, Si TED + Mu-Metal SUV spoof, and 6-part CAD/SWaP closure!)
    let rag_st = rag.simulate_disk_stochastic_demod(
        &Environment::PORTABLE_QUIET,
        10.48,
        5.0e-7,
        0xD10_2026_0000_0001,
    );
    checks.push(Check {
        what: "Diamond D10 RAG k2: 2ω rectification matches exact k_2 g_⊥² / B",
        off: (rag_st.measured_k2_bias_e / rag_st.analytic_k2_bias_e - 1.0).abs(),
        limit: 1e-6,
    });
    checks.push(Check {
        what: "Diamond D10 RAG heterodyne: 3 f_spin mixes into 2ω at eps*A/B",
        off: (rag_st.measured_3w_heterodyne_e / rag_st.analytic_3w_heterodyne_e - 1.0).abs(),
        limit: 1e-6,
    });
    checks.push(Check {
        what: "Diamond D10 RAG stochastic: recovers 10.48 E under USGS+tilt",
        off: (rag_st.recovered_gxy_e - 10.48).abs(),
        limit: 0.25,
    });
    let rag_sc = rag.evaluate(&Environment::PORTABLE_QUIET, 60.0, 400);
    let rag_ph = rag.rag_physics_report(&Environment::PORTABLE_QUIET, 60.0, 1e-3);
    let rag_phys_ok = if rag_ph.q_total_silicon < rag.flexure_material.q_factor()
        && rag_ph.suv_mag_spoof_unshielded_e > 1000.0 * rag_ph.suv_mag_spoof_e
        && rag_ph.suv_mag_spoof_e < 0.05
        && (rag_ph.rebalance_force_1w_n - 0.40).abs() < 0.02
        && rag_ph.derived_lin_cmrr >= 1.0e5
        && rag_ph.derived_lin_cmrr <= 5.0e6
    {
        0.0
    } else {
        1.0
    };
    checks.push(Check {
        what: "Diamond D10 RAG physics: Si TED Q, SUV spoof, 0.4N coil & 1w cal",
        off: rag_phys_ok,
        limit: 0.0,
    });
    let rag_sg = analyze_rag_assembly_self_gravity(&rag);
    checks.push(Check {
        what: "Diamond D10b RAG 3D self-grav: symmetric 2w ~0 & Invar <1e-3 E/mK",
        off: if rag_sg.symmetric_2w_bias_e < 0.1
            && rag_sg.ovality_2w_e_per_mm > 0.05
            && rag_sg.housing_grad_drift_e_per_mk < 1.0e-3
        {
            0.0
        } else {
            1.0
        },
        limit: 0.0,
    });
    let (rag_fab, _) = build_rag_fabrication_package(&rag);
    let rag_sc_mass = rag_sc.active_mass_kg + rag_sc.housing_mass_kg;
    let rag_cad_err = if rag_fab.all_meshes_valid && rag_fab.parts.len() == 6 && rag_fab.clearances.all_clear {
        (rag_sc_mass / rag_fab.all_up_head_mass_kg - 1.0).abs()
    } else {
        1.0
    };
    checks.push(Check {
        what: "Diamond D10 RAG CAD/SWaP: 6 parts watertight/manifold & mass closed",
        off: rag_cad_err,
        limit: 0.15,
    });

    // 5. Layer 3A + Diamond D6 Full 8-Part Fabrication Package: every CAD mesh watertight & manifold,
    //    exact 0.85 mm electrode gap + dual Mu-Metal shield clearances, and honest SWaP mass closure!
    let (fab_rep, _) = build_fabrication_package(&cb);
    checks.push(Check {
        what: "Layer 3A+D6 CAD: all 8 BOM part meshes watertight & manifold",
        off: if fab_rep.all_meshes_valid && fab_rep.parts.len() == 8 {
            0.0
        } else {
            1.0
        },
        limit: 0.0,
    });
    checks.push(Check {
        what: "Layer 3A CAD: SDF electrode gap matches 0.85 mm actuator spec",
        off: (fab_rep.clearances.measured_electrode_gap_mm
            - fab_rep.clearances.nominal_electrode_gap_mm)
            .abs(),
        limit: 1e-2,
    });
    checks.push(Check {
        what: "Layer 3A+D6 CAD: all bob/chamber/endcap/Mu-Metal clearances pass",
        off: if fab_rep.clearances.all_clear { 0.0 } else { 1.0 },
        limit: 0.0,
    });
    let cb_sc = cb.evaluate(&Environment::PORTABLE_QUIET, 60.0, 200);
    let sc_mass = cb_sc.active_mass_kg + cb_sc.housing_mass_kg;
    checks.push(Check {
        what: "Diamond D6 SWaP: Scorecard all-up mass matches 8-part CAD BOM",
        off: (sc_mass / fab_rep.all_up_head_mass_kg - 1.0).abs(),
        limit: 0.12,
    });

    // 5b. Diamond D3: True 3D solid-to-solid self-gravity of flanged chamber + 0.85 mm yokes on 3D bar
    let d3 = analyze_assembly_self_gravity(&cb);
    checks.push(Check {
        what: "Diamond D3: symmetric chamber+yokes static bias ~0 E (<0.05 E)",
        off: d3.static_bias_e.abs(),
        limit: 0.05,
    });
    checks.push(Check {
        what: "Diamond D3: 0.85 mm yokes produce positive destabilizing ∂τ/∂θ",
        off: if d3.grav_spring_nm_rad > 0.0 && d3.grav_stiffness_fraction < 1e-4 {
            0.0
        } else {
            1.0
        },
        limit: 0.0,
    });
    checks.push(Check {
        what: "Diamond D3: full 3D assembly CTE drift < 0.01 E/mK (Invar-36)",
        off: d3.assembly_grad_drift_e_per_mk,
        limit: 0.01,
    });

    // 5c. Diamond D8: True 3-chamber inter-axis Newtonian self-gravity & C_3v symmetry cancellation
    let d8_inter = analyze_triaxial_inter_chamber_gravity(&cb);
    checks.push(Check {
        what: "Diamond D8 inter-chamber: C3v cancels >50 E neighbor pull to ~0 quad",
        off: if d8_inter.static_inter_gradient_norm_e > 50.0
            && d8_inter.chamber0_quadrupole_bias_e < 0.5
            && d8_inter.al6061_asym_drift_e_per_k < 0.01
        {
            0.0
        } else {
            1.0
        },
        limit: 0.0,
    });

    // 6. Layer 4A Frontier Reference Checks: Cold-Atom ⁸⁷Rb QPN & Cryogenic 4.2 K SGG
    let qa_field = ColdAtomQuantum::portable_rb87_field();
    let qa_lmt = ColdAtomQuantum::nextgen_lmt4();
    let exact_scale = RB87_K_EFF * qa_field.baseline_m * qa_field.interrogation_t_s.powi(2);
    let exact_drop = 2.0 * G0 * qa_field.interrogation_t_s.powi(2);
    checks.push(Check {
        what: "Cold-Atom 87Rb: Mach-Zehnder scale k_eff*B*T^2 & drop 2*g0*T^2",
        off: ((qa_field.phase_scale_factor() / exact_scale - 1.0).abs())
            .max((qa_field.drop_height_m() / exact_drop - 1.0).abs()),
        limit: 1e-12,
    });
    let expected_lmt_gain = (qa_lmt.lmt_order / qa_field.lmt_order)
        * (qa_lmt.contrast / qa_field.contrast)
        * (qa_lmt.atoms_per_cloud / qa_field.atoms_per_cloud).sqrt()
        * (qa_lmt.interrogation_t_s / qa_field.interrogation_t_s).powi(2);
    let actual_lmt_gain = qa_field.single_shot_qpn_e() / qa_lmt.single_shot_qpn_e();
    checks.push(Check {
        what: "Cold-Atom 4hk LMT QPN scaling vs closed-form N*C*sqrt(Na)*T^2",
        off: (actual_lmt_gain / expected_lmt_gain - 1.0).abs(),
        limit: 1e-12,
    });
    let sgg = SuperconductingSgg::paik_4k_full_tensor();
    let sgg_sc = sgg.evaluate(&Environment::PORTABLE_QUIET, 60.0, 100);
    checks.push(Check {
        what: "Cryogenic 4.2 K SGG quiet floor < 0.01 E (lab benchmark)",
        off: (sgg_sc.noise.total_e - 0.01).max(0.0),
        limit: 0.0,
    });

    checks
}

#[cfg(test)]
mod tests {
    #[test]
    fn variant_physics_checks_pass() {
        let failed: Vec<_> = super::all()
            .into_iter()
            .filter(|c| !c.passes())
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
    }
}
