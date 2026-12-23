//! Track C: Zero-dependency pure-Rust SVG engineering plot generator.
//!
//! Generates 4 self-contained publication-grade SVG figures directly from live physics calculations:
//! 1. `01_seismic_and_noise_asd.svg` — USGS NLNM/NHNM, Urban D9 `g_0 θ` tilt, Mobile Chassis vs Nav-Gimbal+FF.
//! 2. `02_stochastic_allan_closure.svg` — D7 stochastic 4-DOF MuJoCo Allan deviation vs analytical scorecard.
//! 3. `03_terrain_2d_heatmap.svg` — 2D areal `‖Γ‖` heatmap: Raw rugged border terrain vs CortenForge-corrected.
//! 4. `04_multi_env_corridor_trade.svg` — 5-class multi-environment worst-case SNR comparison (Quiet/Urban/Mobile).

use std::fmt::Write as _;
use std::path::Path;

use grad_core::environment::Environment;
use grad_core::seismic::{nhnm_asd, nlnm_asd};
use grad_mission::planner::{MobileDrivebyPlan, MultiEnvSurveyComparison};
use grad_mission::scene::{Anomaly, SecurityScene};
use grad_mission::terrain::{TerrainModel, make_tripod_grid_positions};
use nalgebra::Point3;

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// 1. Log-log seismic & platform vibration ASD spectra (`0.005..10 Hz`):
///    USGS Peterson NLNM/NHNM, Urban D9 tilt-to-horiz, Mobile Chassis, and D12 Nav-Grade Gimbal+FF.
#[must_use]
pub fn svg_seismic_and_platform_asd() -> String {
    let w = 860.0_f64;
    let h = 480.0_f64;
    let (pl, pr, pt, pb) = (82.0, 220.0, 52.0, 62.0);
    let pw = w - pl - pr;
    let ph = h - pt - pb;

    let (fx0, fx1) = (-2.3_f64, 1.0_f64); // 0.005 .. 10 Hz (log10)
    let (fy0, fy1) = (-9.0_f64, 0.0_f64); // 1e-9 .. 1e0 m/s^2/sqrt(Hz)

    let x_of = |f: f64| pl + ((f.log10() - fx0) / (fx1 - fx0)).clamp(0.0, 1.0) * pw;
    let y_of = |a: f64| pt + (1.0 - ((a.max(1e-12).log10() - fy0) / (fy1 - fy0)).clamp(0.0, 1.0)) * ph;

    let mut out = String::with_capacity(16_384);
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">"#
    );
    let _ = writeln!(out, r##"  <rect width="{w}" height="{h}" fill="#ffffff"/>"##);
    let _ = writeln!(
        out,
        r##"  <text x="{}" y="28" font-size="16" font-weight="700" fill="#111827">D4 / D9 / D12 Effective Horizontal Acceleration ASD Spectra</text>"##,
        pl
    );
    let _ = writeln!(
        out,
        r##"  <rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>"##
    );

    // Log-log gridlines
    for exp in [-2, -1, 0, 1] {
        let f = 10.0_f64.powi(exp);
        let x = x_of(f);
        let _ = writeln!(
            out,
            r##"  <line x1="{x:.1}" y1="{pt}" x2="{x:.1}" y2="{:.1}" stroke="#e5e7eb"/>"##,
            pt + ph
        );
        let _ = writeln!(
            out,
            r##"  <text x="{x:.1}" y="{:.1}" font-size="11" text-anchor="middle" fill="#4b5563">10^{exp}</text>"##,
            pt + ph + 18.0
        );
    }
    for exp in (-9..=0).step_by(1) {
        let a = 10.0_f64.powi(exp);
        let y = y_of(a);
        let _ = writeln!(
            out,
            r##"  <line x1="{pl}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="#e5e7eb"/>"##,
            pl + pw
        );
        if exp % 2 == 0 || exp == -9 {
            let _ = writeln!(
                out,
                r##"  <text x="{:.1}" y="{:.1}" font-size="11" text-anchor="end" fill="#4b5563">10^{exp}</text>"##,
                pl - 8.0,
                y + 4.0
            );
        }
    }

    type AsdCurve = (&'static str, &'static str, &'static str, fn(f64) -> f64);
    let curves: [AsdCurve; 6] = [
        ("USGS Peterson NLNM", "#059669", "4,3", nlnm_asd),
        ("USGS Peterson NHNM (Quiet)", "#2563eb", "", nhnm_asd),
        ("Quiet + D9 Tilt (g0·θ)", "#0ea5e9", "6,3", |f| {
            Environment::PORTABLE_QUIET.effective_horiz_vib_asd_at(f)
        }),
        ("Urban + D9 Tilt (g0·θ)", "#d97706", "", |f| {
            Environment::PORTABLE_URBAN.effective_horiz_vib_asd_at(f)
        }),
        ("Mobile Chassis (Unassisted)", "#dc2626", "", |f| {
            Environment::MOBILE_VEHICLE.effective_horiz_vib_asd_at(f)
        }),
        ("Mobile Nav-Gimbal + QA-3000 FF", "#7c3aed", "", |f| {
            Environment::MOBILE_NAV_GIMBAL.effective_horiz_vib_asd_at(f)
        }),
    ];

    let n_pts = 180usize;
    for (idx, (label, color, dash, func)) in curves.iter().enumerate() {
        let mut pts = String::new();
        for i in 0..=n_pts {
            let log_f = fx0 + (i as f64 / n_pts as f64) * (fx1 - fx0);
            let f = 10.0_f64.powf(log_f);
            let a = func(f);
            let _ = write!(pts, "{:.1},{:.1} ", x_of(f), y_of(a));
        }
        let dash_attr = if dash.is_empty() {
            String::new()
        } else {
            format!(r#" stroke-dasharray="{dash}""#)
        };
        let _ = writeln!(
            out,
            r#"  <polyline fill="none" stroke="{color}" stroke-width="2.2"{dash_attr} points="{pts}"/>"#
        );
        // Legend entry
        let ly = pt + 22.0 + idx as f64 * 26.0;
        let lx = pl + pw + 16.0;
        let _ = writeln!(
            out,
            r#"  <line x1="{lx:.1}" y1="{ly:.1}" x2="{:.1}" y2="{ly:.1}" stroke="{color}" stroke-width="2.5"{dash_attr}/>"#,
            lx + 24.0
        );
        let _ = writeln!(
            out,
            r##"  <text x="{:.1}" y="{:.1}" font-size="11" fill="#1f2937">{}</text>"##,
            lx + 30.0,
            ly + 4.0,
            esc(label)
        );
    }

    // Axis labels
    let _ = writeln!(
        out,
        r##"  <text x="{:.1}" y="{:.1}" font-size="12" font-weight="600" text-anchor="middle" fill="#111827">Frequency (Hz)</text>"##,
        pl + 0.5 * pw,
        h - 14.0
    );
    let _ = writeln!(
        out,
        r##"  <text x="20" y="{:.1}" font-size="12" font-weight="600" text-anchor="middle" fill="#111827" transform="rotate(-90 20 {:.1})">Effective Horiz. Accel ASD (m/s² / √Hz)</text>"##,
        pt + 0.5 * ph,
        pt + 0.5 * ph
    );
    let _ = writeln!(out, "</svg>");
    out
}

/// 2. Log-log IEEE 1139 Overlapping Allan Deviation closure plot (`τ` vs `σ_A(τ)` in Eötvös):
///    compares the D7 stochastic 4-DOF MuJoCo twin against analytical `Scorecard` noise prediction.
#[must_use]
pub fn svg_allan_deviation_closure(
    taus_s: &[f64],
    twin_allan_e: &[f64],
    analytic_e: &[f64],
    title_note: &str,
) -> String {
    let w = 780.0_f64;
    let h = 440.0_f64;
    let (pl, pr, pt, pb) = (80.0, 195.0, 56.0, 58.0);
    let pw = w - pl - pr;
    let ph = h - pt - pb;

    let (tx0, tx1) = (-0.5_f64, 1.35_f64); // 0.3 .. 22 s
    let (ey0, ey1) = (-3.0_f64, 0.0_f64); // 1e-3 .. 1.0 E

    let x_of = |t: f64| pl + ((t.max(1e-3).log10() - tx0) / (tx1 - tx0)).clamp(0.0, 1.0) * pw;
    let y_of = |e: f64| pt + (1.0 - ((e.max(1e-4).log10() - ey0) / (ey1 - ey0)).clamp(0.0, 1.0)) * ph;

    let mut out = String::with_capacity(8192);
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">"#
    );
    let _ = writeln!(out, r##"  <rect width="{w}" height="{h}" fill="#ffffff"/>"##);
    let _ = writeln!(
        out,
        r##"  <text x="{pl}" y="26" font-size="16" font-weight="700" fill="#111827">Diamond D7: Stochastic MuJoCo Twin vs Analytical Allan Deviation</text>"##
    );
    let _ = writeln!(
        out,
        r##"  <text x="{pl}" y="44" font-size="11" fill="#4b5563">{}</text>"##,
        esc(title_note)
    );
    let _ = writeln!(
        out,
        r##"  <rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>"##
    );

    for t in [0.5_f64, 1.0, 2.0, 5.0, 10.0, 20.0] {
        let x = x_of(t);
        let _ = writeln!(
            out,
            r##"  <line x1="{x:.1}" y1="{pt}" x2="{x:.1}" y2="{:.1}" stroke="#e5e7eb"/>"##,
            pt + ph
        );
        let _ = writeln!(
            out,
            r##"  <text x="{x:.1}" y="{:.1}" font-size="11" text-anchor="middle" fill="#4b5563">{t} s</text>"##,
            pt + ph + 18.0
        );
    }
    for exp in -3..=0 {
        let y = y_of(10.0_f64.powi(exp));
        let _ = writeln!(
            out,
            r##"  <line x1="{pl}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="#e5e7eb"/>"##,
            pl + pw
        );
        let _ = writeln!(
            out,
            r##"  <text x="{:.1}" y="{:.1}" font-size="11" text-anchor="end" fill="#4b5563">10^{exp} E</text>"##,
            pl - 8.0,
            y + 4.0
        );
    }

    let mut pts_twin = String::new();
    let mut pts_an = String::new();
    for ((&t, &et), &ea) in taus_s.iter().zip(twin_allan_e).zip(analytic_e) {
        let _ = write!(pts_twin, "{:.1},{:.1} ", x_of(t), y_of(et));
        let _ = write!(pts_an, "{:.1},{:.1} ", x_of(t), y_of(ea));
    }
    let _ = writeln!(
        out,
        r##"  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{pts_twin}"/>"##
    );
    let _ = writeln!(
        out,
        r##"  <polyline fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,4" points="{pts_an}"/>"##
    );
    for (&t, &et) in taus_s.iter().zip(twin_allan_e) {
        let _ = writeln!(
            out,
            r##"  <circle cx="{:.1}" cy="{:.1}" r="4" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>"##,
            x_of(t),
            y_of(et)
        );
    }

    let lx = pl + pw + 14.0;
    let _ = writeln!(
        out,
        r##"  <line x1="{lx:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#2563eb" stroke-width="2.5"/>"##,
        pt + 26.0,
        lx + 24.0,
        pt + 26.0
    );
    let _ = writeln!(
        out,
        r##"  <text x="{:.1}" y="{:.1}" font-size="11" fill="#1f2937">MuJoCo Twin (IEEE 1139)</text>"##,
        lx + 30.0,
        pt + 30.0
    );
    let _ = writeln!(
        out,
        r##"  <line x1="{lx:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,4"/>"##,
        pt + 52.0,
        lx + 24.0,
        pt + 52.0
    );
    let _ = writeln!(
        out,
        r##"  <text x="{:.1}" y="{:.1}" font-size="11" fill="#1f2937">Analytical Scorecard</text>"##,
        lx + 30.0,
        pt + 56.0
    );

    let _ = writeln!(
        out,
        r##"  <text x="{:.1}" y="{:.1}" font-size="12" font-weight="600" text-anchor="middle" fill="#111827">Averaging Time τ (s)</text>"##,
        pl + 0.5 * pw,
        h - 14.0
    );
    let _ = writeln!(
        out,
        r##"  <text x="20" y="{:.1}" font-size="12" font-weight="600" text-anchor="middle" fill="#111827" transform="rotate(-90 20 {:.1})">Overlapping Allan Deviation σ_A(τ) (Eötvös)</text>"##,
        pt + 0.5 * ph,
        pt + 0.5 * ph
    );
    let _ = writeln!(out, "</svg>");
    out
}

/// Simple viridis-like perceptually ordered RGB ramp for `t ∈ [0, 1]`.
fn viridis_hex(t: f64) -> String {
    let u = t.clamp(0.0, 1.0);
    let stops: [(f64, [f64; 3]); 5] = [
        (0.00, [68.0, 1.0, 84.0]),
        (0.25, [59.0, 82.0, 139.0]),
        (0.50, [33.0, 145.0, 140.0]),
        (0.75, [94.0, 201.0, 98.0]),
        (1.00, [253.0, 231.0, 37.0]),
    ];
    let mut rgb = stops[4].1;
    for w in stops.windows(2) {
        if u >= w[0].0 && u <= w[1].0 {
            let f = (u - w[0].0) / (w[1].0 - w[0].0);
            for (k, ch) in rgb.iter_mut().enumerate() {
                *ch = w[0].1[k] + f * (w[1].1[k] - w[0].1[k]);
            }
            break;
        }
    }
    format!(
        "#{:02x}{:02x}{:02x}",
        rgb[0].round() as u8,
        rgb[1].round() as u8,
        rgb[2].round() as u8
    )
}

/// 3. Side-by-side 2D areal full-tensor `‖Γ‖` heatmap (`13×13` tripod grid over rugged border
///    terrain): left panel = Raw (`300+ E` berm/ditch/wall hides tunnel), right panel = CortenForge
///    3D Terrain-Corrected (reveals exact `53°/11°` smuggling tunnel trace cleanly!).
#[must_use]
pub fn svg_terrain_subtraction_heatmap() -> String {
    let n = 13usize;
    let spacing = 1.0; // -6..+6 m at 1 m resolution
    let grid = make_tripod_grid_positions(n, n, spacing, 1.0);
    let terrain = TerrainModel::border_corridor_rugged();
    let az = 53.0_f64.to_radians();
    let dip = 11.0_f64.to_radians();
    let (sa, ca) = az.sin_cos();
    let (sd, cd) = dip.sin_cos();
    let scene = SecurityScene {
        name: "heatmap_tunnel".into(),
        targets: vec![Anomaly::InfiniteTunnel {
            label: "tunnel".into(),
            axis_point_m: [1.6 * ca, -1.6 * sa, -6.5],
            axis_dir: [sa * cd, ca * cd, -sd],
            radius_m: 1.0,
            density_contrast: -grad_core::materials::HOST_ROCK_DENSITY,
        }],
        clutter: Vec::new(),
    };

    let mut raw_norm = vec![0.0_f64; n * n];
    let mut corr_norm = vec![0.0_f64; n * n];
    let mut raw_max = 1e-6_f64;
    let mut corr_max = 1e-6_f64;

    for (idx, &pos) in grid.iter().enumerate() {
        let p = Point3::from(pos);
        let t_pull = terrain.pull_at_m(&p);
        let s_pull = scene.total_pull_at_m(&p);
        let rn = (t_pull + s_pull).tensor_norm_e();
        let cn = s_pull.tensor_norm_e();
        raw_norm[idx] = rn;
        corr_norm[idx] = cn;
        raw_max = raw_max.max(rn);
        corr_max = corr_max.max(cn);
    }

    let w = 940.0_f64;
    let h = 440.0_f64;
    let cell = 24.0_f64;
    let map_sz = cell * n as f64;
    let y0 = 72.0_f64;
    let x_left = 68.0_f64;
    let x_right = 492.0_f64;

    let mut out = String::with_capacity(24_576);
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">"#
    );
    let _ = writeln!(out, r##"  <rect width="{w}" height="{h}" fill="#ffffff"/>"##);
    let _ = writeln!(
        out,
        r##"  <text x="470" y="28" font-size="16" font-weight="700" text-anchor="middle" fill="#111827">Layer 5B: 3D CortenForge Terrain Subtraction Reveals 53°/11° Smuggling Tunnel</text>"##
    );

    let panels = [
        (
            x_left,
            format!("Raw Field (Berm+Ditch+Wall+Tunnel, max {raw_max:.0} E)"),
            &raw_norm,
            raw_max,
        ),
        (
            x_right,
            format!("After 3D Terrain Subtraction (max {corr_max:.1} E)"),
            &corr_norm,
            corr_max,
        ),
    ];

    for (px, title, vals, vmax) in &panels {
        let _ = writeln!(
            out,
            r##"  <text x="{:.1}" y="58" font-size="12" font-weight="600" text-anchor="middle" fill="#1f2937">{}</text>"##,
            px + 0.5 * map_sz,
            esc(title)
        );
        for ix in 0..n {
            for iy in 0..n {
                let v = vals[ix * n + iy];
                let col = viridis_hex(v / *vmax);
                let rx = px + ix as f64 * cell;
                let ry = y0 + (n - 1 - iy) as f64 * cell; // +Y upward
                let _ = writeln!(
                    out,
                    r#"  <rect x="{rx:.1}" y="{ry:.1}" width="{cell:.1}" height="{cell:.1}" fill="{col}"/>"#
                );
            }
        }
        let _ = writeln!(
            out,
            r##"  <rect x="{px:.1}" y="{y0:.1}" width="{map_sz:.1}" height="{map_sz:.1}" fill="none" stroke="#111827" stroke-width="1.2"/>"##
        );
        let _ = writeln!(
            out,
            r##"  <text x="{:.1}" y="{:.1}" font-size="11" text-anchor="middle" fill="#4b5563">X (-6 m .. +6 m)</text>"##,
            px + 0.5 * map_sz,
            y0 + map_sz + 22.0
        );
        // Dedicated numeric viridis colorbar alongside each panel (0 .. vmax E)
        let cb_x = px + map_sz + 12.0;
        let cb_w = 14.0_f64;
        let n_bins = 28usize;
        let bin_h = map_sz / n_bins as f64;
        for b in 0..n_bins {
            let frac = 1.0 - (b as f64 + 0.5) / n_bins as f64;
            let col = viridis_hex(frac);
            let by = y0 + b as f64 * bin_h;
            let _ = writeln!(
                out,
                r#"  <rect x="{cb_x:.1}" y="{by:.1}" width="{cb_w:.1}" height="{:.1}" fill="{col}"/>"#,
                bin_h + 0.5
            );
        }
        let _ = writeln!(
            out,
            r##"  <rect x="{cb_x:.1}" y="{y0:.1}" width="{cb_w:.1}" height="{map_sz:.1}" fill="none" stroke="#374151" stroke-width="0.9"/>"##
        );
        for (frac, lbl) in [
            (0.0_f64, format!("{vmax:.0} E")),
            (0.5, format!("{:.0} E", 0.5 * vmax)),
            (1.0, "0 E".to_string()),
        ] {
            let ty = y0 + frac * map_sz + 4.0;
            let _ = writeln!(
                out,
                r##"  <text x="{:.1}" y="{ty:.1}" font-size="10" fill="#374151">{lbl}</text>"##,
                cb_x + cb_w + 5.0
            );
        }
    }

    // Overlay true 53° tunnel strike line on the right (corrected) panel!
    let to_rx = |xm: f64| x_right + ((xm + 6.0) / 12.0) * map_sz;
    let to_ry = |ym: f64| y0 + ((6.0 - ym) / 12.0) * map_sz;
    let (x_a, y_a) = (1.6 * ca - 5.5 * sa, -1.6 * sa - 5.5 * ca);
    let (x_b, y_b) = (1.6 * ca + 5.5 * sa, -1.6 * sa + 5.5 * ca);
    let _ = writeln!(
        out,
        r##"  <line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#ffffff" stroke-width="2.2" stroke-dasharray="6,4"/>"##,
        to_rx(x_a.clamp(-6.0, 6.0)),
        to_ry(y_a.clamp(-6.0, 6.0)),
        to_rx(x_b.clamp(-6.0, 6.0)),
        to_ry(y_b.clamp(-6.0, 6.0))
    );
    let _ = writeln!(
        out,
        r##"  <text x="20" y="{:.1}" font-size="11" text-anchor="middle" fill="#4b5563" transform="rotate(-90 20 {:.1})">Y (-6 m South Ditch .. +6 m North Berm)</text>"##,
        y0 + 0.5 * map_sz,
        y0 + 0.5 * map_sz
    );
    let _ = writeln!(out, "</svg>");
    out
}

/// 4. Grouped log-scale horizontal bar chart comparing all frontier classes across Quiet Tripod,
///    Urban Tripod (D9 tilt), and Mobile `1.0 m/s` Drive-By (Nav-Grade Gimbal + QA-3000 FF).
#[must_use]
pub fn svg_multi_env_corridor_trade(
    multi_env: &[MultiEnvSurveyComparison],
    mobile_nav: &[MobileDrivebyPlan],
) -> String {
    let w = 860.0_f64;
    let h = 460.0_f64;
    let (pl, pr, pt, pb) = (158.0, 175.0, 62.0, 56.0);
    let pw = w - pl - pr;
    let ph = h - pt - pb;

    let (sx0, sx1) = (0.0_f64, 3.2_f64); // 1σ .. ~1585σ (log10)
    let x_of = |snr: f64| pl + ((snr.max(1.0).log10() - sx0) / (sx1 - sx0)).clamp(0.0, 1.0) * pw;

    let mut out = String::with_capacity(12_288);
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">"#
    );
    let _ = writeln!(out, r##"  <rect width="{w}" height="{h}" fill="#ffffff"/>"##);
    let _ = writeln!(
        out,
        r##"  <text x="{pl}" y="28" font-size="16" font-weight="700" fill="#111827">Multi-Environment 100 m Corridor Worst-Case SNR (10 m Deep Tunnel)</text>"##
    );
    let _ = writeln!(
        out,
        r##"  <text x="{pl}" y="46" font-size="11" fill="#4b5563">Exact D11 HᵀH GLS / 6-ch SNR &amp; D12 Nav-Gimbal+QA-3000 1.0 m/s continuous drive-by</text>"##
    );
    let _ = writeln!(
        out,
        r##"  <rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#f9fafb" stroke="#d1d5db"/>"##
    );

    for s in [1.0_f64, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0] {
        let x = x_of(s);
        let (col, sw, dash) = if (s - 5.0).abs() < 1e-6 {
            ("#dc2626", "1.8", r#" stroke-dasharray="5,3""#)
        } else {
            ("#e5e7eb", "1.0", "")
        };
        let _ = writeln!(
            out,
            r#"  <line x1="{x:.1}" y1="{pt}" x2="{x:.1}" y2="{:.1}" stroke="{col}" stroke-width="{sw}"{dash}/>"#,
            pt + ph
        );
        let _ = writeln!(
            out,
            r#"  <text x="{x:.1}" y="{:.1}" font-size="11" text-anchor="middle" fill="{col_txt}">{s}σ</text>"#,
            pt + ph + 18.0,
            col_txt = if (s - 5.0).abs() < 1e-6 { "#dc2626" } else { "#4b5563" }
        );
    }

    let n_groups = multi_env.len().max(1);
    let group_h = ph / n_groups as f64;
    let bar_h = (group_h * 0.24).clamp(10.0, 18.0);

    for (gi, row) in multi_env.iter().enumerate() {
        let gy = pt + gi as f64 * group_h + 10.0;
        let _ = writeln!(
            out,
            r##"  <text x="{:.1}" y="{:.1}" font-size="12" font-weight="600" text-anchor="end" fill="#111827">{}</text>"##,
            pl - 10.0,
            gy + 1.5 * bar_h + 4.0,
            esc(&row.variant_id)
        );

        let mob_snr = mobile_nav
            .iter()
            .find(|m| m.variant_id == row.variant_id)
            .map_or(row.mobile.worst_case_snr, |m| m.worst_case_snr);

        let bars = [
            (row.quiet.worst_case_snr, "#2563eb"),
            (row.urban.worst_case_snr, "#d97706"),
            (mob_snr, "#7c3aed"),
        ];
        for (bi, (snr, col)) in bars.iter().enumerate() {
            let by = gy + bi as f64 * (bar_h + 3.0);
            let bw = (x_of(*snr) - pl).max(2.0);
            let _ = writeln!(
                out,
                r#"  <rect x="{pl:.1}" y="{by:.1}" width="{bw:.1}" height="{bar_h:.1}" fill="{col}" rx="2"/>"#
            );
            let _ = writeln!(
                out,
                r##"  <text x="{:.1}" y="{:.1}" font-size="10" fill="#1f2937">{snr:.1}σ</text>"##,
                pl + bw + 5.0,
                by + bar_h - 3.0
            );
        }
    }

    let lx = pl + pw + 16.0;
    let legends = [
        ("Quiet Tripod", "#2563eb"),
        ("Urban Tripod (D9)", "#d97706"),
        ("Mobile Nav-Gimbal", "#7c3aed"),
        ("5σ Detection Spec", "#dc2626"),
    ];
    for (i, (label, col)) in legends.iter().enumerate() {
        let ly = pt + 22.0 + i as f64 * 26.0;
        let _ = writeln!(
            out,
            r#"  <rect x="{lx:.1}" y="{:.1}" width="14" height="10" fill="{col}" rx="2"/>"#,
            ly - 8.0
        );
        let _ = writeln!(
            out,
            r##"  <text x="{:.1}" y="{ly:.1}" font-size="11" fill="#1f2937">{}</text>"##,
            lx + 20.0,
            esc(label)
        );
    }

    let _ = writeln!(
        out,
        r##"  <text x="{:.1}" y="{:.1}" font-size="12" font-weight="600" text-anchor="middle" fill="#111827">Worst-Case Single-Station Detection SNR (log scale)</text>"##,
        pl + 0.5 * pw,
        h - 14.0
    );
    let _ = writeln!(out, "</svg>");
    out
}

/// Write an SVG string to `path`, creating parent directories automatically.
pub fn write_svg(path: &Path, svg: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, svg).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_svg(svg: &str) {
        assert!(svg.starts_with("<svg "));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(!svg.contains("NaN"), "SVG must not contain NaN");
        assert!(!svg.contains("inf"), "SVG must not contain inf");
        assert!(svg.len() > 800);
    }

    #[test]
    fn svg_generators_produce_valid_clean_markup() {
        assert_valid_svg(&svg_seismic_and_platform_asd());
        assert_valid_svg(&svg_allan_deviation_closure(
            &[0.5, 1.0, 2.0, 5.0, 10.0],
            &[0.032, 0.021, 0.014, 0.007, 0.007],
            &[0.046, 0.033, 0.023, 0.015, 0.010],
            "test closure",
        ));
        assert_valid_svg(&svg_terrain_subtraction_heatmap());
    }
}
