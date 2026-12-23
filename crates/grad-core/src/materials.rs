//! Engineering material constants for proof masses, flexures, and enclosures.
//!
//! Every value cites standard published literature (NIST, MatWeb, LIGO/Virgo flexure literature,
//! ASM Handbook). Internal loss `phi = 1/Q` for flexures is a vacuum-regime room-temperature
//! reference; real assemblies must earn their `Q` by avoiding clamping/gas losses.

use serde::{Deserialize, Serialize};

/// Material properties in SI units.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Material {
    pub name: &'static str,
    /// Density, kg/m³.
    pub density: f64,
    /// Young's modulus, Pa.
    pub youngs_modulus: f64,
    /// Poisson's ratio.
    pub poisson: f64,
    /// Yield / practical design stress limit, Pa (for brittle ceramics/Si, safe tensile design limit).
    pub design_stress: f64,
    /// Linear coefficient of thermal expansion, 1/K.
    pub cte: f64,
    /// Thermoelastic modulus coefficient `(1/E) dE/dT`, 1/K.
    pub tc_modulus: f64,
    /// Intrinsic structural loss angle `phi = 1/Q` in moderate vacuum at room temp (flexure regime).
    pub loss_angle: f64,
    /// Specific heat capacity `c_p`, J/(kg·K) (for Zener/Lifshitz-Roukes thermoelastic damping).
    pub specific_heat: f64,
    /// Thermal conductivity `κ_th`, W/(m·K).
    pub thermal_cond: f64,
    /// Literature source note.
    pub source: &'static str,
}

impl Material {
    /// Shear modulus `G = E / (2 (1 + ν))`, Pa.
    #[must_use]
    pub fn shear_modulus(&self) -> f64 {
        self.youngs_modulus / (2.0 * (1.0 + self.poisson))
    }

    /// Quality factor `Q = 1 / phi`.
    #[must_use]
    pub fn q_factor(&self) -> f64 {
        1.0 / self.loss_angle
    }

    /// Thermal diffusivity `χ = κ_th / (ρ c_p)`, m²/s.
    #[must_use]
    pub fn thermal_diffusivity(&self) -> f64 {
        self.thermal_cond / (self.density * self.specific_heat)
    }
}

/// Fused silica (Corning 7980 / Suprasil) — gold standard for room-temp high-Q monolithic flexures
/// (LIGO suspensions, UWA torsion balances). Note positive `tc_modulus`.
pub const FUSED_SILICA: Material = Material {
    name: "Fused Silica (Suprasil)",
    density: 2201.0,
    youngs_modulus: 72.7e9,
    poisson: 0.17,
    design_stress: 50e6, // conservative safe working tensile stress (pristine fibers reach >1 GPa)
    cte: 0.55e-6,
    tc_modulus: 1.8e-4, // +180 ppm/K (Spinner 1956 / Cagnoli)
    loss_angle: 1e-6,   // Q ~ 1e6 demonstrated in monolithic fused silica flexures in vacuum
    specific_heat: 740.0,
    thermal_cond: 1.38,
    source: "Corning 7980 datasheet; Cagnoli et al., Phys. Lett. A 272 (2000)",
};

/// Single-crystal silicon `<100>` — MEMS & mesoscale etched flexures (Glasgow Wee-g).
pub const SILICON: Material = Material {
    name: "Single-Crystal Silicon",
    density: 2329.0,
    youngs_modulus: 130.0e9, // <100> in-plane; <110> is 169 GPa
    poisson: 0.28,
    design_stress: 300e6, // conservative etched-Si design limit (fracture >1 GPa)
    cte: 2.6e-6,
    tc_modulus: -6.0e-5, // -60 ppm/K (Hopcroft et al., JMEMS 2010)
    loss_angle: 1e-5,    // Q ~ 1e5 in vacuum for mesoscale etched flexures
    specific_heat: 700.0,
    thermal_cond: 148.0,
    source: "Hopcroft et al., JMEMS 19 (2010); Middlemiss et al., Nature 531 (2016)",
};

/// Ni-Span-C 902 (Elinvar-class Fe-Ni-Cr-Ti) — near-zero thermoelastic modulus drift for precision springs.
pub const NI_SPAN_C: Material = Material {
    name: "Ni-Span-C 902 (Elinvar)",
    density: 8150.0,
    youngs_modulus: 190.0e9,
    poisson: 0.29,
    design_stress: 600e6,
    cte: 7.6e-6,
    tc_modulus: 1.0e-5, // tuned to ±10 ppm/K via heat treatment (Special Metals datasheet)
    loss_angle: 2e-4,   // Q ~ 5,000 in vacuum
    specific_heat: 500.0,
    thermal_cond: 12.1,
    source: "Special Metals Ni-Span-C 902 datasheet (thermoelastic alloy)",
};

/// Maraging steel C300 — ultra-high-strength wire-EDM flexure / GAS blade steel.
pub const MARAGING_STEEL: Material = Material {
    name: "Maraging Steel C300",
    density: 8000.0,
    youngs_modulus: 190.0e9,
    poisson: 0.30,
    design_stress: 1200e6, // yield ~1900 MPa, 1.6x margin
    cte: 10.1e-6,
    tc_modulus: -2.5e-4, // ~-250 ppm/K (ASM Handbook; Cella et al. Virgo GAS)
    loss_angle: 3e-4,    // Q ~ 3,300 (Virgo GAS maraging blades)
    specific_heat: 452.0,
    thermal_cond: 25.5,
    source: "ASM Handbook; Cella et al., Nucl. Instrum. Methods A 540 (2005)",
};

/// Titanium Ti-6Al-4V — lightweight stiff structural frame / flexure option.
pub const TI_6AL_4V: Material = Material {
    name: "Titanium Ti-6Al-4V",
    density: 4430.0,
    youngs_modulus: 113.8e9,
    poisson: 0.34,
    design_stress: 550e6,
    cte: 8.6e-6,
    tc_modulus: -4.0e-4,
    loss_angle: 2e-4, // Q ~ 5,000
    specific_heat: 526.0,
    thermal_cond: 6.7,
    source: "ASM Aerospace Specification Metals",
};

/// Invar 36 (Fe-36Ni) — ultra-low CTE housing & optical bench to kill thermal self-gravity drift.
pub const INVAR_36: Material = Material {
    name: "Invar 36",
    density: 8050.0,
    youngs_modulus: 141.0e9,
    poisson: 0.26,
    design_stress: 200e6,
    cte: 1.2e-6, // ~1.2 ppm/K at 20 °C (NIST / Carpenter)
    tc_modulus: 4.8e-4,
    loss_angle: 5e-4,
    specific_heat: 515.0,
    thermal_cond: 10.5,
    source: "Carpenter Technology Invar 36 datasheet",
};

/// Sintered Tungsten (W) — compact high-density proof masses (minimizes size & self-gravity cross-talk).
pub const TUNGSTEN: Material = Material {
    name: "Tungsten (W)",
    density: 19_250.0,
    youngs_modulus: 411.0e9,
    poisson: 0.28,
    design_stress: 500e6,
    cte: 4.5e-6,
    tc_modulus: -1.1e-4,
    loss_angle: 5e-4,
    specific_heat: 132.0,
    thermal_cond: 173.0,
    source: "CRC Handbook of Chemistry and Physics",
};

/// Aluminium 6061-T6 — standard housing reference (as in Step 1).
pub const AL_6061: Material = Material {
    name: "Aluminium 6061-T6",
    density: 2700.0,
    youngs_modulus: 68.9e9,
    poisson: 0.33,
    design_stress: 200e6,
    cte: 23.6e-6,
    tc_modulus: -5.0e-4,
    loss_angle: 5e-4,
    specific_heat: 896.0,
    thermal_cond: 167.0,
    source: "ASM Handbook",
};

/// Beryllium Copper (C17200) — non-magnetic precision flexure alloy.
pub const CU_BE: Material = Material {
    name: "Beryllium Copper C17200",
    density: 8250.0,
    youngs_modulus: 128.0e9,
    poisson: 0.30,
    design_stress: 700e6,
    cte: 17.8e-6,
    tc_modulus: -3.5e-4,
    loss_angle: 2e-4,
    specific_heat: 420.0,
    thermal_cond: 105.0,
    source: "Materion Alloy 25 (C17200) datasheet",
};

/// Annealed Mu-Metal (HyMu-80 / ASTM A753 Alloy 4, ~80% Ni-Fe-Mo) — high-μ magnetic shielding.
pub const MU_METAL: Material = Material {
    name: "Mu-Metal (HyMu-80)",
    density: 8740.0,
    youngs_modulus: 200.0e9,
    poisson: 0.29,
    design_stress: 150e6, // dead-soft after hydrogen anneal; mount on Al/Ti support liner
    cte: 12.6e-6,
    tc_modulus: -3.0e-4,
    loss_angle: 1e-3,
    specific_heat: 494.0,
    thermal_cond: 33.0,
    source: "Carpenter HyMu-80 / ASTM A753 Alloy 4 datasheet",
};

/// PEEK (Victrex 450G) — ultra-low-outgassing vacuum-compatible polymer for caging stops & standoffs.
pub const PEEK: Material = Material {
    name: "PEEK (Victrex 450G)",
    density: 1320.0,
    youngs_modulus: 3.6e9,
    poisson: 0.40,
    design_stress: 65e6,
    cte: 47.0e-6,
    tc_modulus: -2.0e-3,
    loss_angle: 5e-3,
    specific_heat: 1340.0,
    thermal_cond: 0.25,
    source: "Victrex PEEK 450G datasheet (NASA ASTM E595 low-outgassing vacuum grade)",
};

/// Standard host rock density used in the study, kg/m³.
pub const HOST_ROCK_DENSITY: f64 = 2500.0;
/// Reinforced concrete density, kg/m³.
pub const CONCRETE_DENSITY: f64 = 2400.0;
/// Lead shielding density (for contraband/portal scenarios), kg/m³.
pub const LEAD_DENSITY: f64 = 11_340.0;
