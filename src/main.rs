//! Prints the checks, then what they let us say about the instrument so far.

use cortenforge::cf_design::Solid;
use gradiometer::gravity::Lumps;
use gradiometer::study::{Device, NOMINAL, signal, void_mass};
use gradiometer::{checks, exact};
use nalgebra::{Point3, Vector3};

const STEEL: f64 = 7850.0;
const ALUMINIUM: f64 = 2700.0;

fn main() {
    let checks = checks::all();
    println!("Checks against known answers (off / allowed)");
    for check in &checks {
        let verdict = if check.passes() { "ok  " } else { "FAIL" };
        println!(
            "  {verdict} {:<54} {:.1e} / {:.1e}",
            check.what, check.off, check.limit
        );
    }

    println!("\nSignals, in Eotvos, at 3, 5 and 10 m");
    for (what, mass) in [
        ("tunnel, a void 2 m across", void_mass(1.0)),
        ("chamber, a void 4 m across", void_mass(2.0)),
        ("a person", 70.0),
    ] {
        let [a, b, c] = [3.0, 5.0, 10.0].map(|r| signal(mass, r));
        println!("  {what:<28} {a:8.2} {b:8.2} {c:8.2}");
    }

    println!("\nThe instrument's own gravity, in Eotvos (vertical)");
    let side = (0.2 / STEEL).cbrt() * 1e3;
    let half = Vector3::repeat(side / 2.0);
    let below = Point3::new(0.0, 0.0, -30.0);
    let block = Lumps::new(&Solid::cuboid(half).translate(below.coords), STEEL, 0.5);
    let cut_up = block.pull(&Point3::origin()).eotvos()[(2, 2)];
    let exactly = exact::cuboid(&below, &half, STEEL, &Point3::origin()).eotvos()[(2, 2)];
    println!("  200 g steel block 3 cm below   {cut_up:7.1} (exact {exactly:.1})");
    for half_height in [20.0, 25.0, 30.0, 35.0] {
        let can =
            Solid::cylinder(33.0, half_height + 3.0).subtract(Solid::cylinder(30.0, half_height));
        let lumps = Lumps::new(&can, ALUMINIUM, 0.5);
        let own = lumps.pull(&Point3::origin()).eotvos()[(2, 2)];
        println!(
            "  middle of a {:.0} x {:.0} mm can, {:3.0} g {own:7.1}",
            60.0,
            2.0 * half_height,
            lumps.mass() * 1e3
        );
    }

    println!("\nThe study's middle device, by how stiff its springs are");
    println!("  spring     hidden by heat, 100 s   moves for 10 E   sags under gravity");
    for f0 in [1000.0, 100.0, 10.0, 3.0] {
        let device = Device { f0, ..NOMINAL };
        println!(
            "  {f0:5.0} Hz   {:14.2} E {:19.1e} m {:15.1e} m",
            device.floor(100.0),
            device.movement(10.0),
            device.sag()
        );
    }

    if checks.iter().any(|check| !check.passes()) {
        std::process::exit(1);
    }
}
