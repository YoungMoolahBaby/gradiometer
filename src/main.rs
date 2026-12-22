//! gradiometer: making a gradiometer, modelled with CortenForge.

use cortenforge::cf_geometry::Aabb;
use cortenforge::mesh::types::IndexedMesh;
use cortenforge::sim::types::Pose;

fn main() {
    // No instrument yet: this only proves the CortenForge import works.
    println!("gradiometer is wired to CortenForge 0.10.0");
    println!("  sim::types::Pose          {} bytes", size_of::<Pose>());
    println!(
        "  mesh::types::IndexedMesh  {} bytes",
        size_of::<IndexedMesh>()
    );
    println!("  cf_geometry::Aabb         {} bytes", size_of::<Aabb>());
}
