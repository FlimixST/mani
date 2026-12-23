pub const mmd = @import("mmd.zig");
pub const gltf = @import("gltf.zig");

pub const fromPmx = mmd.fromPmx;
pub const fromPmxWithOptions = mmd.fromPmxWithOptions;
pub const loadGltfFile = gltf.loadFile;
pub const LoadedGltf = gltf.LoadedGltf;

test {
    _ = mmd;
    _ = gltf;
}
