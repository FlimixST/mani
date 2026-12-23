const std = @import("std");

pub const zmath = @import("zmath");
pub const zstbi = @import("zstbi");
pub const zmesh = @import("zmesh");
pub const zaudio = @import("zaudio");
pub const zgpu = @import("zgpu");
pub const zbullet = @import("zbullet");
pub const zmmd = @import("zmmd");

pub const core = struct {
    pub const handle = @import("core/handle.zig");
    pub const Handle = handle.Handle;
    pub const Pool = handle.Pool;
    pub const color = @import("core/color.zig");
    pub const LinearColor = color.LinearColor;
    pub const Transform = @import("core/transform.zig").Transform;
    pub const surface = @import("core/surface.zig");
    pub const NativeSurface = surface.NativeSurface;
    pub const SurfaceConfig = surface.SurfaceConfig;
    pub const AlphaMode = surface.AlphaMode;
    pub const PresentMode = surface.PresentMode;
    pub const input = @import("core/input.zig");
    pub const InputState = input.InputState;
    pub const WindowHost = input.WindowHost;
    pub const asset = @import("core/asset.zig");
    pub const AssetData = asset.AssetData;
    pub const image = @import("core/image.zig");
    pub const DecodedImage = image.DecodedImage;
    pub const image_loader = @import("core/image_loader.zig");
    pub const AsyncImageLoader = image_loader.AsyncImageLoader;
    pub const CompletedImage = image_loader.CompletedImage;
};

pub const gpu = struct {
    pub const device = @import("gpu/device.zig");
    pub const Device = device.Device;
    pub const SurfaceTarget = device.SurfaceTarget;
    pub const RenderTarget = device.RenderTarget;
    pub const texture = @import("gpu/texture.zig");
    pub const GpuTexture = texture.GpuTexture;
    pub const texture_cache = @import("gpu/texture_cache.zig");
    pub const TextureCache = texture_cache.TextureCache;
    pub const CachedTexture = texture_cache.CachedTexture;
    pub const shader = @import("gpu/shader.zig");
    pub const buffer = @import("gpu/buffer.zig");
    pub const DynamicBuffer = buffer.DynamicBuffer;
};

pub const scene = struct {
    pub const camera = @import("scene/camera.zig");
    pub const Camera = camera.Camera;
    pub const Camera2D = camera.Camera2D;
    pub const Ray = camera.Ray;
    pub const Projection = camera.Projection;
    pub const Frustum = @import("scene/frustum.zig").Frustum;
    pub const particles = @import("scene/particles.zig");
    pub const ParticleSystem = particles.ParticleSystem;
    pub const ParticlePool = particles.ParticlePool;
    pub const ParticleId = particles.ParticleSystemId;
    pub const ParticleShape = particles.ParticleShape;
    pub const EmitterConfig = particles.EmitterConfig;
    pub const GpuParticle = particles.GpuParticle;
    pub const world = @import("scene/world.zig");
    pub const World = world.World;
    pub const Node = world.Node;
    pub const NodeId = world.NodeId;
    pub const ModelId = world.ModelId;
    pub const LightId = world.LightId;
    pub const Light = world.Light;
    pub const LightKind = world.LightKind;
    pub const DirectionalLight = world.DirectionalLight;
    pub const ToneMapper = world.ToneMapper;
    pub const PostSettings = world.PostSettings;
    pub const SkySettings = world.SkySettings;
};

pub const render3d = @import("render3d/root.zig");
pub const render2d = @import("render2d/root.zig");
pub const ui = @import("ui/root.zig");
pub const anim = @import("anim/root.zig");
pub const formats = @import("formats/root.zig");
pub const physics = @import("physics/root.zig");
pub const audio = @import("audio/root.zig");

pub const version = "0.2.0";

/// Initializes global C-library allocators used by z3d dependencies.
pub fn initGlobal(gpa: std.mem.Allocator) !void {
    zmesh.init(gpa);
    errdefer zmesh.deinit();
    try zstbi.init(gpa);
    errdefer zstbi.deinit();
    zbullet.init(gpa);
    errdefer zbullet.deinit();
    zaudio.init(gpa);
}

pub fn deinitGlobal() void {
    zaudio.deinit();
    zbullet.deinit();
    zstbi.deinit();
    zmesh.deinit();
}

test {
    _ = @import("core/handle.zig");
    _ = @import("core/color.zig");
    _ = @import("core/transform.zig");
    _ = @import("core/surface.zig");
    _ = @import("core/input.zig");
    _ = @import("core/asset.zig");
    _ = @import("core/image.zig");
    _ = @import("core/image_loader.zig");
    _ = @import("gpu/device.zig");
    _ = @import("gpu/texture.zig");
    _ = @import("gpu/texture_cache.zig");
    _ = @import("gpu/shader.zig");
    _ = @import("gpu/buffer.zig");
    _ = @import("scene/camera.zig");
    _ = @import("scene/frustum.zig");
    _ = @import("scene/particles.zig");
    _ = @import("scene/world.zig");
    _ = @import("render3d/uniforms.zig");
    _ = @import("render3d/ibl.zig");
    _ = @import("render3d/model_store.zig");
    _ = @import("render3d/pipelines.zig");
    _ = @import("render3d/renderer.zig");
    _ = @import("render2d/sprite_batch.zig");
    _ = @import("render2d/ui_renderer.zig");
    _ = @import("ui/atlas.zig");
    _ = @import("ui/svg.zig");
    _ = @import("ui/font.zig");
    _ = @import("ui/draw_list.zig");
    _ = @import("formats/mmd.zig");
    _ = @import("formats/gltf.zig");
    _ = @import("anim/skeleton.zig");
    _ = @import("anim/morph.zig");
    _ = @import("anim/gltf_anim.zig");
    _ = @import("physics/mmd_bullet.zig");
    _ = @import("physics/world_physics.zig");
    _ = @import("audio/engine.zig");
}

test "global dependency init and deinit" {
    try initGlobal(std.testing.allocator);
    defer deinitGlobal();

    const v = zmath.f32x4(1.0, 2.0, 3.0, 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 3.7416575), zmath.length3(v)[0], 1e-4);

    const w = zbullet.initWorld();
    defer w.deinit();
    w.setGravity(&.{ 0.0, -9.81, 0.0 });
}
