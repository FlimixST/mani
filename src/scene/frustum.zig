const std = @import("std");
const zmath = @import("zmath");

/// Six normalized frustum planes (nx, ny, nz, d) for WebGPU [0, 1] clip Z.
pub const Frustum = struct {
    planes: [6][4]f32,

    pub fn fromViewProj(vp: zmath.Mat) Frustum {
        const c0 = zmath.f32x4(vp[0][0], vp[1][0], vp[2][0], vp[3][0]);
        const c1 = zmath.f32x4(vp[0][1], vp[1][1], vp[2][1], vp[3][1]);
        const c2 = zmath.f32x4(vp[0][2], vp[1][2], vp[2][2], vp[3][2]);
        const c3 = zmath.f32x4(vp[0][3], vp[1][3], vp[2][3], vp[3][3]);

        return .{
            .planes = .{
                normalizePlane(c3 + c0),
                normalizePlane(c3 - c0),
                normalizePlane(c3 + c1),
                normalizePlane(c3 - c1),
                normalizePlane(c2),
                normalizePlane(c3 - c2),
            },
        };
    }

    pub fn intersectsSphere(self: Frustum, center: [3]f32, radius: f32) bool {
        for (self.planes) |p| {
            const dist = p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3];
            if (dist < -radius) return false;
        }
        return true;
    }

    pub fn intersectsAabb(self: Frustum, min_v: [3]f32, max_v: [3]f32) bool {
        for (self.planes) |p| {
            const px = if (p[0] >= 0.0) max_v[0] else min_v[0];
            const py = if (p[1] >= 0.0) max_v[1] else min_v[1];
            const pz = if (p[2] >= 0.0) max_v[2] else min_v[2];
            if (p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0) {
                return false;
            }
        }
        return true;
    }

    fn normalizePlane(p: zmath.Vec) [4]f32 {
        const len = @sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        if (len < 1e-7) return .{ 0.0, 0.0, 0.0, 0.0 };
        const inv = 1.0 / len;
        return .{ p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv };
    }
};

test "frustum accepts in-view sphere and aabb and rejects behind camera" {
    const cam_mod = @import("camera.zig");
    const cam: cam_mod.Camera = .{
        .position = .{ 0.0, 0.0, 5.0 },
        .target = .{ 0.0, 0.0, 0.0 },
    };
    const f = Frustum.fromViewProj(cam.viewProjMatrix(16.0 / 9.0));

    try std.testing.expect(f.intersectsSphere(.{ 0.0, 0.0, 0.0 }, 0.5));
    try std.testing.expect(!f.intersectsSphere(.{ 0.0, 0.0, 10.0 }, 0.5));

    try std.testing.expect(f.intersectsAabb(.{ -1.0, -1.0, -1.0 }, .{ 1.0, 1.0, 1.0 }));
    try std.testing.expect(!f.intersectsAabb(.{ 50.0, 50.0, -1.0 }, .{ 52.0, 52.0, 1.0 }));
}
