const std = @import("std");
const zmath = @import("zmath");

pub const Ray = struct {
    origin: [3]f32,
    direction: [3]f32,
};

pub const Projection = union(enum) {
    perspective: Perspective,
    orthographic: Orthographic,

    pub const Perspective = struct {
        fov_y_rad: f32 = std.math.degreesToRadians(45.0),
        near: f32 = 0.05,
        far: f32 = 500.0,
    };

    pub const Orthographic = struct {
        half_height: f32 = 5.0,
        near: f32 = -100.0,
        far: f32 = 100.0,
    };
};

pub const Camera = struct {
    position: [3]f32 = .{ 0.0, 1.4, 3.2 },
    target: [3]f32 = .{ 0.0, 1.0, 0.0 },
    up: [3]f32 = .{ 0.0, 1.0, 0.0 },
    projection: Projection = .{ .perspective = .{} },

    pub fn setOrbit(
        self: *Camera,
        target: [3]f32,
        distance: f32,
        yaw_rad: f32,
        pitch_rad: f32,
    ) void {
        const clamped_pitch = std.math.clamp(pitch_rad, -1.5, 1.5);
        const clamped_dist = @max(distance, 0.05);
        const cos_p = @cos(clamped_pitch);
        self.target = target;
        self.position = .{
            target[0] + clamped_dist * cos_p * @sin(yaw_rad),
            target[1] + clamped_dist * @sin(clamped_pitch),
            target[2] + clamped_dist * cos_p * @cos(yaw_rad),
        };
        self.up = .{ 0.0, 1.0, 0.0 };
    }

    pub fn viewMatrix(self: Camera) zmath.Mat {
        const eye = zmath.f32x4(self.position[0], self.position[1], self.position[2], 1.0);
        const focus = zmath.f32x4(self.target[0], self.target[1], self.target[2], 1.0);
        const up = zmath.f32x4(self.up[0], self.up[1], self.up[2], 0.0);
        return zmath.lookAtRh(eye, focus, up);
    }

    pub fn projMatrix(self: Camera, aspect: f32) zmath.Mat {
        const safe_aspect = if (aspect > 1e-4) aspect else 1.0;
        return switch (self.projection) {
            .perspective => |p| zmath.perspectiveFovRh(p.fov_y_rad, safe_aspect, p.near, p.far),
            .orthographic => |o| zmath.orthographicRh(
                o.half_height * 2.0 * safe_aspect,
                o.half_height * 2.0,
                o.near,
                o.far,
            ),
        };
    }

    pub fn viewProjMatrix(self: Camera, aspect: f32) zmath.Mat {
        return zmath.mul(self.viewMatrix(), self.projMatrix(aspect));
    }

    pub fn screenRay(
        self: Camera,
        x_px: f32,
        y_px: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) ?Ray {
        if (viewport_w <= 0.0 or viewport_h <= 0.0) return null;
        const aspect = viewport_w / viewport_h;
        const inv_vp = zmath.inverse(self.viewProjMatrix(aspect));

        const ndc_x = (2.0 * x_px / viewport_w) - 1.0;
        const ndc_y = 1.0 - (2.0 * y_px / viewport_h);

        const near_h = zmath.mul(zmath.f32x4(ndc_x, ndc_y, 0.0, 1.0), inv_vp);
        const far_h = zmath.mul(zmath.f32x4(ndc_x, ndc_y, 1.0, 1.0), inv_vp);
        if (@abs(near_h[3]) < 1e-7 or @abs(far_h[3]) < 1e-7) return null;

        const near_p = near_h / @as(zmath.Vec, @splat(near_h[3]));
        const far_p = far_h / @as(zmath.Vec, @splat(far_h[3]));
        const delta = far_p - near_p;
        const len = zmath.length3(delta)[0];
        if (len < 1e-7) return null;
        const dir = delta / @as(zmath.Vec, @splat(len));

        return .{
            .origin = .{ near_p[0], near_p[1], near_p[2] },
            .direction = .{ dir[0], dir[1], dir[2] },
        };
    }
};

/// 2D camera for sprites, tilemaps, and 2D games in pixel or world units.
pub const Camera2D = struct {
    position: [2]f32 = .{ 0.0, 0.0 },
    zoom: f32 = 1.0,
    rotation_rad: f32 = 0.0,

    pub fn screenToWorld(
        self: Camera2D,
        screen_x: f32,
        screen_y: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) [2]f32 {
        const safe_zoom = @max(self.zoom, 1e-4);
        const cx = (screen_x - viewport_w * 0.5) / safe_zoom;
        const cy = (screen_y - viewport_h * 0.5) / safe_zoom;
        const c = @cos(self.rotation_rad);
        const s = @sin(self.rotation_rad);
        return .{
            self.position[0] + cx * c - cy * s,
            self.position[1] + cx * s + cy * c,
        };
    }

    pub fn worldToScreen(
        self: Camera2D,
        world_x: f32,
        world_y: f32,
        viewport_w: f32,
        viewport_h: f32,
    ) [2]f32 {
        const dx = world_x - self.position[0];
        const dy = world_y - self.position[1];
        const c = @cos(-self.rotation_rad);
        const s = @sin(-self.rotation_rad);
        const rx = dx * c - dy * s;
        const ry = dx * s + dy * c;
        return .{
            viewport_w * 0.5 + rx * self.zoom,
            viewport_h * 0.5 + ry * self.zoom,
        };
    }
};

test "camera screen ray points along forward axis at viewport center" {
    const cam: Camera = .{
        .position = .{ 0.0, 0.0, 5.0 },
        .target = .{ 0.0, 0.0, 0.0 },
    };
    const ray = cam.screenRay(400.0, 300.0, 800.0, 600.0).?;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ray.direction[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ray.direction[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), ray.direction[2], 1e-4);
}

test "camera2d screen and world transforms round trip" {
    const cam: Camera2D = .{
        .position = .{ 100.0, -50.0 },
        .zoom = 2.0,
        .rotation_rad = 0.5,
    };
    const w = cam.screenToWorld(250.0, 180.0, 800.0, 600.0);
    const s = cam.worldToScreen(w[0], w[1], 800.0, 600.0);
    try std.testing.expectApproxEqAbs(@as(f32, 250.0), s[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 180.0), s[1], 1e-3);
}
