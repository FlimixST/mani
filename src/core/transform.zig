const std = @import("std");
const zmath = @import("zmath");

/// 3D TRS transform using a unit quaternion [x, y, z, w].
pub const Transform = struct {
    position: [3]f32 = .{ 0.0, 0.0, 0.0 },
    rotation: [4]f32 = .{ 0.0, 0.0, 0.0, 1.0 },
    scale: [3]f32 = .{ 1.0, 1.0, 1.0 },

    pub const identity: Transform = .{};

    pub fn fromPosition(x: f32, y: f32, z: f32) Transform {
        return .{ .position = .{ x, y, z } };
    }

    pub fn fromEuler(pitch_rad: f32, yaw_rad: f32, roll_rad: f32) Transform {
        const q = zmath.quatFromRollPitchYaw(pitch_rad, yaw_rad, roll_rad);
        return .{ .rotation = .{ q[0], q[1], q[2], q[3] } };
    }

    pub fn fromAxisAngle(axis: [3]f32, angle_rad: f32) Transform {
        const v = zmath.f32x4(axis[0], axis[1], axis[2], 0.0);
        const q = zmath.quatFromNormAxisAngle(zmath.normalize3(v), angle_rad);
        return .{ .rotation = .{ q[0], q[1], q[2], q[3] } };
    }

    pub fn setEuler(self: *Transform, pitch_rad: f32, yaw_rad: f32, roll_rad: f32) void {
        const q = zmath.quatFromRollPitchYaw(pitch_rad, yaw_rad, roll_rad);
        self.rotation = .{ q[0], q[1], q[2], q[3] };
    }

    pub fn matrix(self: Transform) zmath.Mat {
        const s = zmath.scaling(self.scale[0], self.scale[1], self.scale[2]);
        const q = zmath.f32x4(
            self.rotation[0],
            self.rotation[1],
            self.rotation[2],
            self.rotation[3],
        );
        const r = zmath.matFromQuat(zmath.normalize4(q));
        const t = zmath.translation(self.position[0], self.position[1], self.position[2]);
        return zmath.mul(zmath.mul(s, r), t);
    }

    pub fn lerp(a: Transform, b: Transform, t: f32) Transform {
        const qa = zmath.f32x4(a.rotation[0], a.rotation[1], a.rotation[2], a.rotation[3]);
        const qb = zmath.f32x4(b.rotation[0], b.rotation[1], b.rotation[2], b.rotation[3]);
        const q = zmath.slerp(qa, qb, t);
        return .{
            .position = .{
                a.position[0] + (b.position[0] - a.position[0]) * t,
                a.position[1] + (b.position[1] - a.position[1]) * t,
                a.position[2] + (b.position[2] - a.position[2]) * t,
            },
            .rotation = .{ q[0], q[1], q[2], q[3] },
            .scale = .{
                a.scale[0] + (b.scale[0] - a.scale[0]) * t,
                a.scale[1] + (b.scale[1] - a.scale[1]) * t,
                a.scale[2] + (b.scale[2] - a.scale[2]) * t,
            },
        };
    }
};

test "transform matrix applies scale, rotation, then translation" {
    var tf = Transform.fromAxisAngle(.{ 0.0, 1.0, 0.0 }, std.math.pi * 0.5);
    tf.position = .{ 3.0, 4.0, 5.0 };
    tf.scale = .{ 2.0, 2.0, 2.0 };

    const m = tf.matrix();
    const p = zmath.mul(zmath.f32x4(1.0, 0.0, 0.0, 1.0), m);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), p[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), p[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), p[2], 1e-4);
}
