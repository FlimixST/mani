use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use mani_anim::{Pose, safe_normalize_quat, safe_slerp};
use mani_core::{SkinWeights, StaticVertex};

use crate::pmx::SdefVertex;

/// Per-vertex PMX skinning formula selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MmdSkinKind {
    #[default]
    Lbs,
    Sdef,
    Qdef,
}

/// Reusable scratch buffer for zero-allocation CPU MMD skinning (BDEF, SDEF, and QDEF).
#[derive(Debug, Clone, Default)]
pub struct MmdSkinner {
    world_quats: Vec<Quat>,
    dual_quats: Vec<DualQuat>,
}

impl MmdSkinner {
    /// Allocates per-bone scratch buffers for a skeleton of `bone_count` bones.
    #[must_use]
    pub fn new(bone_count: usize) -> Self {
        Self {
            world_quats: vec![Quat::IDENTITY; bone_count],
            dual_quats: vec![DualQuat::IDENTITY; bone_count],
        }
    }

    /// Skins `src_vertices` (already morphed in rest space) into `dst_vertices` using
    /// `pose` matrices, applying BDEF (LBS), SDEF (spherical deform), and QDEF (dual quaternion).
    pub fn skin(
        &mut self,
        pose: &Pose,
        src_vertices: &[StaticVertex],
        skin_weights: &[SkinWeights],
        skin_kinds: &[MmdSkinKind],
        sdef_vertices: &[SdefVertex],
        dst_vertices: &mut [StaticVertex],
    ) {
        let vertex_count = src_vertices
            .len()
            .min(skin_weights.len())
            .min(dst_vertices.len());
        let skin_mats = pose.skin_matrices();
        let world_mats = pose.world_matrices();
        let bone_count = skin_mats.len().min(world_mats.len());
        if vertex_count == 0 || bone_count == 0 {
            return;
        }

        self.prepare_bones(skin_mats, world_mats, bone_count);
        skin_batch(
            &src_vertices[..vertex_count],
            &skin_weights[..vertex_count],
            skin_kinds,
            sdef_vertices,
            &skin_mats[..bone_count],
            &self.world_quats[..bone_count],
            &self.dual_quats[..bone_count],
            &mut dst_vertices[..vertex_count],
        );
    }

    fn prepare_bones(&mut self, skin_mats: &[Mat4], world_mats: &[Mat4], bone_count: usize) {
        if self.world_quats.len() < bone_count {
            self.world_quats.resize(bone_count, Quat::IDENTITY);
        }
        if self.dual_quats.len() < bone_count {
            self.dual_quats.resize(bone_count, DualQuat::IDENTITY);
        }
        for i in 0..bone_count {
            self.world_quats[i] = extract_rotation_quat(world_mats[i]);
            self.dual_quats[i] = DualQuat::from_mat4(skin_mats[i]);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DualQuat {
    real: Quat,
    dual: Quat,
}

impl DualQuat {
    const IDENTITY: Self = Self {
        real: Quat::IDENTITY,
        dual: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
    };

    #[inline]
    fn from_mat4(mat: Mat4) -> Self {
        let real = extract_rotation_quat(mat);
        let t = mat.w_axis.truncate();
        let pure_t = Quat::from_xyzw(t.x, t.y, t.z, 0.0);
        let dual = (pure_t * real) * 0.5;
        Self { real, dual }
    }
}

#[allow(clippy::too_many_arguments)]
fn skin_batch(
    src_vertices: &[StaticVertex],
    skin_weights: &[SkinWeights],
    skin_kinds: &[MmdSkinKind],
    sdef_vertices: &[SdefVertex],
    skin_mats: &[Mat4],
    world_quats: &[Quat],
    dual_quats: &[DualQuat],
    dst_vertices: &mut [StaticVertex],
) {
    let max_bone = skin_mats.len() - 1;
    for i in 0..src_vertices.len() {
        let v = src_vertices[i];
        let sw = skin_weights[i];
        let kind = skin_kinds.get(i).copied().unwrap_or(MmdSkinKind::Lbs);

        let pos = Vec3::from_array(v.position);
        let normal = Vec3::from_array(v.normal);
        let tangent = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);

        let (out_pos, out_normal, out_tangent) = match kind {
            MmdSkinKind::Sdef => {
                if let Some(sdef) = sdef_vertices.get(i)
                    && sdef.c_flag[3] > 0.5
                {
                    skin_sdef(
                        pos,
                        normal,
                        tangent,
                        sw,
                        sdef,
                        skin_mats,
                        world_quats,
                        max_bone,
                    )
                } else {
                    skin_lbs(pos, normal, tangent, sw, skin_mats, max_bone)
                }
            }
            MmdSkinKind::Qdef => skin_qdef(pos, normal, tangent, sw, dual_quats, max_bone),
            MmdSkinKind::Lbs => skin_lbs(pos, normal, tangent, sw, skin_mats, max_bone),
        };

        dst_vertices[i] = StaticVertex::new(
            out_pos,
            out_normal,
            v.uv.into(),
            Vec4::new(out_tangent.x, out_tangent.y, out_tangent.z, v.tangent[3]),
        );
    }
}

#[inline]
fn skin_lbs(
    pos: Vec3,
    normal: Vec3,
    tangent: Vec3,
    sw: SkinWeights,
    skin_mats: &[Mat4],
    max_bone: usize,
) -> (Vec3, Vec3, Vec3) {
    let j0 = usize::from(sw.joints[0]).min(max_bone);
    let j1 = usize::from(sw.joints[1]).min(max_bone);
    let j2 = usize::from(sw.joints[2]).min(max_bone);
    let j3 = usize::from(sw.joints[3]).min(max_bone);

    let m = skin_mats[j0] * sw.weights[0]
        + skin_mats[j1] * sw.weights[1]
        + skin_mats[j2] * sw.weights[2]
        + skin_mats[j3] * sw.weights[3];

    let out_pos = m.transform_point3(pos);
    let rot = Mat3::from_mat4(m);
    let out_normal = (rot * normal).try_normalize().unwrap_or(Vec3::Y);
    let out_tangent = (rot * tangent).try_normalize().unwrap_or(Vec3::X);
    (out_pos, out_normal, out_tangent)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn skin_sdef(
    pos: Vec3,
    normal: Vec3,
    tangent: Vec3,
    sw: SkinWeights,
    sdef: &SdefVertex,
    skin_mats: &[Mat4],
    world_quats: &[Quat],
    max_bone: usize,
) -> (Vec3, Vec3, Vec3) {
    let i0 = usize::from(sw.joints[0]).min(max_bone);
    let i1 = usize::from(sw.joints[1]).min(max_bone);
    let w0 = sw.weights[0];
    let w1 = 1.0 - w0;

    let center = Vec3::new(sdef.c_flag[0], sdef.c_flag[1], sdef.c_flag[2]);
    let cr0 = Vec3::new(sdef.cr0_pad[0], sdef.cr0_pad[1], sdef.cr0_pad[2]);
    let cr1 = Vec3::new(sdef.cr1_pad[0], sdef.cr1_pad[1], sdef.cr1_pad[2]);

    // Match saba PMXModel.cpp SDEF: slerp world bone rotations and blend shifted centers cr0/cr1.
    let q_blend = safe_slerp(world_quats[i0], world_quats[i1], w1);
    let rot_mat = Mat3::from_quat(q_blend);

    let out_pos = rot_mat * (pos - center)
        + skin_mats[i0].transform_point3(cr0) * w0
        + skin_mats[i1].transform_point3(cr1) * w1;
    let out_normal = (rot_mat * normal).try_normalize().unwrap_or(Vec3::Y);
    let out_tangent = (rot_mat * tangent).try_normalize().unwrap_or(Vec3::X);
    (out_pos, out_normal, out_tangent)
}

#[inline]
fn skin_qdef(
    pos: Vec3,
    normal: Vec3,
    tangent: Vec3,
    sw: SkinWeights,
    dual_quats: &[DualQuat],
    max_bone: usize,
) -> (Vec3, Vec3, Vec3) {
    let mut real = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    let mut dual = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    let mut ref_real: Option<Quat> = None;

    for slot in 0..4 {
        let w = sw.weights[slot];
        if w <= 0.0 {
            continue;
        }
        let dq = dual_quats[usize::from(sw.joints[slot]).min(max_bone)];
        let sign = match ref_real {
            Some(reference) if reference.dot(dq.real) < 0.0 => -1.0,
            Some(_) => 1.0,
            None => {
                ref_real = Some(dq.real);
                1.0
            }
        };
        let ws = w * sign;
        real = Quat::from_xyzw(
            real.x + dq.real.x * ws,
            real.y + dq.real.y * ws,
            real.z + dq.real.z * ws,
            real.w + dq.real.w * ws,
        );
        dual = Quat::from_xyzw(
            dual.x + dq.dual.x * ws,
            dual.y + dq.dual.y * ws,
            dual.z + dq.dual.z * ws,
            dual.w + dq.dual.w * ws,
        );
    }

    let len = real.length();
    if len <= 1e-6 || !len.is_finite() {
        return (pos, normal, tangent);
    }
    let inv_len = 1.0 / len;
    let q_r = Quat::from_xyzw(
        real.x * inv_len,
        real.y * inv_len,
        real.z * inv_len,
        real.w * inv_len,
    );
    let q_d = Quat::from_xyzw(
        dual.x * inv_len,
        dual.y * inv_len,
        dual.z * inv_len,
        dual.w * inv_len,
    );

    let t_q = (q_d * 2.0) * q_r.conjugate();
    let translation = Vec3::new(t_q.x, t_q.y, t_q.z);

    let out_pos = q_r * pos + translation;
    let out_normal = (q_r * normal).try_normalize().unwrap_or(Vec3::Y);
    let out_tangent = (q_r * tangent).try_normalize().unwrap_or(Vec3::X);
    (out_pos, out_normal, out_tangent)
}

#[inline]
fn extract_rotation_quat(mat: Mat4) -> Quat {
    let x = mat.x_axis.truncate().try_normalize().unwrap_or(Vec3::X);
    let y = mat.y_axis.truncate().try_normalize().unwrap_or(Vec3::Y);
    let z = mat.z_axis.truncate().try_normalize().unwrap_or(Vec3::Z);
    safe_normalize_quat(Quat::from_mat3(&Mat3::from_cols(x, y, z)))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use glam::Vec2;
    use mani_anim::{Bone, Skeleton};
    use mani_core::Transform;

    use super::*;

    fn two_bone_twist_pose(angle: f32) -> (Skeleton, Pose) {
        let skeleton = Skeleton::new(vec![
            Bone {
                name: "upper".to_owned(),
                parent: None,
                rest_local: Transform::IDENTITY,
                inverse_bind: Mat4::IDENTITY,
            },
            Bone {
                name: "lower".to_owned(),
                parent: Some(0),
                rest_local: Transform::from_position(Vec3::new(0.0, 1.0, 0.0)),
                inverse_bind: Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
            },
        ]);
        let mut pose = Pose::from_skeleton(&skeleton);
        pose.local_transforms_mut()[1].rotation = Quat::from_rotation_y(angle);
        pose.compute_matrices(&skeleton);
        (skeleton, pose)
    }

    #[test]
    fn sdef_and_qdef_preserve_radial_volume_under_180_degree_twist() {
        let (_skeleton, pose) = two_bone_twist_pose(PI);
        let src = vec![StaticVertex::new(
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::X,
            Vec2::ZERO,
            Vec4::W,
        )];
        let sw = vec![SkinWeights {
            joints: [0, 1, 0, 0],
            weights: [0.5, 0.5, 0.0, 0.0],
        }];
        let sdef = vec![SdefVertex {
            c_flag: [0.0, 1.0, 0.0, 1.0],
            cr0_pad: [0.0, 1.0, 0.0, 0.0],
            cr1_pad: [0.0, 1.0, 0.0, 0.0],
        }];

        let mut skinner = MmdSkinner::new(2);
        let mut out_lbs = src.clone();
        let mut out_sdef = src.clone();
        let mut out_qdef = src.clone();

        skinner.skin(&pose, &src, &sw, &[MmdSkinKind::Lbs], &sdef, &mut out_lbs);
        skinner.skin(&pose, &src, &sw, &[MmdSkinKind::Sdef], &sdef, &mut out_sdef);
        skinner.skin(&pose, &src, &sw, &[MmdSkinKind::Qdef], &sdef, &mut out_qdef);

        // LBS collapses radial distance to 0 at 180 deg twist (candy-wrapper artifact).
        let lbs_r = Vec3::new(out_lbs[0].position[0], 0.0, out_lbs[0].position[2]).length();
        assert!(lbs_r < 1e-4, "expected LBS collapse, got r={lbs_r}");

        // SDEF and QDEF both preserve radius == 1.0 at 90 deg midpoint twist.
        let sdef_r = Vec3::new(out_sdef[0].position[0], 0.0, out_sdef[0].position[2]).length();
        let qdef_r = Vec3::new(out_qdef[0].position[0], 0.0, out_qdef[0].position[2]).length();
        assert!((sdef_r - 1.0).abs() < 1e-4, "SDEF radius was {sdef_r}");
        assert!((qdef_r - 1.0).abs() < 1e-4, "QDEF radius was {qdef_r}");
    }
}
