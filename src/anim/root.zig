pub const skeleton = @import("skeleton.zig");
pub const morph = @import("morph.zig");
pub const gltf_anim = @import("gltf_anim.zig");

pub const Skeleton = skeleton.Skeleton;
pub const BoneState = skeleton.BoneState;
pub const VmdBoneClip = skeleton.VmdBoneClip;
pub const MorphState = morph.MorphState;
pub const VmdMorphClip = morph.VmdMorphClip;
pub const GltfRig = gltf_anim.GltfRig;
pub const BlendOptions = gltf_anim.BlendOptions;
pub const Interpolation = gltf_anim.Interpolation;

test {
    _ = skeleton;
    _ = morph;
    _ = gltf_anim;
}
