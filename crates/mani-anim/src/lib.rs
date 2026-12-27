//! Skeletal animation, morph target, and glTF 2.0 loading facade over
//! `myth_animation` and `myth_assets`.

pub use myth_animation;
pub use myth_assets;
pub use myth_core;
pub use myth_resources;
pub use myth_scene;

pub use myth_animation::{
    ActionHandle, AnimationAction, AnimationClip, AnimationEvent, AnimationMask, AnimationMixer,
    AnimationSystem, AnimationTarget, Binder, ClipBinding, EventContext, EventCursor,
    EventInterval, FiredEvent, FrameCrossingStep, Interpolatable, InterpolationMode, KeyframeTrack,
    LoopMode, MAX_ANIMATION_EVENTS_PER_UPDATE, MorphWeightData, PlaybackPolicy, Rig, TargetPath,
    Track, TrackBinding, TrackData, TrackMeta,
};
pub use myth_assets::{
    AssetLoadingProgress, AssetServer, AssetSource, GltfLoader, Prefab, PrefabHandle, PrefabNode,
    PrefabSkeleton, SceneExt, SharedPrefab,
};
pub use myth_core::{
    AssetError, Error as MythError, MAX_MORPH_TARGETS, Result as MythResult, SkeletonKey,
};
pub use myth_scene::{BindMode, Skeleton, SkinBinding};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyframe_track_interpolates_morph_weights() {
        let mut start = MorphWeightData::allocate(2);
        start.weights[0] = 0.0;
        start.weights[1] = 1.0;

        let mut end = MorphWeightData::allocate(2);
        end.weights[0] = 1.0;
        end.weights[1] = 0.0;

        let track = KeyframeTrack::new(vec![0.0, 1.0], vec![start, end], InterpolationMode::Linear);
        let mid = track.sample(0.5);
        assert_eq!(mid.weights.len(), 2);
        assert!((mid.weights[0] - 0.5).abs() < 1e-5);
        assert!((mid.weights[1] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn gltf_loader_rejects_invalid_bytes() {
        let assets = AssetServer::new();
        let err = GltfLoader::load_from_bytes_sync(b"not a valid glb".to_vec(), assets);
        assert!(err.is_err());
    }
}
