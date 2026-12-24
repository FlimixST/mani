use glam::Mat4;

use crate::core::handle::{Handle, Pool};
use crate::core::transform::Transform;
use crate::scene::camera::{Camera, Camera2D};

pub struct NodeTag;
pub struct ModelTag;
pub struct LightTag;

pub type NodeId = Handle<NodeTag>;
pub type ModelId = Handle<ModelTag>;
pub type LightId = Handle<LightTag>;

pub const MAX_SCENE_LIGHTS: usize = 256;
pub const MAX_HIERARCHY_DEPTH: u8 = 32;

#[derive(Copy, Clone, Debug)]
pub struct DirectionalLight {
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub ambient_color: [f32; 3],
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: [-0.4, -0.7, -0.6],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            ambient_color: [0.35, 0.35, 0.4],
        }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LightKind {
    #[default]
    Point = 0,
    Spot = 1,
}

#[derive(Copy, Clone, Debug)]
pub struct Light {
    pub kind: LightKind,
    pub position: [f32; 3],
    pub range: f32,
    pub color: [f32; 3],
    pub intensity: f32,
    pub direction: [f32; 3],
    pub inner_cone_rad: f32,
    pub outer_cone_rad: f32,
    pub visible: bool,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            kind: LightKind::Point,
            position: [0.0, 2.0, 0.0],
            range: 8.0,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            direction: [0.0, -1.0, 0.0],
            inner_cone_rad: 18.0_f32.to_radians(),
            outer_cone_rad: 32.0_f32.to_radians(),
            visible: true,
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ToneMapper {
    #[default]
    Agx = 0,
    Aces = 1,
    None = 2,
}

#[derive(Copy, Clone, Debug)]
pub struct PostSettings {
    pub tone_mapper: ToneMapper,
    pub bloom_threshold: f32,
    pub bloom_intensity: f32,
    pub exposure: f32,
    pub tint: [f32; 3],
    pub saturation: f32,
    pub contrast: f32,
    pub vignette_strength: f32,
    pub vignette_softness: f32,
    pub dof_focus: f32,
    pub dof_range: f32,
    pub dof_strength: f32,
    pub ssao_strength: f32,
    pub ssao_radius: f32,
    pub chromatic_aberration: f32,
    pub glitch: f32,
    pub grain: f32,
    pub time_seconds: f32,
    pub custom_shader: Option<u32>,
    pub custom_params: [[f32; 4]; 4],
}

impl Default for PostSettings {
    fn default() -> Self {
        Self {
            tone_mapper: ToneMapper::Agx,
            bloom_threshold: 1.0,
            bloom_intensity: 0.22,
            exposure: 1.0,
            tint: [1.0, 1.0, 1.0],
            saturation: 1.0,
            contrast: 1.0,
            vignette_strength: 0.0,
            vignette_softness: 0.5,
            dof_focus: 3.0,
            dof_range: 1.5,
            dof_strength: 0.0,
            ssao_strength: 0.0,
            ssao_radius: 1.5,
            chromatic_aberration: 0.0,
            glitch: 0.0,
            grain: 0.0,
            time_seconds: 0.0,
            custom_shader: None,
            custom_params: [[0.0; 4]; 4],
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct FogSettings {
    pub enabled: bool,
    pub color: [f32; 3],
    pub start: f32,
    pub end: f32,
    pub density: f32,
    pub exponential: bool,
}

impl Default for FogSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            color: [0.05, 0.06, 0.09],
            start: 10.0,
            end: 80.0,
            density: 0.02,
            exponential: false,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct SkySettings {
    pub enabled: bool,
    pub zenith_color: [f32; 3],
    pub horizon_color: [f32; 3],
    pub ground_color: [f32; 3],
    pub sun_disk_size: f32,
    pub ibl_intensity: f32,
}

impl Default for SkySettings {
    fn default() -> Self {
        Self {
            enabled: false,
            zenith_color: [0.14, 0.34, 0.72],
            horizon_color: [0.68, 0.80, 0.94],
            ground_color: [0.18, 0.16, 0.15],
            sun_disk_size: 0.996,
            ibl_intensity: 0.6,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Node {
    pub model: ModelId,
    pub transform: Transform,
    pub parent: NodeId,
    pub visible: bool,
    pub cull_enabled: bool,
    pub world_matrix: Mat4,
    pub world_visible: bool,
    pub color_tint: [f32; 4],
    pub emissive_add: [f32; 4],
    dirty: bool,
    world_version: u64,
    parent_version: u64,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            model: ModelId::INVALID,
            transform: Transform::IDENTITY,
            parent: NodeId::INVALID,
            visible: true,
            cull_enabled: true,
            world_matrix: Mat4::IDENTITY,
            world_visible: true,
            color_tint: [1.0, 1.0, 1.0, 1.0],
            emissive_add: [0.0, 0.0, 0.0, 0.0],
            dirty: true,
            world_version: 0,
            parent_version: 0,
        }
    }
}

pub struct World {
    pub camera: Camera,
    pub camera_2d: Camera2D,
    pub sun: DirectionalLight,
    pub post: PostSettings,
    pub sky: SkySettings,
    pub fog: FogSettings,
    pub shadow_splits: [f32; 3],
    pub clear_color: [f32; 4],
    pub frustum_culling: bool,
    pub nodes: Pool<Node, NodeTag>,
    pub lights: Pool<Light, LightTag>,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    pub fn new() -> Self {
        Self {
            camera: Camera::default(),
            camera_2d: Camera2D::default(),
            sun: DirectionalLight::default(),
            post: PostSettings::default(),
            sky: SkySettings::default(),
            fog: FogSettings::default(),
            shadow_splits: [10.0, 35.0, 120.0],
            clear_color: [0.0, 0.0, 0.0, 1.0],
            frustum_culling: true,
            nodes: Pool::new(),
            lights: Pool::new(),
        }
    }

    pub fn spawn(&mut self, model: ModelId, transform: Transform) -> NodeId {
        self.nodes.insert(Node {
            model,
            transform,
            dirty: true,
            ..Default::default()
        })
    }

    pub fn despawn(&mut self, id: NodeId) -> bool {
        if !self.nodes.contains(id) {
            return false;
        }
        for (_, node) in self.nodes.iter_mut() {
            if node.parent == id {
                node.parent = NodeId::INVALID;
                node.dirty = true;
            }
        }
        self.nodes.remove(id).is_some()
    }

    pub fn get_node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id)
    }

    pub fn get_node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.get_mut(id)
    }

    pub fn set_transform(&mut self, id: NodeId, transform: Transform) {
        if let Some(node) = self.nodes.get_mut(id) {
            node.transform = transform;
            node.dirty = true;
        }
    }

    pub fn set_visible(&mut self, id: NodeId, visible: bool) {
        if let Some(node) = self.nodes.get_mut(id) {
            node.visible = visible;
            node.dirty = true;
        }
    }

    pub fn set_parent(&mut self, child_id: NodeId, parent_id: NodeId) -> bool {
        if !self.nodes.contains(child_id) {
            return false;
        }
        if !parent_id.is_valid() {
            if let Some(child) = self.nodes.get_mut(child_id) {
                child.parent = NodeId::INVALID;
                child.dirty = true;
            }
            return true;
        }
        if parent_id == child_id || !self.nodes.contains(parent_id) {
            return false;
        }

        let mut cursor = parent_id;
        let mut depth = 0u8;
        while cursor.is_valid() {
            if cursor == child_id || depth >= MAX_HIERARCHY_DEPTH {
                return false;
            }
            let Some(cur_node) = self.nodes.get(cursor) else {
                break;
            };
            cursor = cur_node.parent;
            depth += 1;
        }

        if let Some(child) = self.nodes.get_mut(child_id) {
            child.parent = parent_id;
            child.dirty = true;
        }
        true
    }

    pub fn add_light(&mut self, light: Light) -> Option<LightId> {
        if (self.lights.len() as usize) >= MAX_SCENE_LIGHTS {
            return None;
        }
        Some(self.lights.insert(light))
    }

    pub fn remove_light(&mut self, id: LightId) -> bool {
        self.lights.remove(id).is_some()
    }

    pub fn get_light(&self, id: LightId) -> Option<&Light> {
        self.lights.get(id)
    }

    pub fn get_light_mut(&mut self, id: LightId) -> Option<&mut Light> {
        self.lights.get_mut(id)
    }

    /// Recomputes cached world matrices and inherited visibility for dirty nodes.
    pub fn update_transforms(&mut self) {
        let ids: Vec<NodeId> = self.nodes.iter().map(|(id, _)| id).collect();
        for id in ids {
            self.resolve_node(id, 0);
        }
    }

    fn resolve_node(&mut self, id: NodeId, depth: u8) -> (Mat4, bool, u64) {
        let Some((parent, dirty, visible, world_matrix, world_visible, world_version)) =
            self.nodes.get(id).map(|n| {
                (
                    n.parent,
                    n.dirty,
                    n.visible,
                    n.world_matrix,
                    n.world_visible,
                    n.world_version,
                )
            })
        else {
            return (Mat4::IDENTITY, false, 0);
        };

        if !parent.is_valid() || depth >= MAX_HIERARCHY_DEPTH {
            if dirty {
                let node = self.nodes.get_mut(id).unwrap();
                node.world_matrix = node.transform.matrix();
                node.world_visible = visible;
                node.dirty = false;
                node.parent_version = 0;
                node.world_version = node.world_version.wrapping_add(1);
                return (node.world_matrix, node.world_visible, node.world_version);
            }
            return (world_matrix, world_visible, world_version);
        }

        let (parent_mat, parent_vis, parent_ver) = self.resolve_node(parent, depth + 1);
        let node = self.nodes.get_mut(id).unwrap();
        if !node.dirty && node.parent_version == parent_ver {
            return (node.world_matrix, node.world_visible, node.world_version);
        }

        let local = node.transform.matrix();
        node.world_matrix = parent_mat * local;
        node.world_visible = node.visible && parent_vis;
        node.dirty = false;
        node.parent_version = parent_ver;
        node.world_version = node.world_version.wrapping_add(1);
        (node.world_matrix, node.world_visible, node.world_version)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_supports_hierarchy_visibility_cycle_rejection_and_despawn() {
        let mut w = World::new();
        let parent = w.spawn(ModelId::INVALID, Transform::from_position(10.0, 0.0, 0.0));
        let child = w.spawn(ModelId::INVALID, Transform::from_position(0.0, 2.0, 0.0));

        assert!(w.set_parent(child, parent));
        assert!(!w.set_parent(parent, child));

        w.set_visible(parent, false);
        w.update_transforms();

        let child_node = w.get_node(child).unwrap();
        assert!((child_node.world_matrix.w_axis.x - 10.0).abs() < 1e-5);
        assert!((child_node.world_matrix.w_axis.y - 2.0).abs() < 1e-5);
        assert!(!child_node.world_visible);

        assert!(w.despawn(parent));
        assert!(w.get_node(parent).is_none());
        w.update_transforms();
        let child_node = w.get_node(child).unwrap();
        assert!(child_node.world_visible);
        assert!(child_node.world_matrix.w_axis.x.abs() < 1e-5);
    }
}
