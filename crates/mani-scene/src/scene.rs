use glam::{Mat4, Quat, Vec3};
use mani_core::{DirtyTracker, Handle, Pool, Transform, Version};

use crate::components::ComponentStore;
use crate::error::SceneError;

/// Generational handle identifying an entity in a [`Scene`].
pub type EntityId = Handle<EntityNode>;

/// Node stored in a [`Scene`] hierarchy.
///
/// Fields are private so all mutations go through [`Scene`] and update dirty tracking.
#[derive(Debug, Clone)]
pub struct EntityNode {
    name: Option<String>,
    local_transform: Transform,
    world_matrix: Mat4,
    local_visible: bool,
    world_visible: bool,
    parent: Option<EntityId>,
    children: Vec<EntityId>,
    dirty: bool,
    in_dirty_roots: bool,
}

impl EntityNode {
    fn new(name: Option<String>, local_transform: Transform) -> Self {
        Self {
            name,
            local_transform,
            world_matrix: local_transform.to_mat4(),
            local_visible: true,
            world_visible: true,
            parent: None,
            children: Vec::new(),
            dirty: true,
            in_dirty_roots: true,
        }
    }

    #[inline]
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    #[inline]
    pub const fn local_transform(&self) -> Transform {
        self.local_transform
    }

    #[inline]
    pub const fn world_matrix(&self) -> Mat4 {
        self.world_matrix
    }

    #[inline]
    pub fn world_position(&self) -> Vec3 {
        self.world_matrix.w_axis.truncate()
    }

    #[inline]
    pub const fn is_visible(&self) -> bool {
        self.local_visible
    }

    #[inline]
    pub const fn is_world_visible(&self) -> bool {
        self.world_visible
    }

    #[inline]
    pub const fn parent(&self) -> Option<EntityId> {
        self.parent
    }

    #[inline]
    pub fn children(&self) -> &[EntityId] {
        &self.children
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }
}

#[derive(Debug, Clone, Copy)]
struct TraversalEntry {
    entity: EntityId,
    parent_world: Mat4,
    parent_visible: bool,
    parent_dirty: bool,
}

/// Hierarchical scene graph with encapsulated dirty tracking and typed components.
#[derive(Debug)]
pub struct Scene {
    nodes: Pool<EntityNode>,
    components: ComponentStore,
    dirty: DirtyTracker,
    dirty_roots: Vec<EntityId>,
    traversal_stack: Vec<TraversalEntry>,
    scratch_stack: Vec<EntityId>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    pub fn new() -> Self {
        Self {
            nodes: Pool::new(),
            components: ComponentStore::new(),
            dirty: DirtyTracker::new_clean(),
            dirty_roots: Vec::new(),
            traversal_stack: Vec::new(),
            scratch_stack: Vec::new(),
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: Pool::with_capacity(capacity),
            components: ComponentStore::new(),
            dirty: DirtyTracker::new_clean(),
            dirty_roots: Vec::with_capacity(capacity),
            traversal_stack: Vec::with_capacity(capacity),
            scratch_stack: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn contains(&self, entity: EntityId) -> bool {
        self.nodes.contains(entity)
    }

    #[inline]
    pub fn node(&self, entity: EntityId) -> Option<&EntityNode> {
        self.nodes.get(entity)
    }

    #[inline]
    pub const fn dirty_tracker(&self) -> &DirtyTracker {
        &self.dirty
    }

    #[inline]
    pub const fn version(&self) -> Version {
        self.dirty.version()
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.dirty.is_dirty()
    }

    pub fn entities(&self) -> impl Iterator<Item = (EntityId, &EntityNode)> {
        self.nodes.iter()
    }

    pub fn spawn(&mut self, transform: Transform) -> Result<EntityId, SceneError> {
        let id = self.nodes.insert(EntityNode::new(None, transform))?;
        self.dirty_roots.push(id);
        self.dirty.mark_dirty();
        Ok(id)
    }

    pub fn spawn_named(
        &mut self,
        name: impl Into<String>,
        transform: Transform,
    ) -> Result<EntityId, SceneError> {
        let id = self
            .nodes
            .insert(EntityNode::new(Some(name.into()), transform))?;
        self.dirty_roots.push(id);
        self.dirty.mark_dirty();
        Ok(id)
    }

    pub fn spawn_child(
        &mut self,
        parent: EntityId,
        transform: Transform,
    ) -> Result<EntityId, SceneError> {
        if !self.nodes.contains(parent) {
            return Err(SceneError::ParentNotFound(parent));
        }
        let child = self.spawn(transform)?;
        self.set_parent(child, Some(parent))?;
        Ok(child)
    }

    /// Removes `entity`, all its descendants, and all components attached to them.
    ///
    /// Runs in O(subtree + parent siblings) without scanning unrelated entities.
    pub fn despawn(&mut self, entity: EntityId) -> bool {
        let Some(parent) = self.nodes.get(entity).map(|node| node.parent) else {
            return false;
        };

        if let Some(parent_id) = parent
            && let Some(parent_node) = self.nodes.get_mut(parent_id)
        {
            parent_node.children.retain(|&child| child != entity);
        }

        let max_steps = self.nodes.len();
        let mut steps = 0;
        self.scratch_stack.clear();
        self.scratch_stack.push(entity);

        while let Some(current) = self.scratch_stack.pop() {
            steps += 1;
            assert!(steps <= max_steps);

            if let Some(node) = self.nodes.remove(current) {
                self.scratch_stack.extend(node.children);
                self.components.remove_all_for_entity(current);
            }
        }

        self.dirty.mark_dirty();
        true
    }

    pub fn set_name(&mut self, entity: EntityId, name: Option<String>) -> Result<(), SceneError> {
        let node = self
            .nodes
            .get_mut(entity)
            .ok_or(SceneError::EntityNotFound(entity))?;
        node.name = name;
        Ok(())
    }

    pub fn set_transform(
        &mut self,
        entity: EntityId,
        transform: Transform,
    ) -> Result<(), SceneError> {
        let node = self
            .nodes
            .get_mut(entity)
            .ok_or(SceneError::EntityNotFound(entity))?;
        node.local_transform = transform;
        self.mark_subtree_dirty(entity);
        Ok(())
    }

    pub fn set_position(&mut self, entity: EntityId, position: Vec3) -> Result<(), SceneError> {
        self.mutate_transform(entity, |t| t.position = position)
    }

    pub fn set_rotation(&mut self, entity: EntityId, rotation: Quat) -> Result<(), SceneError> {
        self.mutate_transform(entity, |t| t.rotation = rotation)
    }

    pub fn set_scale(&mut self, entity: EntityId, scale: Vec3) -> Result<(), SceneError> {
        self.mutate_transform(entity, |t| t.scale = scale)
    }

    /// Mutates an entity's local transform and marks the entity and its descendants dirty.
    pub fn mutate_transform(
        &mut self,
        entity: EntityId,
        mutate: impl FnOnce(&mut Transform),
    ) -> Result<(), SceneError> {
        let node = self
            .nodes
            .get_mut(entity)
            .ok_or(SceneError::EntityNotFound(entity))?;
        mutate(&mut node.local_transform);
        self.mark_subtree_dirty(entity);
        Ok(())
    }

    pub fn set_visible(&mut self, entity: EntityId, visible: bool) -> Result<(), SceneError> {
        let node = self
            .nodes
            .get_mut(entity)
            .ok_or(SceneError::EntityNotFound(entity))?;
        if node.local_visible != visible {
            node.local_visible = visible;
            self.mark_subtree_dirty(entity);
        }
        Ok(())
    }

    /// Reparents `child` under `new_parent` (or detaches to root when `None`).
    ///
    /// Rejects missing entities and any assignment that would form a cycle.
    pub fn set_parent(
        &mut self,
        child: EntityId,
        new_parent: Option<EntityId>,
    ) -> Result<(), SceneError> {
        let old_parent = self
            .nodes
            .get(child)
            .ok_or(SceneError::EntityNotFound(child))?
            .parent;

        if old_parent == new_parent {
            return Ok(());
        }

        if let Some(parent_id) = new_parent {
            if !self.nodes.contains(parent_id) {
                return Err(SceneError::ParentNotFound(parent_id));
            }
            if self.is_ancestor_or_self(child, parent_id) {
                return Err(SceneError::HierarchyCycle {
                    child,
                    parent: parent_id,
                });
            }
        }

        if let Some(prev_parent) = old_parent
            && let Some(prev_node) = self.nodes.get_mut(prev_parent)
        {
            prev_node.children.retain(|&id| id != child);
        }

        if let Some(child_node) = self.nodes.get_mut(child) {
            child_node.parent = new_parent;
        }

        if let Some(parent_id) = new_parent
            && let Some(parent_node) = self.nodes.get_mut(parent_id)
        {
            parent_node.children.push(child);
        }

        self.mark_subtree_dirty(child);
        Ok(())
    }

    /// Recomputes world matrices and effective visibility for all dirty subtrees.
    ///
    /// Returns immediately when clean and skips clean subtrees by seeding traversal
    /// only from tracked dirty roots.
    pub fn update_transforms(&mut self) {
        if !self.dirty.is_dirty() {
            return;
        }

        self.traversal_stack.clear();
        for id in self.dirty_roots.drain(..) {
            let Some(node) = self.nodes.get_mut(id) else {
                continue;
            };
            node.in_dirty_roots = false;
            if !node.dirty {
                continue;
            }
            let parent = node.parent;

            let (parent_world, parent_visible) = match parent {
                Some(parent_id) => match self.nodes.get(parent_id) {
                    Some(parent_node) => {
                        // A dirty parent (or its ancestor) is also in dirty_roots and will
                        // propagate updates down to this subtree in top-down order.
                        if parent_node.dirty {
                            continue;
                        }
                        (parent_node.world_matrix, parent_node.world_visible)
                    }
                    None => (Mat4::IDENTITY, true),
                },
                None => (Mat4::IDENTITY, true),
            };

            self.traversal_stack.push(TraversalEntry {
                entity: id,
                parent_world,
                parent_visible,
                parent_dirty: true,
            });
        }

        let max_steps = self.nodes.len();
        let mut steps = 0;

        while let Some(entry) = self.traversal_stack.pop() {
            steps += 1;
            assert!(steps <= max_steps);

            let Some(node) = self.nodes.get_mut(entry.entity) else {
                continue;
            };

            let is_dirty = entry.parent_dirty || node.dirty;
            if is_dirty {
                node.world_matrix = entry.parent_world * node.local_transform.to_mat4();
                node.world_visible = entry.parent_visible && node.local_visible;
                node.dirty = false;
            }

            let world = node.world_matrix;
            let visible = node.world_visible;
            for &child in &node.children {
                self.traversal_stack.push(TraversalEntry {
                    entity: child,
                    parent_world: world,
                    parent_visible: visible,
                    parent_dirty: is_dirty,
                });
            }
        }

        self.dirty.mark_clean();
    }

    pub fn insert_component<T: Send + Sync + 'static>(
        &mut self,
        entity: EntityId,
        value: T,
    ) -> Result<Option<T>, SceneError> {
        if !self.nodes.contains(entity) {
            return Err(SceneError::EntityNotFound(entity));
        }
        Ok(self.components.insert(entity, value))
    }

    pub fn component<T: Send + Sync + 'static>(&self, entity: EntityId) -> Option<&T> {
        if !self.nodes.contains(entity) {
            return None;
        }
        self.components.get::<T>(entity)
    }

    pub fn component_mut<T: Send + Sync + 'static>(&mut self, entity: EntityId) -> Option<&mut T> {
        if !self.nodes.contains(entity) {
            return None;
        }
        self.components.get_mut::<T>(entity)
    }

    pub fn remove_component<T: Send + Sync + 'static>(&mut self, entity: EntityId) -> Option<T> {
        self.components.remove::<T>(entity)
    }

    pub fn components_iter<T: Send + Sync + 'static>(
        &self,
    ) -> impl Iterator<Item = (EntityId, &T)> {
        self.components.iter::<T>()
    }

    pub fn components_iter_mut<T: Send + Sync + 'static>(
        &mut self,
    ) -> impl Iterator<Item = (EntityId, &mut T)> {
        self.components.iter_mut::<T>()
    }

    #[inline]
    pub const fn components(&self) -> &ComponentStore {
        &self.components
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.components.clear();
        self.dirty_roots.clear();
        self.traversal_stack.clear();
        self.scratch_stack.clear();
        self.dirty.mark_dirty();
    }

    fn is_ancestor_or_self(&self, candidate_ancestor: EntityId, target: EntityId) -> bool {
        let max_steps = self.nodes.len();
        let mut steps = 0;
        let mut current = Some(target);

        while let Some(id) = current {
            if id == candidate_ancestor {
                return true;
            }
            steps += 1;
            assert!(steps <= max_steps);
            current = self.nodes.get(id).and_then(|node| node.parent);
        }

        false
    }

    fn mark_subtree_dirty(&mut self, root: EntityId) {
        if let Some(root_node) = self.nodes.get_mut(root) {
            if !root_node.in_dirty_roots {
                root_node.in_dirty_roots = true;
                self.dirty_roots.push(root);
            }
            if root_node.dirty {
                self.dirty.mark_dirty();
                return;
            }
        }

        let max_steps = self.nodes.len();
        let mut steps = 0;
        self.scratch_stack.clear();
        self.scratch_stack.push(root);

        while let Some(id) = self.scratch_stack.pop() {
            steps += 1;
            assert!(steps <= max_steps);

            if let Some(node) = self.nodes.get_mut(id) {
                if node.dirty {
                    continue;
                }
                node.dirty = true;
                self.scratch_stack.extend_from_slice(&node.children);
            }
        }

        self.dirty.mark_dirty();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    struct Health(u32);

    #[derive(Debug, PartialEq)]
    struct Tag(&'static str);

    #[test]
    fn hierarchy_propagates_transforms_visibility_and_dirty_flags() {
        let mut scene = Scene::new();
        let root = scene
            .spawn(Transform::from_position(Vec3::new(10.0, 0.0, 0.0)))
            .unwrap();
        let child = scene
            .spawn_child(root, Transform::from_position(Vec3::new(0.0, 5.0, 0.0)))
            .unwrap();
        let grandchild = scene
            .spawn_child(child, Transform::from_position(Vec3::new(0.0, 0.0, 2.0)))
            .unwrap();

        assert!(scene.is_dirty());
        scene.update_transforms();
        assert!(!scene.is_dirty());
        assert!(!scene.node(grandchild).unwrap().is_dirty());

        let pos = scene.node(grandchild).unwrap().world_position();
        assert!((pos - Vec3::new(10.0, 5.0, 2.0)).length() < 1e-5);

        let v_before = scene.version();
        scene.set_position(root, Vec3::new(20.0, 0.0, 0.0)).unwrap();
        assert_ne!(scene.version(), v_before);
        assert!(scene.node(root).unwrap().is_dirty());
        assert!(scene.node(child).unwrap().is_dirty());
        assert!(scene.node(grandchild).unwrap().is_dirty());

        scene.update_transforms();
        let updated_pos = scene.node(grandchild).unwrap().world_position();
        assert!((updated_pos - Vec3::new(20.0, 5.0, 2.0)).length() < 1e-5);

        scene.set_visible(child, false).unwrap();
        assert!(scene.node(grandchild).unwrap().is_dirty());
        scene.update_transforms();
        assert!(scene.node(root).unwrap().is_world_visible());
        assert!(!scene.node(child).unwrap().is_world_visible());
        assert!(!scene.node(grandchild).unwrap().is_world_visible());
        assert!(scene.node(grandchild).unwrap().is_visible());
    }

    #[test]
    fn set_parent_rejects_self_and_descendant_cycles() {
        let mut scene = Scene::new();
        let a = scene.spawn(Transform::IDENTITY).unwrap();
        let b = scene.spawn_child(a, Transform::IDENTITY).unwrap();
        let c = scene.spawn_child(b, Transform::IDENTITY).unwrap();

        assert!(matches!(
            scene.set_parent(a, Some(a)),
            Err(SceneError::HierarchyCycle { .. })
        ));
        assert!(matches!(
            scene.set_parent(a, Some(c)),
            Err(SceneError::HierarchyCycle { .. })
        ));
        assert_eq!(scene.node(a).unwrap().parent(), None);
        assert_eq!(scene.node(c).unwrap().parent(), Some(b));
    }

    #[test]
    fn despawn_removes_descendants_parent_links_and_components() {
        let mut scene = Scene::new();
        let root = scene.spawn(Transform::IDENTITY).unwrap();
        let branch = scene.spawn_child(root, Transform::IDENTITY).unwrap();
        let leaf = scene.spawn_child(branch, Transform::IDENTITY).unwrap();
        let sibling = scene.spawn_child(root, Transform::IDENTITY).unwrap();

        scene.insert_component(root, Health(100)).unwrap();
        scene.insert_component(branch, Health(50)).unwrap();
        scene.insert_component(leaf, Health(10)).unwrap();
        scene.insert_component(leaf, Tag("leaf")).unwrap();
        scene.insert_component(sibling, Health(75)).unwrap();

        assert!(scene.despawn(branch));
        assert!(!scene.despawn(branch));

        assert!(!scene.contains(branch));
        assert!(!scene.contains(leaf));
        assert!(scene.contains(root));
        assert!(scene.contains(sibling));
        assert_eq!(scene.node(root).unwrap().children(), &[sibling]);

        assert_eq!(scene.components().len::<Health>(), 2);
        assert_eq!(scene.components().len::<Tag>(), 0);
        assert_eq!(scene.component::<Health>(root), Some(&Health(100)));
        assert_eq!(scene.component::<Health>(sibling), Some(&Health(75)));
        assert_eq!(scene.component::<Health>(leaf), None);
        assert!(matches!(
            scene.insert_component(leaf, Health(1)),
            Err(SceneError::EntityNotFound(_))
        ));
    }

    #[test]
    fn dirty_roots_update_only_mutated_subtree_and_preserve_parent_order() {
        let mut scene = Scene::new();
        let root_a = scene
            .spawn(Transform::from_position(Vec3::new(1.0, 0.0, 0.0)))
            .unwrap();
        let child_a = scene
            .spawn_child(root_a, Transform::from_position(Vec3::new(0.0, 2.0, 0.0)))
            .unwrap();
        let root_b = scene
            .spawn(Transform::from_position(Vec3::new(10.0, 0.0, 0.0)))
            .unwrap();
        scene.update_transforms();

        // Dirty child first, then dirty its parent so both enter dirty_roots.
        scene
            .set_position(child_a, Vec3::new(0.0, 5.0, 0.0))
            .unwrap();
        scene
            .set_position(root_a, Vec3::new(4.0, 0.0, 0.0))
            .unwrap();
        assert!(!scene.node(root_b).unwrap().is_dirty());

        scene.update_transforms();
        assert!(!scene.is_dirty());
        assert!(
            (scene.node(child_a).unwrap().world_position() - Vec3::new(4.0, 5.0, 0.0)).length()
                < 1e-5
        );
        assert!(
            (scene.node(root_b).unwrap().world_position() - Vec3::new(10.0, 0.0, 0.0)).length()
                < 1e-5
        );
    }
}
