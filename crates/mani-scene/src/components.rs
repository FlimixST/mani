use std::any::{Any, TypeId};
use std::fmt;

use rustc_hash::FxHashMap;

use crate::scene::EntityId;

const EMPTY_SLOT: u32 = u32::MAX;

trait AnyStorage: Any + Send + Sync + fmt::Debug {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn remove_entity(&mut self, entity: EntityId);
    fn clear(&mut self);
}

struct TypedStorage<T> {
    sparse: Vec<u32>,
    dense_entities: Vec<EntityId>,
    dense_values: Vec<T>,
}

impl<T> TypedStorage<T> {
    fn new() -> Self {
        Self {
            sparse: Vec::new(),
            dense_entities: Vec::new(),
            dense_values: Vec::new(),
        }
    }

    #[inline]
    fn dense_index(&self, entity: EntityId) -> Option<usize> {
        let slot = *self.sparse.get(entity.index() as usize)?;
        if slot == EMPTY_SLOT {
            return None;
        }
        let idx = slot as usize;
        if self.dense_entities.get(idx).copied() == Some(entity) {
            Some(idx)
        } else {
            None
        }
    }

    fn insert(&mut self, entity: EntityId, value: T) -> Option<T> {
        let sparse_idx = entity.index() as usize;
        if let Some(&slot) = self.sparse.get(sparse_idx)
            && slot != EMPTY_SLOT
        {
            let dense_idx = slot as usize;
            if self.dense_entities[dense_idx] == entity {
                return Some(std::mem::replace(&mut self.dense_values[dense_idx], value));
            }
            // Overwrite stale generation entry occupying the same pool index.
            self.dense_entities[dense_idx] = entity;
            self.dense_values[dense_idx] = value;
            return None;
        }

        assert!(self.dense_values.len() < EMPTY_SLOT as usize);
        let Ok(dense_idx) = u32::try_from(self.dense_values.len()) else {
            unreachable!("dense storage length exceeds u32::MAX - 1");
        };

        if sparse_idx >= self.sparse.len() {
            self.sparse.resize(sparse_idx + 1, EMPTY_SLOT);
        }
        self.sparse[sparse_idx] = dense_idx;
        self.dense_entities.push(entity);
        self.dense_values.push(value);
        None
    }

    #[inline]
    fn get(&self, entity: EntityId) -> Option<&T> {
        let idx = self.dense_index(entity)?;
        self.dense_values.get(idx)
    }

    #[inline]
    fn get_mut(&mut self, entity: EntityId) -> Option<&mut T> {
        let idx = self.dense_index(entity)?;
        self.dense_values.get_mut(idx)
    }

    fn remove(&mut self, entity: EntityId) -> Option<T> {
        let idx = self.dense_index(entity)?;
        self.sparse[entity.index() as usize] = EMPTY_SLOT;
        let removed = self.dense_values.swap_remove(idx);
        self.dense_entities.swap_remove(idx);

        if idx < self.dense_entities.len() {
            let moved_entity = self.dense_entities[idx];
            let Ok(new_slot) = u32::try_from(idx) else {
                unreachable!("dense index fits in u32");
            };
            self.sparse[moved_entity.index() as usize] = new_slot;
        }

        Some(removed)
    }

    #[inline]
    fn len(&self) -> usize {
        self.dense_values.len()
    }

    fn clear(&mut self) {
        self.sparse.clear();
        self.dense_entities.clear();
        self.dense_values.clear();
    }
}

impl<T: 'static> fmt::Debug for TypedStorage<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedStorage")
            .field("type", &std::any::type_name::<T>())
            .field("len", &self.dense_values.len())
            .finish()
    }
}

impl<T: Send + Sync + 'static> AnyStorage for TypedStorage<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn remove_entity(&mut self, entity: EntityId) {
        self.remove(entity);
    }

    fn clear(&mut self) {
        self.clear();
    }
}

/// Type-erased store attaching arbitrary typed components to scene entities.
#[derive(Debug, Default)]
pub struct ComponentStore {
    storages: FxHashMap<TypeId, Box<dyn AnyStorage>>,
}

impl ComponentStore {
    pub fn new() -> Self {
        Self {
            storages: FxHashMap::default(),
        }
    }

    /// Inserts or replaces component `T` on `entity`, returning the previous value if present.
    pub fn insert<T: Send + Sync + 'static>(&mut self, entity: EntityId, value: T) -> Option<T> {
        let storage = self
            .storages
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(TypedStorage::<T>::new()));
        let typed = storage.as_any_mut().downcast_mut::<TypedStorage<T>>()?;
        typed.insert(entity, value)
    }

    pub fn get<T: Send + Sync + 'static>(&self, entity: EntityId) -> Option<&T> {
        let storage = self.storages.get(&TypeId::of::<T>())?;
        let typed = storage.as_any().downcast_ref::<TypedStorage<T>>()?;
        typed.get(entity)
    }

    pub fn get_mut<T: Send + Sync + 'static>(&mut self, entity: EntityId) -> Option<&mut T> {
        let storage = self.storages.get_mut(&TypeId::of::<T>())?;
        let typed = storage.as_any_mut().downcast_mut::<TypedStorage<T>>()?;
        typed.get_mut(entity)
    }

    pub fn remove<T: Send + Sync + 'static>(&mut self, entity: EntityId) -> Option<T> {
        let storage = self.storages.get_mut(&TypeId::of::<T>())?;
        let typed = storage.as_any_mut().downcast_mut::<TypedStorage<T>>()?;
        typed.remove(entity)
    }

    pub fn contains<T: Send + Sync + 'static>(&self, entity: EntityId) -> bool {
        self.get::<T>(entity).is_some()
    }

    pub fn len<T: Send + Sync + 'static>(&self) -> usize {
        self.storages
            .get(&TypeId::of::<T>())
            .and_then(|s| s.as_any().downcast_ref::<TypedStorage<T>>())
            .map_or(0, TypedStorage::len)
    }

    pub fn is_empty<T: Send + Sync + 'static>(&self) -> bool {
        self.len::<T>() == 0
    }

    pub fn iter<T: Send + Sync + 'static>(&self) -> impl Iterator<Item = (EntityId, &T)> {
        self.storages
            .get(&TypeId::of::<T>())
            .and_then(|s| s.as_any().downcast_ref::<TypedStorage<T>>())
            .into_iter()
            .flat_map(|typed| {
                typed
                    .dense_entities
                    .iter()
                    .copied()
                    .zip(typed.dense_values.iter())
            })
    }

    pub fn iter_mut<T: Send + Sync + 'static>(
        &mut self,
    ) -> impl Iterator<Item = (EntityId, &mut T)> {
        self.storages
            .get_mut(&TypeId::of::<T>())
            .and_then(|s| s.as_any_mut().downcast_mut::<TypedStorage<T>>())
            .into_iter()
            .flat_map(|typed| {
                typed
                    .dense_entities
                    .iter()
                    .copied()
                    .zip(typed.dense_values.iter_mut())
            })
    }

    /// Removes all components belonging to `entity` across every registered component type.
    pub fn remove_all_for_entity(&mut self, entity: EntityId) {
        for storage in self.storages.values_mut() {
            storage.remove_entity(entity);
        }
    }

    pub fn clear(&mut self) {
        for storage in self.storages.values_mut() {
            storage.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use mani_core::Transform;

    use crate::scene::Scene;

    #[test]
    fn sparse_set_rejects_stale_handles_and_preserves_swap_removed_indices() {
        let mut scene = Scene::new();
        let a = scene.spawn(Transform::IDENTITY).unwrap();
        let b = scene.spawn(Transform::IDENTITY).unwrap();
        let c = scene.spawn(Transform::IDENTITY).unwrap();

        scene.insert_component(a, 10u32).unwrap();
        scene.insert_component(b, 20u32).unwrap();
        scene.insert_component(c, 30u32).unwrap();

        // Removing `a` swaps `c` into dense slot 0; `c` must still resolve.
        assert_eq!(scene.remove_component::<u32>(a), Some(10));
        assert_eq!(scene.component::<u32>(c), Some(&30));
        assert_eq!(scene.component::<u32>(b), Some(&20));

        // Despawn `b` and reuse its pool slot with a newer generation.
        assert!(scene.despawn(b));
        let b_reused = scene.spawn(Transform::IDENTITY).unwrap();
        assert_eq!(b.index(), b_reused.index());
        assert_ne!(b.generation(), b_reused.generation());

        scene.insert_component(b_reused, 99u32).unwrap();
        assert_eq!(scene.components().get::<u32>(b), None);
        assert_eq!(scene.components().get::<u32>(b_reused), Some(&99));
    }
}
