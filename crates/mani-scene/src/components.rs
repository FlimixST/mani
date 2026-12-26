use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;

use crate::scene::EntityId;

trait AnyStorage: Any + Send + Sync + fmt::Debug {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn remove_entity(&mut self, entity: EntityId);
    fn clear(&mut self);
}

struct TypedStorage<T> {
    entries: HashMap<EntityId, T>,
}

impl<T> TypedStorage<T> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }
}

impl<T: 'static> fmt::Debug for TypedStorage<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TypedStorage")
            .field("type", &std::any::type_name::<T>())
            .field("len", &self.entries.len())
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
        self.entries.remove(&entity);
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Type-erased store attaching arbitrary typed components to scene entities.
#[derive(Debug, Default)]
pub struct ComponentStore {
    storages: HashMap<TypeId, Box<dyn AnyStorage>>,
}

impl ComponentStore {
    pub fn new() -> Self {
        Self {
            storages: HashMap::new(),
        }
    }

    /// Inserts or replaces component `T` on `entity`, returning the previous value if present.
    pub fn insert<T: Send + Sync + 'static>(&mut self, entity: EntityId, value: T) -> Option<T> {
        let storage = self
            .storages
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(TypedStorage::<T>::new()));
        let typed = storage.as_any_mut().downcast_mut::<TypedStorage<T>>()?;
        typed.entries.insert(entity, value)
    }

    pub fn get<T: Send + Sync + 'static>(&self, entity: EntityId) -> Option<&T> {
        let storage = self.storages.get(&TypeId::of::<T>())?;
        let typed = storage.as_any().downcast_ref::<TypedStorage<T>>()?;
        typed.entries.get(&entity)
    }

    pub fn get_mut<T: Send + Sync + 'static>(&mut self, entity: EntityId) -> Option<&mut T> {
        let storage = self.storages.get_mut(&TypeId::of::<T>())?;
        let typed = storage.as_any_mut().downcast_mut::<TypedStorage<T>>()?;
        typed.entries.get_mut(&entity)
    }

    pub fn remove<T: Send + Sync + 'static>(&mut self, entity: EntityId) -> Option<T> {
        let storage = self.storages.get_mut(&TypeId::of::<T>())?;
        let typed = storage.as_any_mut().downcast_mut::<TypedStorage<T>>()?;
        typed.entries.remove(&entity)
    }

    pub fn contains<T: Send + Sync + 'static>(&self, entity: EntityId) -> bool {
        self.get::<T>(entity).is_some()
    }

    pub fn len<T: Send + Sync + 'static>(&self) -> usize {
        self.storages
            .get(&TypeId::of::<T>())
            .and_then(|s| s.as_any().downcast_ref::<TypedStorage<T>>())
            .map_or(0, |typed| typed.entries.len())
    }

    pub fn is_empty<T: Send + Sync + 'static>(&self) -> bool {
        self.len::<T>() == 0
    }

    pub fn iter<T: Send + Sync + 'static>(&self) -> impl Iterator<Item = (EntityId, &T)> {
        self.storages
            .get(&TypeId::of::<T>())
            .and_then(|s| s.as_any().downcast_ref::<TypedStorage<T>>())
            .into_iter()
            .flat_map(|typed| typed.entries.iter().map(|(&id, value)| (id, value)))
    }

    pub fn iter_mut<T: Send + Sync + 'static>(
        &mut self,
    ) -> impl Iterator<Item = (EntityId, &mut T)> {
        self.storages
            .get_mut(&TypeId::of::<T>())
            .and_then(|s| s.as_any_mut().downcast_mut::<TypedStorage<T>>())
            .into_iter()
            .flat_map(|typed| typed.entries.iter_mut().map(|(&id, value)| (id, value)))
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
