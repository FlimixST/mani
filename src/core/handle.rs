use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

/// Typed generational handle. Generation 0 is reserved for the invalid sentinel.
pub struct Handle<Tag> {
    index: u32,
    generation: u32,
    _tag: PhantomData<fn() -> Tag>,
}

impl<Tag> Handle<Tag> {
    pub const INVALID: Self = Self {
        index: 0,
        generation: 0,
        _tag: PhantomData,
    };

    pub const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            _tag: PhantomData,
        }
    }

    pub const fn index(self) -> u32 {
        self.index
    }

    pub const fn generation(self) -> u32 {
        self.generation
    }

    pub const fn is_valid(self) -> bool {
        self.generation != 0
    }
}

impl<Tag> Copy for Handle<Tag> {}

impl<Tag> Clone for Handle<Tag> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Tag> Default for Handle<Tag> {
    fn default() -> Self {
        Self::INVALID
    }
}

impl<Tag> PartialEq for Handle<Tag> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<Tag> Eq for Handle<Tag> {}

impl<Tag> Hash for Handle<Tag> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<Tag> fmt::Debug for Handle<Tag> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Handle")
            .field("index", &self.index)
            .field("generation", &self.generation)
            .finish()
    }
}

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

/// Generational slot pool with O(1) lookup, insert, and remove.
pub struct Pool<T, Tag> {
    slots: Vec<Slot<T>>,
    free_list: Vec<u32>,
    alive_count: u32,
    _tag: PhantomData<fn() -> Tag>,
}

impl<T, Tag> Default for Pool<T, Tag> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, Tag> Pool<T, Tag> {
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            alive_count: 0,
            _tag: PhantomData,
        }
    }

    pub fn insert(&mut self, value: T) -> Handle<Tag> {
        if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            debug_assert!(slot.value.is_none());
            debug_assert!(slot.generation != 0);
            slot.value = Some(value);
            self.alive_count += 1;
            return Handle::new(idx, slot.generation);
        }

        assert!(self.slots.len() < u32::MAX as usize, "pool capacity exceeded");
        let idx = self.slots.len() as u32;
        self.slots.push(Slot {
            generation: 1,
            value: Some(value),
        });
        self.alive_count += 1;
        Handle::new(idx, 1)
    }

    pub fn remove(&mut self, id: Handle<Tag>) -> Option<T> {
        let slot = self.slot_mut(id)?;
        let value = slot.value.take()?;
        slot.generation = next_generation(slot.generation);
        self.alive_count -= 1;
        self.free_list.push(id.index);
        Some(value)
    }

    pub fn get(&self, id: Handle<Tag>) -> Option<&T> {
        self.slot(id)?.value.as_ref()
    }

    pub fn get_mut(&mut self, id: Handle<Tag>) -> Option<&mut T> {
        self.slot_mut(id)?.value.as_mut()
    }

    pub fn contains(&self, id: Handle<Tag>) -> bool {
        self.slot(id).is_some()
    }

    pub const fn len(&self) -> u32 {
        self.alive_count
    }

    pub const fn is_empty(&self) -> bool {
        self.alive_count == 0
    }

    pub fn clear(&mut self) {
        self.free_list.clear();
        self.free_list.reserve(self.slots.len());
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.value.take().is_some() {
                slot.generation = next_generation(slot.generation);
            }
            self.free_list.push(idx as u32);
        }
        self.alive_count = 0;
    }

    pub fn iter(&self) -> impl Iterator<Item = (Handle<Tag>, &T)> {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            slot.value
                .as_ref()
                .map(|v| (Handle::new(idx as u32, slot.generation), v))
        })
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Handle<Tag>, &mut T)> {
        self.slots.iter_mut().enumerate().filter_map(|(idx, slot)| {
            let generation = slot.generation;
            slot.value
                .as_mut()
                .map(|v| (Handle::new(idx as u32, generation), v))
        })
    }

    fn slot(&self, id: Handle<Tag>) -> Option<&Slot<T>> {
        if !id.is_valid() {
            return None;
        }
        let slot = self.slots.get(id.index as usize)?;
        if slot.value.is_none() || slot.generation != id.generation {
            return None;
        }
        Some(slot)
    }

    fn slot_mut(&mut self, id: Handle<Tag>) -> Option<&mut Slot<T>> {
        if !id.is_valid() {
            return None;
        }
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.value.is_none() || slot.generation != id.generation {
            return None;
        }
        Some(slot)
    }
}

const fn next_generation(current: u32) -> u32 {
    let bumped = current.wrapping_add(1);
    if bumped == 0 { 1 } else { bumped }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestTag;

    #[test]
    fn pool_rejects_stale_handles_after_remove_and_reuse() {
        let mut pool: Pool<u32, TestTag> = Pool::new();

        let a = pool.insert(10);
        let b = pool.insert(20);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.get(a), Some(&10));

        assert_eq!(pool.remove(a), Some(10));
        assert!(!pool.contains(a));
        assert_eq!(pool.get(a), None);

        let c = pool.insert(30);
        assert_eq!(a.index(), c.index());
        assert_ne!(a.generation(), c.generation());
        assert_eq!(pool.get(a), None);
        assert_eq!(pool.get(c), Some(&30));
        assert_eq!(pool.get(b), Some(&20));

        let sum: u32 = pool.iter().map(|(_, v)| *v).sum();
        assert_eq!(sum, 50);
    }
}
