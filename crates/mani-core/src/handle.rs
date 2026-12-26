use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::num::NonZeroU32;

use crate::error::CoreError;

const POOL_CAPACITY_MAX: u32 = u32::MAX - 1;

/// Generational handle referencing a value stored in a [`Pool<T>`].
///
/// Uses `NonZeroU32` for the generation so `Option<Handle<T>>` stays 8 bytes.
pub struct Handle<T> {
    index: u32,
    generation: NonZeroU32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Handle<T> {
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation.get()
    }

    /// Packs index (low 32 bits) and generation (high 32 bits) for FFI or scripting.
    #[inline]
    pub const fn to_raw_u64(self) -> u64 {
        (self.index as u64) | ((self.generation.get() as u64) << 32)
    }

    /// Reconstructs a handle from a packed `u64`. Returns `None` when generation is 0.
    #[inline]
    pub const fn from_raw_u64(raw: u64) -> Option<Self> {
        let index = (raw & 0xFFFF_FFFF) as u32;
        let gen_bits = (raw >> 32) as u32;
        match NonZeroU32::new(gen_bits) {
            Some(generation) => Some(Self {
                index,
                generation,
                _marker: PhantomData,
            }),
            None => None,
        }
    }
}

impl<T> Copy for Handle<T> {}

impl<T> Clone for Handle<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> PartialEq for Handle<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T> Eq for Handle<T> {}

impl<T> Hash for Handle<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Handle")
            .field("index", &self.index)
            .field("generation", &self.generation.get())
            .finish()
    }
}

#[derive(Debug)]
struct Slot<T> {
    generation: NonZeroU32,
    value: Option<T>,
}

/// Generational arena indexed by typed [`Handle<T>`].
#[derive(Debug)]
pub struct Pool<T> {
    slots: Vec<Slot<T>>,
    free_list: Vec<u32>,
    len: usize,
}

impl<T> Default for Pool<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Pool<T> {
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
            len: 0,
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
            free_list: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn insert(&mut self, value: T) -> Result<Handle<T>, CoreError> {
        if let Some(index) = self.free_list.pop() {
            let slot = &mut self.slots[index as usize];
            debug_assert!(slot.value.is_none());
            slot.value = Some(value);
            self.len += 1;
            return Ok(Handle {
                index,
                generation: slot.generation,
                _marker: PhantomData,
            });
        }

        let index =
            u32::try_from(self.slots.len()).map_err(|_| CoreError::PoolCapacityExceeded {
                max: POOL_CAPACITY_MAX,
            })?;
        if index >= POOL_CAPACITY_MAX {
            return Err(CoreError::PoolCapacityExceeded {
                max: POOL_CAPACITY_MAX,
            });
        }

        let generation = NonZeroU32::MIN;
        self.slots.push(Slot {
            generation,
            value: Some(value),
        });
        self.len += 1;

        Ok(Handle {
            index,
            generation,
            _marker: PhantomData,
        })
    }

    #[inline]
    pub fn contains(&self, handle: Handle<T>) -> bool {
        self.get(handle).is_some()
    }

    #[inline]
    pub fn get(&self, handle: Handle<T>) -> Option<&T> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.value.as_ref()
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self, handle: Handle<T>) -> Option<&mut T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.value.as_mut()
        } else {
            None
        }
    }

    pub fn remove(&mut self, handle: Handle<T>) -> Option<T> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        let value = slot.value.take()?;
        slot.generation = next_generation(slot.generation);
        self.free_list.push(handle.index);
        self.len -= 1;
        Some(value)
    }

    /// Retains only entries for which `predicate` returns `true`, without allocating.
    pub fn retain(&mut self, mut predicate: impl FnMut(Handle<T>, &mut T) -> bool) {
        for (raw_idx, slot) in self.slots.iter_mut().enumerate() {
            let Some(val) = slot.value.as_mut() else {
                continue;
            };
            let Ok(index) = u32::try_from(raw_idx) else {
                break;
            };
            let handle = Handle {
                index,
                generation: slot.generation,
                _marker: PhantomData,
            };
            if !predicate(handle, val) {
                slot.value = None;
                slot.generation = next_generation(slot.generation);
                self.free_list.push(index);
                self.len -= 1;
            }
        }
    }

    pub fn clear(&mut self) {
        self.free_list.clear();
        for (raw_idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.value.take().is_some() {
                slot.generation = next_generation(slot.generation);
            }
            if let Ok(index) = u32::try_from(raw_idx) {
                self.free_list.push(index);
            }
        }
        self.len = 0;
    }

    pub fn iter(&self) -> impl Iterator<Item = (Handle<T>, &T)> {
        self.slots.iter().enumerate().filter_map(|(raw_idx, slot)| {
            let value = slot.value.as_ref()?;
            let index = u32::try_from(raw_idx).ok()?;
            Some((
                Handle {
                    index,
                    generation: slot.generation,
                    _marker: PhantomData,
                },
                value,
            ))
        })
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Handle<T>, &mut T)> {
        self.slots
            .iter_mut()
            .enumerate()
            .filter_map(|(raw_idx, slot)| {
                let value = slot.value.as_mut()?;
                let index = u32::try_from(raw_idx).ok()?;
                Some((
                    Handle {
                        index,
                        generation: slot.generation,
                        _marker: PhantomData,
                    },
                    value,
                ))
            })
    }
}

#[inline]
const fn next_generation(current: NonZeroU32) -> NonZeroU32 {
    match current.checked_add(1) {
        Some(next) => next,
        None => NonZeroU32::MIN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_option_uses_niche_optimization() {
        assert_eq!(size_of::<Handle<u32>>(), 8);
        assert_eq!(size_of::<Option<Handle<u32>>>(), 8);
    }

    #[test]
    fn pool_rejects_stale_handles_and_supports_retain() {
        let mut pool = Pool::new();
        let a = pool.insert(10).unwrap();
        let b = pool.insert(20).unwrap();
        let c = pool.insert(30).unwrap();

        assert_eq!(pool.remove(b), Some(20));
        assert_eq!(pool.get(b), None);

        let d = pool.insert(40).unwrap();
        assert_eq!(d.index(), b.index());
        assert_ne!(d.generation(), b.generation());
        assert_eq!(pool.get(b), None);
        assert_eq!(pool.get(d), Some(&40));

        pool.retain(|_, v| *v >= 30);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.get(a), None);
        assert_eq!(pool.get(c), Some(&30));
        assert_eq!(pool.get(d), Some(&40));
    }

    #[test]
    fn raw_u64_round_trip_rejects_zero_generation() {
        assert_eq!(Handle::<u32>::from_raw_u64(0), None);
        assert_eq!(Handle::<u32>::from_raw_u64(42), None);

        let mut pool = Pool::new();
        let h = pool.insert(7u32).unwrap();
        let raw = h.to_raw_u64();
        assert_eq!(Handle::<u32>::from_raw_u64(raw), Some(h));
    }
}
