//! Zero-`unsafe` generational arena and typed entity handles.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use crate::topology::{CoEdge, Edge, Face, Loop, Shell, Solid, Vertex};

/// Typed generational handle referencing an element inside [`GenArena`].
pub struct EntityId<T> {
    index: u32,
    generation: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> EntityId<T> {
    #[inline]
    pub(crate) const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            _marker: PhantomData,
        }
    }

    /// Returns the raw zero-based slot index.
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Returns the slot generation counter used to reject stale handles.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

impl<T> Copy for EntityId<T> {}

impl<T> Clone for EntityId<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> PartialEq for EntityId<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<T> Eq for EntityId<T> {}

impl<T> Hash for EntityId<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<T> PartialOrd for EntityId<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for EntityId<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.index
            .cmp(&other.index)
            .then_with(|| self.generation.cmp(&other.generation))
    }
}

impl<T> fmt::Debug for EntityId<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EntityId")
            .field("index", &self.index)
            .field("generation", &self.generation)
            .finish()
    }
}

/// Generational handle to a [`Vertex`].
pub type VertexId = EntityId<Vertex>;
/// Generational handle to an [`Edge`].
pub type EdgeId = EntityId<Edge>;
/// Generational handle to a [`CoEdge`].
pub type CoEdgeId = EntityId<CoEdge>;
/// Generational handle to a [`Loop`].
pub type LoopId = EntityId<Loop>;
/// Generational handle to a [`Face`].
pub type FaceId = EntityId<Face>;
/// Generational handle to a [`Shell`].
pub type ShellId = EntityId<Shell>;
/// Generational handle to a [`Solid`].
pub type SolidId = EntityId<Solid>;

#[derive(Debug, Clone)]
enum Slot<T> {
    Occupied {
        generation: u32,
        value: T,
    },
    Vacant {
        generation: u32,
        next_free: Option<u32>,
    },
}

/// Slot-reusing generational arena storing entities of type `T`.
#[derive(Debug, Clone)]
pub struct GenArena<T> {
    slots: Vec<Slot<T>>,
    free_head: Option<u32>,
    len: usize,
}

impl<T> Default for GenArena<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T> GenArena<T> {
    /// Creates an empty [`GenArena`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: None,
            len: 0,
        }
    }

    /// Inserts `value` and returns its unique [`EntityId`].
    pub fn insert(&mut self, value: T) -> EntityId<T> {
        if let Some(idx) = self.free_head
            && let Some(slot) = self.slots.get_mut(idx as usize)
            && let Slot::Vacant {
                generation,
                next_free,
            } = slot
        {
            let current_gen = *generation;
            let next = *next_free;
            *slot = Slot::Occupied {
                generation: current_gen,
                value,
            };
            self.free_head = next;
            self.len += 1;
            return EntityId::new(idx, current_gen);
        }

        let idx = self.slots.len() as u32;
        self.slots.push(Slot::Occupied {
            generation: 0,
            value,
        });
        self.len += 1;
        EntityId::new(idx, 0)
    }

    /// Removes the entity identified by `id` and bumps the slot generation with `wrapping_add(1)`.
    ///
    /// Returns `None` if `id` is out of bounds, vacant, or stale.
    pub fn remove(&mut self, id: EntityId<T>) -> Option<T> {
        let slot = self.slots.get_mut(id.index as usize)?;
        match slot {
            Slot::Occupied { generation, .. } if *generation == id.generation => {
                let next_gen = generation.wrapping_add(1);
                let old = std::mem::replace(
                    slot,
                    Slot::Vacant {
                        generation: next_gen,
                        next_free: self.free_head,
                    },
                );
                self.free_head = Some(id.index);
                self.len -= 1;
                match old {
                    Slot::Occupied { value, .. } => Some(value),
                    Slot::Vacant { .. } => None,
                }
            }
            _ => None,
        }
    }

    /// Returns a shared reference to the entity for `id`, or `None` if vacant or stale.
    #[inline]
    pub fn get(&self, id: EntityId<T>) -> Option<&T> {
        match self.slots.get(id.index as usize)? {
            Slot::Occupied { generation, value } if *generation == id.generation => Some(value),
            _ => None,
        }
    }

    /// Returns a mutable reference to the entity for `id`, or `None` if vacant or stale.
    #[inline]
    pub fn get_mut(&mut self, id: EntityId<T>) -> Option<&mut T> {
        match self.slots.get_mut(id.index as usize)? {
            Slot::Occupied { generation, value } if *generation == id.generation => Some(value),
            _ => None,
        }
    }

    /// Returns `true` if `id` resolves to a live entity in the arena.
    #[inline]
    pub fn contains(&self, id: EntityId<T>) -> bool {
        self.get(id).is_some()
    }

    /// Returns the number of live entities currently stored in the arena.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no live entities are stored in the arena.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Iterates over all `(EntityId<T>, &T)` pairs currently live in the arena.
    pub fn iter(&self) -> impl Iterator<Item = (EntityId<T>, &T)> {
        self.slots.iter().enumerate().filter_map(|(idx, slot)| {
            let idx_u32 = u32::try_from(idx).ok()?;
            match slot {
                Slot::Occupied { generation, value } => {
                    Some((EntityId::new(idx_u32, *generation), value))
                }
                Slot::Vacant { .. } => None,
            }
        })
    }

    /// Iterates over all `(EntityId<T>, &mut T)` pairs currently live in the arena.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (EntityId<T>, &mut T)> {
        self.slots.iter_mut().enumerate().filter_map(|(idx, slot)| {
            let idx_u32 = u32::try_from(idx).ok()?;
            match slot {
                Slot::Occupied { generation, value } => {
                    Some((EntityId::new(idx_u32, *generation), value))
                }
                Slot::Vacant { .. } => None,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{EntityId, GenArena};

    struct NonCloneTag;

    #[test]
    fn arena_aba_rejection_and_reuse() -> Result<(), String> {
        let mut arena = GenArena::new();
        assert!(arena.is_empty());

        let id_a = arena.insert(10_i32);
        let id_b = arena.insert(20_i32);
        assert_eq!(arena.len(), 2);
        assert!(!arena.is_empty());
        assert_eq!(arena.get(id_a), Some(&10));
        assert_eq!(arena.get(id_b), Some(&20));

        let removed = arena.remove(id_a);
        assert_eq!(removed, Some(10));
        assert_eq!(arena.len(), 1);
        assert!(!arena.contains(id_a));
        assert_eq!(arena.get(id_a), None);
        assert_eq!(arena.remove(id_a), None);

        let id_c = arena.insert(30_i32);
        assert_eq!(id_c.index(), id_a.index());
        assert_eq!(id_c.generation(), id_a.generation().wrapping_add(1));
        assert!(!arena.contains(id_a));
        assert_eq!(arena.get(id_a), None);
        assert_eq!(arena.get(id_c), Some(&30));

        if let Some(val) = arena.get_mut(id_c) {
            *val = 42;
        }
        assert_eq!(arena.get(id_c), Some(&42));

        let items: Vec<(EntityId<i32>, i32)> = arena.iter().map(|(id, &v)| (id, v)).collect();
        assert_eq!(items.len(), 2);
        assert!(items.contains(&(id_c, 42)));
        assert!(items.contains(&(id_b, 20)));
        Ok(())
    }

    #[test]
    fn entity_id_traits_do_not_require_bounds_on_t() {
        let a: EntityId<NonCloneTag> = EntityId::new(1, 0);
        let b: EntityId<NonCloneTag> = a;
        let c = EntityId::new(1, 1);
        assert_eq!(a, b);
        assert!(a < c);
        let mut set = HashSet::new();
        set.insert(a);
        set.insert(c);
        assert_eq!(set.len(), 2);
        assert!(!format!("{a:?}").is_empty());
    }
}
