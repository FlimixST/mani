/// Monotonic revision counter for skip-when-clean rendering and GPU sync.
///
/// Multiple consumers (for example, several Wayland surfaces or offscreen views)
/// can each store the last [`Version`] they rendered and skip work when equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Version(u64);

impl Version {
    pub const INITIAL: Self = Self(0);

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

/// Tracks mutations on a retained resource (UI tree, atlas, scene, or uniform block).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyTracker {
    version: Version,
    synced: Version,
}

impl Default for DirtyTracker {
    fn default() -> Self {
        Self::new_dirty()
    }
}

impl DirtyTracker {
    /// Starts dirty so the first render or upload runs.
    pub const fn new_dirty() -> Self {
        Self {
            version: Version(1),
            synced: Version(0),
        }
    }

    /// Starts clean at the initial version.
    pub const fn new_clean() -> Self {
        Self {
            version: Version(0),
            synced: Version(0),
        }
    }

    #[inline]
    pub const fn version(&self) -> Version {
        self.version
    }

    #[inline]
    pub fn mark_dirty(&mut self) {
        self.version = self.version.next();
    }

    #[inline]
    pub const fn is_dirty(&self) -> bool {
        self.version.0 != self.synced.0
    }

    #[inline]
    pub fn mark_clean(&mut self) {
        self.synced = self.version;
    }

    /// Checks whether a consumer at `seen` needs to re-sync against this tracker.
    #[inline]
    pub const fn needs_sync(&self, seen: Version) -> bool {
        self.version.0 != seen.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_supports_single_and_multi_consumer_sync() {
        let mut tracker = DirtyTracker::new_dirty();
        assert!(tracker.is_dirty());

        let mut surface_a = Version::INITIAL;
        let mut surface_b = Version::INITIAL;
        assert!(tracker.needs_sync(surface_a));
        assert!(tracker.needs_sync(surface_b));

        surface_a = tracker.version();
        assert!(!tracker.needs_sync(surface_a));
        assert!(tracker.needs_sync(surface_b));

        tracker.mark_clean();
        assert!(!tracker.is_dirty());
        assert!(tracker.needs_sync(surface_b));

        surface_b = tracker.version();
        assert!(!tracker.needs_sync(surface_b));

        tracker.mark_dirty();
        assert!(tracker.is_dirty());
        assert!(tracker.needs_sync(surface_a));
        assert!(tracker.needs_sync(surface_b));
    }
}
