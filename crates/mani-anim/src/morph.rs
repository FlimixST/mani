use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use mani_core::StaticVertex;

use crate::error::AnimError;

/// Single sparse morph delta entry stored in CSR order by vertex.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MorphDelta {
    pub target_index: u32,
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

const _: () = assert!(size_of::<MorphDelta>() == 28);

/// Unpacked delta for one vertex within a morph target definition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MorphTargetDelta {
    pub vertex_index: u32,
    pub position: Vec3,
    pub normal: Vec3,
}

/// Input morph target definition used to build a packed [`MorphTargetSet`].
#[derive(Debug, Clone, PartialEq)]
pub struct MorphTargetDef {
    pub name: String,
    pub deltas: Vec<MorphTargetDelta>,
}

/// Format-agnostic CSR-packed morph target deltas for a single mesh.
#[derive(Debug, Clone)]
pub struct MorphTargetSet {
    target_names: Vec<String>,
    vertex_count: u32,
    vertex_ranges: Vec<Range<u32>>,
    active_vertices: Vec<u32>,
    deltas: Vec<MorphDelta>,
}

impl MorphTargetSet {
    /// Packs sparse morph targets into CSR format using a two-pass prefix sum.
    ///
    /// # Errors
    /// Returns [`AnimError::InvalidGltf`] if a delta references a vertex past `vertex_count`,
    /// or [`AnimError::IndexOverflow`] if target or delta counts exceed `u32::MAX`.
    pub fn build(vertex_count: u32, targets: &[MorphTargetDef]) -> Result<Self, AnimError> {
        let vertex_len = vertex_count as usize;
        if u32::try_from(targets.len()).is_err() {
            return Err(AnimError::IndexOverflow {
                context: "morph target count",
            });
        }

        let mut counts = vec![0u32; vertex_len];
        let mut total_deltas = 0u32;

        for target in targets {
            for delta in &target.deltas {
                if is_zero_delta(delta) {
                    continue;
                }
                let vertex_idx = delta.vertex_index as usize;
                if vertex_idx >= vertex_len {
                    return Err(AnimError::InvalidGltf {
                        detail: format!(
                            "morph delta vertex index {} exceeds vertex count {vertex_count}",
                            delta.vertex_index
                        ),
                    });
                }
                counts[vertex_idx] =
                    counts[vertex_idx]
                        .checked_add(1)
                        .ok_or(AnimError::IndexOverflow {
                            context: "per-vertex morph delta count",
                        })?;
                total_deltas = total_deltas
                    .checked_add(1)
                    .ok_or(AnimError::IndexOverflow {
                        context: "total morph delta count",
                    })?;
            }
        }

        let mut vertex_ranges = Vec::with_capacity(vertex_len);
        let mut active_vertices = Vec::new();
        let mut cursors = Vec::with_capacity(vertex_len);
        let mut offset = 0u32;
        for (vertex_idx, count) in counts.into_iter().enumerate() {
            let end = offset.checked_add(count).ok_or(AnimError::IndexOverflow {
                context: "morph CSR prefix sum",
            })?;
            if count > 0 {
                let active_id =
                    u32::try_from(vertex_idx).map_err(|_| AnimError::IndexOverflow {
                        context: "active morph vertex index",
                    })?;
                active_vertices.push(active_id);
            }
            vertex_ranges.push(offset..end);
            cursors.push(offset);
            offset = end;
        }

        let mut deltas = vec![MorphDelta::zeroed(); total_deltas as usize];
        let mut target_names = Vec::with_capacity(targets.len());

        for (target_idx, target) in targets.iter().enumerate() {
            let target_id = u32::try_from(target_idx).map_err(|_| AnimError::IndexOverflow {
                context: "morph target index",
            })?;
            target_names.push(target.name.clone());

            for delta in &target.deltas {
                if is_zero_delta(delta) {
                    continue;
                }
                let vertex_idx = delta.vertex_index as usize;
                let slot = cursors[vertex_idx] as usize;
                deltas[slot] = MorphDelta {
                    target_index: target_id,
                    position: delta.position.to_array(),
                    normal: delta.normal.to_array(),
                };
                cursors[vertex_idx] += 1;
            }
        }

        Ok(Self {
            target_names,
            vertex_count,
            vertex_ranges,
            active_vertices,
            deltas,
        })
    }

    #[inline]
    #[must_use]
    pub fn target_count(&self) -> usize {
        self.target_names.len()
    }

    #[inline]
    #[must_use]
    pub fn target_names(&self) -> &[String] {
        &self.target_names
    }

    #[must_use]
    pub fn find_target(&self, name: &str) -> Option<usize> {
        self.target_names.iter().position(|n| n == name)
    }

    #[inline]
    #[must_use]
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    #[inline]
    #[must_use]
    pub fn vertex_ranges(&self) -> &[Range<u32>] {
        &self.vertex_ranges
    }

    #[inline]
    #[must_use]
    pub fn active_vertices(&self) -> &[u32] {
        &self.active_vertices
    }

    #[inline]
    #[must_use]
    pub fn deltas(&self) -> &[MorphDelta] {
        &self.deltas
    }

    #[inline]
    #[must_use]
    pub fn deltas_for_vertex(&self, vertex_index: u32) -> &[MorphDelta] {
        let Some(range) = self.vertex_ranges.get(vertex_index as usize) else {
            return &[];
        };
        &self.deltas[range.start as usize..range.end as usize]
    }

    /// Evaluates morphed vertex positions and normals into `out_vertices` without allocations.
    pub fn apply_to_vertices(
        &self,
        base_vertices: &[StaticVertex],
        state: &MorphState,
        out_vertices: &mut [StaticVertex],
    ) {
        let count = base_vertices
            .len()
            .min(out_vertices.len())
            .min(self.vertex_ranges.len());
        out_vertices[..count].copy_from_slice(&base_vertices[..count]);

        let weights = state.weights();
        if self.active_vertices.is_empty() || !weights.iter().any(|&w| w.abs() > 1e-6) {
            return;
        }
        self.apply_active_deltas(base_vertices, weights, out_vertices, count);
    }

    /// Evaluates morphed positions and normals only for active vertices without a full-mesh copy.
    ///
    /// Assumes `out_vertices` was already initialized from `base_vertices`.
    pub fn apply_to_vertices_active_only(
        &self,
        base_vertices: &[StaticVertex],
        state: &MorphState,
        out_vertices: &mut [StaticVertex],
    ) {
        let count = base_vertices
            .len()
            .min(out_vertices.len())
            .min(self.vertex_ranges.len());
        if self.active_vertices.is_empty() {
            return;
        }

        let weights = state.weights();
        if !weights.iter().any(|&w| w.abs() > 1e-6) {
            for &vertex_idx in &self.active_vertices {
                let i = vertex_idx as usize;
                if i >= count {
                    break;
                }
                out_vertices[i] = base_vertices[i];
            }
            return;
        }
        self.apply_active_deltas(base_vertices, weights, out_vertices, count);
    }

    fn apply_active_deltas(
        &self,
        base_vertices: &[StaticVertex],
        weights: &[f32],
        out_vertices: &mut [StaticVertex],
        count: usize,
    ) {
        for &vertex_idx in &self.active_vertices {
            let i = vertex_idx as usize;
            if i >= count {
                break;
            }
            let base = base_vertices[i];
            let range = &self.vertex_ranges[i];
            let vertex = &mut out_vertices[i];

            let mut pos = Vec3::from_array(base.position);
            let mut norm = Vec3::from_array(base.normal);
            let mut touched_normal = false;

            for delta in &self.deltas[range.start as usize..range.end as usize] {
                let Some(&weight) = weights.get(delta.target_index as usize) else {
                    continue;
                };
                if weight.abs() <= 1e-6 {
                    continue;
                }
                pos += Vec3::from_array(delta.position) * weight;
                let dn = Vec3::from_array(delta.normal);
                if dn.length_squared() > 1e-12 {
                    norm += dn * weight;
                    touched_normal = true;
                }
            }

            vertex.position = pos.to_array();
            if touched_normal {
                let len_sq = norm.length_squared();
                if len_sq > 1e-12 {
                    vertex.normal = (norm / len_sq.sqrt()).to_array();
                } else {
                    vertex.normal = base.normal;
                }
            } else {
                vertex.normal = base.normal;
            }
        }
    }

    /// Evaluates morph targets only when `state` is dirty, clearing the dirty flag on update.
    pub fn apply_to_vertices_if_dirty(
        &self,
        base_vertices: &[StaticVertex],
        state: &mut MorphState,
        out_vertices: &mut [StaticVertex],
    ) -> bool {
        if !state.is_dirty() {
            return false;
        }
        self.apply_to_vertices(base_vertices, state, out_vertices);
        state.clear_dirty();
        true
    }
}

#[inline]
fn is_zero_delta(delta: &MorphTargetDelta) -> bool {
    delta.position.length_squared() <= 1e-12 && delta.normal.length_squared() <= 1e-12
}

/// Runtime morph target weights with explicit dirty tracking.
#[derive(Debug, Clone)]
pub struct MorphState {
    weights: Vec<f32>,
    dirty: bool,
}

impl MorphState {
    #[must_use]
    pub fn new(target_count: usize) -> Self {
        Self {
            weights: vec![0.0; target_count],
            dirty: false,
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    #[inline]
    #[must_use]
    pub fn weight(&self, index: usize) -> Option<f32> {
        self.weights.get(index).copied()
    }

    /// Sets the weight for `index`, marking state dirty when the value changes.
    ///
    /// # Errors
    /// Returns [`AnimError::InvalidMorphTarget`] when `index` is out of range.
    pub fn set_weight(&mut self, index: usize, weight: f32) -> Result<(), AnimError> {
        let count = self.weights.len();
        let Some(slot) = self.weights.get_mut(index) else {
            return Err(AnimError::InvalidMorphTarget { index, count });
        };
        let sanitized = if weight.is_finite() { weight } else { 0.0 };
        if (*slot - sanitized).abs() > 1e-6 {
            *slot = sanitized;
            self.dirty = true;
        }
        Ok(())
    }

    /// Sets the weight if `index` is in range, returning `false` otherwise.
    pub fn set_weight_checked(&mut self, index: usize, weight: f32) -> bool {
        self.set_weight(index, weight).is_ok()
    }

    /// Resets all weights to zero, marking dirty if any weight changed.
    pub fn reset(&mut self) {
        self.reset_weights();
    }

    /// Resets all weights to zero, marking dirty if any weight was non-zero.
    pub fn reset_weights(&mut self) {
        for slot in &mut self.weights {
            if slot.abs() > 1e-6 {
                *slot = 0.0;
                self.dirty = true;
            } else if *slot != 0.0 {
                *slot = 0.0;
            }
        }
    }

    /// Blends weights from `other` (at `alpha == 0.0`) toward `self` (at `alpha == 1.0`).
    pub fn blend_from(&mut self, other: &Self, alpha: f32) {
        let t = if alpha.is_finite() {
            alpha.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let count = self.weights.len().min(other.weights.len());
        for i in 0..count {
            let a = other.weights[i];
            let b = self.weights[i];
            let blended = a + (b - a) * t;
            if (self.weights[i] - blended).abs() > 1e-6 {
                self.weights[i] = blended;
                self.dirty = true;
            }
        }
    }

    pub(crate) fn resize(&mut self, target_count: usize) {
        if self.weights.len() != target_count {
            self.weights.resize(target_count, 0.0);
        }
    }

    #[inline]
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }
}

#[cfg(test)]
mod tests {
    use glam::{Vec2, Vec4};

    use super::*;

    #[test]
    fn csr_prefix_sum_packs_deltas_and_evaluates_vertices() {
        let targets = vec![
            MorphTargetDef {
                name: "smile".to_owned(),
                deltas: vec![
                    MorphTargetDelta {
                        vertex_index: 2,
                        position: Vec3::new(0.0, 1.0, 0.0),
                        normal: Vec3::ZERO,
                    },
                    // Zero delta should be filtered out.
                    MorphTargetDelta {
                        vertex_index: 1,
                        position: Vec3::ZERO,
                        normal: Vec3::ZERO,
                    },
                    MorphTargetDelta {
                        vertex_index: 0,
                        position: Vec3::new(1.0, 0.0, 0.0),
                        normal: Vec3::ZERO,
                    },
                ],
            },
            MorphTargetDef {
                name: "blink".to_owned(),
                deltas: vec![MorphTargetDelta {
                    vertex_index: 2,
                    position: Vec3::new(0.0, 0.0, 2.0),
                    normal: Vec3::ZERO,
                }],
            },
        ];

        let set = MorphTargetSet::build(3, &targets).unwrap();
        assert_eq!(set.deltas().len(), 3);
        assert_eq!(set.deltas_for_vertex(0).len(), 1);
        assert_eq!(set.deltas_for_vertex(1).len(), 0);
        assert_eq!(set.deltas_for_vertex(2).len(), 2);

        let mut state = MorphState::new(2);
        assert!(!state.is_dirty());
        state.set_weight(0, 0.5).unwrap();
        state.set_weight(1, 0.25).unwrap();
        assert!(state.is_dirty());
        assert!(state.set_weight(5, 1.0).is_err());

        let base = vec![StaticVertex::new(Vec3::ZERO, Vec3::Y, Vec2::ZERO, Vec4::W); 3];
        let mut out = base.clone();
        set.apply_to_vertices(&base, &state, &mut out);

        assert!((Vec3::from_array(out[0].position) - Vec3::new(0.5, 0.0, 0.0)).length() < 1e-5);
        assert_eq!(out[1].position, [0.0, 0.0, 0.0]);
        assert!((Vec3::from_array(out[2].position) - Vec3::new(0.0, 0.5, 0.5)).length() < 1e-5);
    }

    #[test]
    fn csr_build_rejects_out_of_bounds_vertex_index() {
        let targets = vec![MorphTargetDef {
            name: "bad".to_owned(),
            deltas: vec![MorphTargetDelta {
                vertex_index: 10,
                position: Vec3::X,
                normal: Vec3::ZERO,
            }],
        }];
        assert!(MorphTargetSet::build(4, &targets).is_err());
    }

    #[test]
    fn active_only_morph_updates_and_resets_without_touching_inactive_vertices() {
        let targets = vec![MorphTargetDef {
            name: "raise".to_owned(),
            deltas: vec![MorphTargetDelta {
                vertex_index: 0,
                position: Vec3::new(0.0, 2.0, 0.0),
                normal: Vec3::new(1.0, 0.0, 0.0),
            }],
        }];
        let set = MorphTargetSet::build(3, &targets).unwrap();
        let base = vec![StaticVertex::new(Vec3::ZERO, Vec3::Y, Vec2::ZERO, Vec4::W); 3];
        let mut out = base.clone();
        // Sentinel on inactive vertex 1 proves active-only path does not overwrite it.
        out[1].position = [9.0, 9.0, 9.0];

        let mut state = MorphState::new(1);
        state.set_weight(0, 0.5).unwrap();
        set.apply_to_vertices_active_only(&base, &state, &mut out);
        assert!((Vec3::from_array(out[0].position) - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5);
        assert_eq!(out[1].position, [9.0, 9.0, 9.0]);

        state.reset_weights();
        set.apply_to_vertices_active_only(&base, &state, &mut out);
        assert_eq!(out[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(out[0].normal, [0.0, 1.0, 0.0]);
        assert_eq!(out[1].position, [9.0, 9.0, 9.0]);
    }
}
