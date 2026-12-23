use glam::{Mat4, Quat, Vec3};

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Interpolation {
    #[default]
    Linear = 0,
    Step = 1,
    CubicSpline = 2,
}

#[derive(Copy, Clone, Debug)]
pub struct NodeTrs {
    pub parent_index: i32,
    pub rest_t: Vec3,
    pub rest_r: Quat,
    pub rest_s: Vec3,
    pub has_rest_matrix: bool,
    pub rest_matrix: Mat4,
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
    pub animated: bool,
    pub world: Mat4,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChannelPath {
    Translation,
    Rotation,
    Scale,
}

#[derive(Clone, Debug)]
pub struct Channel {
    pub node_index: usize,
    pub path: ChannelPath,
    pub interpolation: Interpolation,
    pub times: Vec<f32>,
    pub values: Vec<f32>,
    pub stride: usize,
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    pub duration_seconds: f32,
    pub channels: Vec<Channel>,
}

#[derive(Copy, Clone, Debug)]
pub struct BlendOptions {
    pub clip_a: usize,
    pub time_a_seconds: f32,
    pub clip_b: usize,
    pub time_b_seconds: f32,
    pub blend_weight: f32,
    pub loop_a: bool,
    pub loop_b: bool,
}

pub struct GltfRig {
    pub nodes: Vec<NodeTrs>,
    pub topo_order: Vec<usize>,
    pub joint_nodes: Vec<usize>,
    pub inv_bind_matrices: Vec<Mat4>,
    pub skin_matrices: Vec<Mat4>,
    pub clips: Vec<Clip>,
}

impl GltfRig {
    pub fn from_gltf(document: &gltf::Document, buffers: &[gltf::buffer::Data]) -> Option<Self> {
        let node_count = document.nodes().len();
        if node_count == 0 {
            return None;
        }
        if document.skins().len() == 0 && document.animations().len() == 0 {
            return None;
        }

        let mut parent_map = vec![-1i32; node_count];
        for n in document.nodes() {
            for child in n.children() {
                parent_map[child.index()] = n.index() as i32;
            }
        }

        let mut nodes = Vec::with_capacity(node_count);
        for n in document.nodes() {
            let parent_index = parent_map[n.index()];
            let (has_rest_matrix, rest_matrix, rest_t, rest_r, rest_s) = match n.transform() {
                gltf::scene::Transform::Matrix { matrix } => {
                    let mat = Mat4::from_cols_array_2d(&matrix);
                    let (s, r, t) = mat.to_scale_rotation_translation();
                    (true, mat, t, r.normalize(), s)
                }
                gltf::scene::Transform::Decomposed {
                    translation,
                    rotation,
                    scale,
                } => (
                    false,
                    Mat4::IDENTITY,
                    Vec3::from_array(translation),
                    Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]).normalize(),
                    Vec3::from_array(scale),
                ),
            };
            nodes.push(NodeTrs {
                parent_index,
                rest_t,
                rest_r,
                rest_s,
                has_rest_matrix,
                rest_matrix,
                t: rest_t,
                r: rest_r,
                s: rest_s,
                animated: false,
                world: Mat4::IDENTITY,
            });
        }

        let topo_order = build_topo_order(&nodes);

        let mut joint_nodes = Vec::new();
        let mut inv_bind_matrices = Vec::new();
        let mut skin_matrices = Vec::new();
        if let Some(skin) = document.skins().next() {
            let reader = skin.reader(|buf| Some(&buffers[buf.index()].0));
            let ibms: Vec<Mat4> = reader
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_default();
            for (ji, joint) in skin.joints().enumerate() {
                joint_nodes.push(joint.index());
                inv_bind_matrices.push(ibms.get(ji).copied().unwrap_or(Mat4::IDENTITY));
            }
            skin_matrices = vec![Mat4::IDENTITY; joint_nodes.len().max(1)];
        }

        let mut clips = Vec::new();
        for anim in document.animations() {
            let mut channels = Vec::new();
            let mut max_time = 0.0f32;
            for ch in anim.channels() {
                let node_index = ch.target().node().index();
                let (path, stride) = match ch.target().property() {
                    gltf::animation::Property::Translation => (ChannelPath::Translation, 3),
                    gltf::animation::Property::Rotation => (ChannelPath::Rotation, 4),
                    gltf::animation::Property::Scale => (ChannelPath::Scale, 3),
                    gltf::animation::Property::MorphTargetWeights => continue,
                };
                let interpolation = match ch.sampler().interpolation() {
                    gltf::animation::Interpolation::Linear => Interpolation::Linear,
                    gltf::animation::Interpolation::Step => Interpolation::Step,
                    gltf::animation::Interpolation::CubicSpline => Interpolation::CubicSpline,
                };
                let reader = ch.reader(|buf| Some(&buffers[buf.index()].0));
                let Some(inputs) = reader.read_inputs() else {
                    continue;
                };
                let times: Vec<f32> = inputs.collect();
                if let Some(&last) = times.last() {
                    max_time = max_time.max(last);
                }
                let values: Vec<f32> = match reader.read_outputs() {
                    Some(gltf::animation::util::ReadOutputs::Translations(it)) => {
                        it.flat_map(|v| v.into_iter()).collect()
                    }
                    Some(gltf::animation::util::ReadOutputs::Rotations(it)) => {
                        it.into_f32().flat_map(|v| v.into_iter()).collect()
                    }
                    Some(gltf::animation::util::ReadOutputs::Scales(it)) => {
                        it.flat_map(|v| v.into_iter()).collect()
                    }
                    _ => continue,
                };
                channels.push(Channel {
                    node_index,
                    path,
                    interpolation,
                    times,
                    values,
                    stride,
                });
            }
            clips.push(Clip {
                name: anim.name().unwrap_or("").to_owned(),
                duration_seconds: max_time,
                channels,
            });
        }

        let mut rig = Self {
            nodes,
            topo_order,
            joint_nodes,
            inv_bind_matrices,
            skin_matrices,
            clips,
        };
        rig.update_world_and_skin();
        Some(rig)
    }

    pub fn clip_count(&self) -> usize {
        self.clips.len()
    }

    pub fn find_clip(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name)
    }

    pub fn reset_to_rest(&mut self) {
        for n in &mut self.nodes {
            n.t = n.rest_t;
            n.r = n.rest_r;
            n.s = n.rest_s;
            n.animated = false;
        }
    }

    pub fn evaluate(&mut self, clip_index: usize, time_seconds: f32, looping: bool) {
        self.reset_to_rest();
        if let Some(clip) = self.clips.get(clip_index) {
            let t = wrap_time(time_seconds, clip.duration_seconds, looping);
            for ch in &clip.channels {
                if let Some(node) = self.nodes.get_mut(ch.node_index) {
                    apply_channel(ch, t, node);
                }
            }
        }
        self.update_world_and_skin();
    }

    pub fn evaluate_blended(&mut self, opts: BlendOptions) {
        let w = opts.blend_weight.clamp(0.0, 1.0);
        if w <= 1e-4 {
            self.evaluate(opts.clip_a, opts.time_a_seconds, opts.loop_a);
            return;
        }
        if w >= 1.0 - 1e-4 {
            self.evaluate(opts.clip_b, opts.time_b_seconds, opts.loop_b);
            return;
        }

        self.reset_to_rest();
        let mut pose_a = self.nodes.clone();
        if let Some(clip) = self.clips.get(opts.clip_a) {
            let t = wrap_time(opts.time_a_seconds, clip.duration_seconds, opts.loop_a);
            for ch in &clip.channels {
                if let Some(node) = pose_a.get_mut(ch.node_index) {
                    apply_channel(ch, t, node);
                }
            }
        }

        let mut pose_b = self.nodes.clone();
        if let Some(clip) = self.clips.get(opts.clip_b) {
            let t = wrap_time(opts.time_b_seconds, clip.duration_seconds, opts.loop_b);
            for ch in &clip.channels {
                if let Some(node) = pose_b.get_mut(ch.node_index) {
                    apply_channel(ch, t, node);
                }
            }
        }

        for i in 0..self.nodes.len() {
            let a = &pose_a[i];
            let b = &pose_b[i];
            let dst = &mut self.nodes[i];
            dst.t = a.t.lerp(b.t, w);
            dst.r = a.r.slerp(b.r, w).normalize();
            dst.s = a.s.lerp(b.s, w);
            dst.animated = a.animated || b.animated;
        }
        self.update_world_and_skin();
    }

    pub fn skin_matrices_raw(&self) -> Vec<[f32; 16]> {
        self.skin_matrices
            .iter()
            .map(|m| m.to_cols_array())
            .collect()
    }

    fn update_world_and_skin(&mut self) {
        for &idx in &self.topo_order {
            let parent_idx = self.nodes[idx].parent_index;
            let local = if !self.nodes[idx].animated && self.nodes[idx].has_rest_matrix {
                self.nodes[idx].rest_matrix
            } else {
                Mat4::from_scale_rotation_translation(
                    self.nodes[idx].s,
                    self.nodes[idx].r.normalize(),
                    self.nodes[idx].t,
                )
            };
            self.nodes[idx].world = if parent_idx >= 0 && (parent_idx as usize) < self.nodes.len() {
                self.nodes[parent_idx as usize].world * local
            } else {
                local
            };
        }

        for (ji, &node_idx) in self.joint_nodes.iter().enumerate() {
            if node_idx < self.nodes.len() {
                self.skin_matrices[ji] = self.nodes[node_idx].world * self.inv_bind_matrices[ji];
            }
        }
    }
}

fn wrap_time(time: f32, duration: f32, looping: bool) -> f32 {
    if duration <= 0.0 {
        return 0.0;
    }
    if looping {
        time.rem_euclid(duration)
    } else {
        time.clamp(0.0, duration)
    }
}

fn apply_channel(ch: &Channel, time: f32, node: &mut NodeTrs) {
    if ch.times.is_empty() {
        return;
    }
    let val = sample_channel(ch, time);
    node.animated = true;
    match ch.path {
        ChannelPath::Translation => node.t = Vec3::new(val[0], val[1], val[2]),
        ChannelPath::Rotation => {
            node.r = Quat::from_xyzw(val[0], val[1], val[2], val[3]).normalize();
        }
        ChannelPath::Scale => node.s = Vec3::new(val[0], val[1], val[2]),
    }
}

fn sample_channel(ch: &Channel, time: f32) -> [f32; 4] {
    let n = ch.times.len();
    let stride = ch.stride;
    let cubic = ch.interpolation == Interpolation::CubicSpline;
    let frame_stride = if cubic { stride * 3 } else { stride };
    let val_offset = if cubic { stride } else { 0 };

    let read_val = |frame: usize| -> [f32; 4] {
        let base = frame * frame_stride + val_offset;
        let mut out = [0.0f32; 4];
        for i in 0..stride.min(4) {
            if base + i < ch.values.len() {
                out[i] = ch.values[base + i];
            }
        }
        out
    };

    if n == 1 || time <= ch.times[0] {
        return read_val(0);
    }
    if time >= ch.times[n - 1] {
        return read_val(n - 1);
    }

    let hi = ch.times.partition_point(|&t| t <= time).min(n - 1);
    let lo = hi.saturating_sub(1);
    let dt = ch.times[hi] - ch.times[lo];
    let u = if dt > 1e-6 {
        ((time - ch.times[lo]) / dt).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let a = read_val(lo);
    if ch.interpolation == Interpolation::Step {
        return a;
    }
    let b = read_val(hi);

    if ch.path == ChannelPath::Rotation && !cubic {
        let qa = Quat::from_xyzw(a[0], a[1], a[2], a[3]).normalize();
        let qb = Quat::from_xyzw(b[0], b[1], b[2], b[3]).normalize();
        let q = qa.slerp(qb, u);
        return [q.x, q.y, q.z, q.w];
    }

    if cubic {
        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let out_tan_base = lo * frame_stride + stride * 2;
        let in_tan_base = hi * frame_stride;
        let mut out = [0.0f32; 4];
        for i in 0..stride.min(4) {
            let m0 = ch.values.get(out_tan_base + i).copied().unwrap_or(0.0) * dt;
            let m1 = ch.values.get(in_tan_base + i).copied().unwrap_or(0.0) * dt;
            out[i] = h00 * a[i] + h10 * m0 + h01 * b[i] + h11 * m1;
        }
        return out;
    }

    let mut out = [0.0f32; 4];
    for i in 0..stride.min(4) {
        out[i] = a[i] + (b[i] - a[i]) * u;
    }
    out
}

fn build_topo_order(nodes: &[NodeTrs]) -> Vec<usize> {
    let n = nodes.len();
    let mut visited = vec![0u8; n];
    let mut order = Vec::with_capacity(n);

    fn visit(idx: usize, nodes: &[NodeTrs], visited: &mut [u8], order: &mut Vec<usize>) {
        if visited[idx] != 0 {
            return;
        }
        visited[idx] = 1;
        let parent = nodes[idx].parent_index;
        if parent >= 0 && (parent as usize) < nodes.len() {
            visit(parent as usize, nodes, visited, order);
        }
        visited[idx] = 2;
        order.push(idx);
    }

    for i in 0..n {
        visit(i, nodes, &mut visited, &mut order);
    }
    order
}
