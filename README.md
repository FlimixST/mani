# mani

Modular WebGPU rendering, 2D/UI, animation, physics, and audio engine workspace for Rust.

> **Work in progress.** `mani` was recently rewritten quickly on top of `vello`, `parley`, `myth`, `rapier3d`, `kira`, and `mmd-anim-*` to back `hati`. There are still rough edges, vendored patches, and workarounds that I will keep cleaning up and fixing. APIs can change without notice.

`mani` is built to work in two modes:
- As an embeddable library without owning the event loop (for custom hosts such as Wayland shells or multi-surface runtimes).
- As a code-first indie game engine with an optional `winit` runner (`app` feature).

## Workspace Crates

- `mani` - facade crate re-exporting all subsystems behind Cargo features
- `mani-core` - generational `Handle`/`Pool`, `DirtyTracker`/`Version` for skip-when-clean updates, `LinearColor`, `Transform`, `Aabb`/`BoundingSphere`/`Frustum`, `InputState`, `ImageData`, and format-agnostic `MeshData` (`StaticVertex` + optional `SkinWeights`)
- `mani-gpu` - headless-first `GpuContext`, `SurfaceTarget` (`raw-window-handle`), `RenderTarget`, `GpuTexture` (including external views for DMA-BUF/PipeWire), `DynamicBuffer`, `FrameUniformRing`, `TransientTexturePool`, and `PipelineCache`
- `mani-shader` - WGSL `ShaderRegistry` (`// #import`, `// #ifdef`/`#else`/`#endif`, file hot-reload), CPU validation and reflection via `naga`, typed `Material` trait, `DynamicMaterial` for scripted/runtime shaders, and built-in WGSL modules (`mani::fullscreen`, `mani::color`, `mani::tonemap`)
- `mani-scene` - re-exports and helpers around `myth_scene` (`Scene`, cameras, lights, procedural/gradient/HDR backgrounds)
- `mani-2d` - `vello` 2D vector/UI renderer (`Renderer2D`), `parley` text layout, `vello_svg` SVG rendering, shared `FullscreenPass`, `KawaseBlur` (backed by `TransientTexturePool`), and `ColorGradePass`/`TextureFilterPass`
- `mani-render` - headless-first `Renderer3D` wrapping `myth_render` on a shared `wgpu` device/queue (PBR, shadows, bloom, SSAO, tone mapping, custom shader templates)
- `mani-anim` - re-exports and helpers around `myth_assets` / `myth_animation` (glTF/GLB loading, skeletons, animation clips)
- `mani-physics` - `PhysicsWorld` wrapping `rapier3d` with `glam` types, generational body/joint handles, lazy BVH sync, sensors, collision events, and joints
- `mani-audio` - `AudioEngine` wrapping `kira` with mixer buses (`Master`, `Sfx`, `Music`, `Ui`), `from_bytes`/`from_file` loading, `AudioClock`, and headless mock backend
- `mani-mmd` - optional MMD plugin (`mmd` feature) backed by `mmd-anim-*` and `myth`: PMX/VMD/VPD loaders, GPU morph targets, `MmdToonMaterial` / `MmdEdgeMaterial`, and Bullet physics integration
- `mani-app` - optional `winit` runner (`app` feature) with `RedrawMode::Continuous` and `RedrawMode::OnDemand`

## Cargo Features

Default features on `mani`: `scene`, `render2d`, `render3d`, `anim`, `physics`, `audio`.

Optional features:
- `app` - enables `mani-app` (`winit` runner)
- `mmd` - enables `mani-mmd` (PMX/VMD/VPD, SDEF, MMD toon shader, physics bridge)
- `vulkan-dmabuf` - enables Linux Vulkan DMA-BUF device extensions via `ash`

### Indie game (with `winit` runner)

```toml
[dependencies]
mani = { git = "https://github.com/FlimixST/mani", features = ["app"] }
```

### Embedded host (custom event loop, MMD, Linux DMA-BUF)

```toml
[dependencies]
mani = { git = "https://github.com/FlimixST/mani", features = ["mmd", "vulkan-dmabuf"] }
```

### Minimal core only (GPU + shaders)

```toml
[dependencies]
mani = { git = "https://github.com/FlimixST/mani", default-features = false }
```

## Development

```sh
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all --check
```

## License

MIT. See [LICENSE](LICENSE).
