# mani

WebGPU 3D/2D rendering, UI, animation, physics, and audio engine library for Rust.

> **Early stage.** `mani` is under active development. Public APIs, module layout, and shader contracts can change without notice.

## Overview

`mani` is the Rust successor to `z3d`, named after Mani (the Moon chased by `hati` in Norse mythology). It started in Zig on top of vendored Dawn, Bullet, FreeType, HarfBuzz, LunaSVG, and miniaudio, and was rewritten in Rust to drop the C/C++ build and FFI layer in favor of pure-Rust crates (`wgpu`, `rapier3d`, `cosmic-text`, `resvg`, `kira`, `gltf`, `rmmd`) while keeping the same WGSL shaders and rendering pipeline.

### Modules

- `mani::core` - generational `Handle`/`Pool`, transforms, linear color, native surface descriptors, input state, image decoding, and async image loading
- `mani::gpu` - `wgpu` `Device` (with Linux Vulkan DMA-BUF import extensions), `SurfaceTarget`, `RenderTarget`, `GpuTexture`, `TextureCache`, `DynamicBuffer`, and shader composer
- `mani::scene` - `World`, scene nodes, 3D/2D cameras, frustum culling, lights, sky/post settings, and GPU particle systems
- `mani::render3d` - 3D `Renderer` with compute skinning and morph targets, cascaded shadow maps, clustered light culling, IBL baking (procedural sky and HDR equirectangular) and BRDF LUT, PBR and MMD toon/edge shading, sorted transparency, Dual Kawase blur/bloom, and post-processing
- `mani::render2d` - `SpriteBatch` for 2D sprites and `UiRenderer` for batched UI quads
- `mani::ui` - texture `Atlas`, `cosmic-text` `FontAtlas` (with shaped-run caching and variable font weight support), `resvg` `SvgCache`, and `UiDrawList` (rects, shadows, icons, gradients, clipping)
- `mani::anim` - skeletal animation (`Skeleton`, `VmdBoneClip`), morph targets (`MorphState`, `VmdMorphClip`), and glTF animation blending (`GltfRig`)
- `mani::formats` - glTF/GLB (`load_gltf_file`) and MMD PMX (`from_pmx`) loaders
- `mani::physics` - Rapier3D rigid body `WorldPhysics` and `MmdPhysicsWorld`
- `mani::audio` - `AudioEngine` for 2D/3D sound playback via `kira`

## Adding to a Rust project

```toml
[dependencies]
mani = { git = "https://github.com/FlimixST/mani" }
```

## Development

```sh
cargo test
cargo clippy --all-targets
```

## License

MIT. See [LICENSE](LICENSE).
