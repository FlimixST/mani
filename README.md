# z3d

WebGPU 3D/2D rendering, UI, animation, physics, and audio engine library for Zig.

> **Early stage.** `z3d` is under active development. Public APIs, module layout, and shader contracts can change without notice. Working examples, full documentation, and guides are coming soon.

## Overview

`z3d` is a Zig module built on WebGPU (via vendored `zgpu` / Dawn) that combines a 3D scene renderer, a 2D sprite and UI renderer, skeletal/morph animation, glTF and MMD asset loaders, Bullet physics, and 2D/3D audio in one package.

### Modules

- `z3d.core` - generational `Handle`/`Pool`, transforms, linear color, native surface descriptors, input state, image decoding, and async image loading
- `z3d.gpu` - WebGPU `Device`, `SurfaceTarget`, `RenderTarget`, `GpuTexture`, `TextureCache`, `DynamicBuffer`, and shader helpers
- `z3d.scene` - `World`, scene nodes, 3D/2D cameras, frustum culling, lights, sky/post settings, and GPU particle systems
- `z3d.render3d` - 3D `Renderer` with compute skinning and morph targets, cascaded shadow maps, clustered light culling, IBL baking and BRDF LUT, PBR and MMD toon/edge shading, sorted transparency, Dual Kawase blur/bloom, and post-processing
- `z3d.render2d` - `SpriteBatch` for 2D sprites and `UiRenderer` for batched UI quads
- `z3d.ui` - texture `Atlas`, FreeType + HarfBuzz `FontAtlas`, LunaSVG `SvgCache`, and `UiDrawList` (rects, shadows, icons, gradients, clipping)
- `z3d.anim` - skeletal animation (`Skeleton`, `VmdBoneClip`), morph targets (`MorphState`, `VmdMorphClip`), and glTF animation blending (`GltfRig`)
- `z3d.formats` - glTF/GLB (`loadGltfFile`) and MMD PMX (`fromPmx`) loaders
- `z3d.physics` - Bullet rigid body `WorldPhysics` and `MmdPhysicsWorld`
- `z3d.audio` - `AudioEngine` for 2D/3D sound playback via `zaudio` (miniaudio)

## Requirements

- **Zig 0.17.1**
- System libraries (`pkg-config`):
  - `freetype2`
  - `harfbuzz`
  - `webp` (`libwebp`)
- On Linux: `libX11` (linked by Dawn)

## Adding to a Zig project

Fetch `z3d` into `build.zig.zon`:

```sh
zig fetch --save git+https://github.com/FlimixST/z3d
```

Import the `z3d` module in `build.zig`:

```zig
const z3d = b.dependency("z3d", .{
    .target = target,
    .optimize = optimize,
});
exe.root_module.addImport("z3d", z3d.module("z3d"));
```

Call `z3d.initGlobal` once at startup before using C-backed subsystems (`zmesh`, `zstbi`, `zbullet`, `zaudio`), and `z3d.deinitGlobal` on shutdown:

```zig
const std = @import("std");
const z3d = @import("z3d");

pub fn main(init: std.process.Init) !void {
    try z3d.initGlobal(init.gpa);
    defer z3d.deinitGlobal();
}
```

## Development

```sh
zig build test --summary all
zig build fmt
```

## License

MIT. See [LICENSE](LICENSE).
