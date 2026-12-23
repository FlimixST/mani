const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const zmath = b.dependency("zmath", .{ .target = target, .optimize = optimize });
    const zstbi = b.dependency("zstbi", .{ .target = target, .optimize = optimize });
    const zmesh = b.dependency("zmesh", .{ .target = target, .optimize = optimize });
    const zaudio = b.dependency("zaudio", .{ .target = target, .optimize = optimize });
    const zgpu = b.dependency("zgpu", .{
        .target = target,
        .optimize = optimize,
        .max_num_bindings_per_group = 16,
    });
    const zbullet = b.dependency("zbullet", .{ .target = target, .optimize = optimize });
    const zmmd = b.dependency("zmmd", .{ .target = target, .optimize = optimize });
    const plutovg = b.dependency("plutovg", .{});
    const lunasvg = b.dependency("lunasvg", .{});

    const mod = b.addModule("z3d", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
    });
    mod.addImport("zmath", zmath.module("root"));
    mod.addImport("zstbi", zstbi.module("root"));
    mod.addImport("zmesh", zmesh.module("root"));
    mod.addImport("zaudio", zaudio.module("root"));
    mod.addImport("zgpu", zgpu.module("root"));
    mod.addImport("zbullet", zbullet.module("root"));
    mod.addImport("zmmd", zmmd.module("zmmd"));

    mod.linkLibrary(zmesh.artifact("zmesh"));
    mod.linkLibrary(zaudio.artifact("miniaudio"));
    mod.linkLibrary(zgpu.artifact("zdawn"));
    mod.linkLibrary(zbullet.artifact("cbullet"));
    linkDawnFromDep(zgpu, mod, target.result);

    const svg_lib = buildLunaSvg(b, target, optimize, plutovg, lunasvg);
    mod.linkLibrary(svg_lib);
    mod.addCSourceFile(.{
        .file = b.path("libs/ui_text/ui_text.c"),
        .flags = &.{"-O2"},
    });
    mod.linkSystemLibrary("freetype2", .{});
    mod.linkSystemLibrary("harfbuzz", .{});
    mod.linkSystemLibrary("webp", .{});

    const tests = b.addTest(.{ .root_module = mod });
    const run_tests = b.addRunArtifact(tests);
    b.step("test", "Run z3d unit tests").dependOn(&run_tests.step);

    const fmt_step = b.addFmt(.{
        .paths = b.pathList(&.{ "src", "build.zig", "build.zig.zon" }),
    });
    b.step("fmt", "Format Zig source files").dependOn(&fmt_step.step);
}

fn linkDawnFromDep(
    zgpu_dep: *std.Build.Dependency,
    mod: *std.Build.Module,
    target: std.Target,
) void {
    const zb = zgpu_dep.builder;
    switch (target.os.tag) {
        .windows => {
            if (zb.lazyDependency("dawn_x86_64_windows_gnu", .{})) |dawn| {
                mod.addLibraryPath(dawn.path(""));
            }
        },
        .linux => {
            if (target.cpu.arch.isX86()) {
                if (zb.lazyDependency("dawn_x86_64_linux_gnu", .{})) |dawn| {
                    mod.addLibraryPath(dawn.path("lib64"));
                }
            } else if (target.cpu.arch.isAARCH64()) {
                if (zb.lazyDependency("dawn_aarch64_linux_gnu", .{})) |dawn| {
                    mod.addLibraryPath(dawn.path("lib64"));
                }
            }
            mod.linkSystemLibrary("webgpu_dawn", .{ .use_pkg_config = .no });
            // Pass libstdc++.so.6 as an object file because Zig rewrites -lstdc++ to bundled libc++.
            linkSystemLibStdCpp(mod);
            mod.linkSystemLibrary("dl", .{ .use_pkg_config = .no });
            mod.linkSystemLibrary("pthread", .{ .use_pkg_config = .no });
            return;
        },
        .macos => {
            if (target.cpu.arch.isX86()) {
                if (zb.lazyDependency("dawn_x86_64_macos", .{})) |dawn| {
                    mod.addLibraryPath(dawn.path(""));
                }
            } else if (target.cpu.arch.isAARCH64()) {
                if (zb.lazyDependency("dawn_aarch64_macos", .{})) |dawn| {
                    mod.addLibraryPath(dawn.path(""));
                }
            }
        },
        else => {},
    }
    mod.linkSystemLibrary("dawn", .{ .use_pkg_config = .no });
}

fn linkSystemLibStdCpp(mod: *std.Build.Module) void {
    const io = mod.owner.graph.io;
    const candidates = [_][]const u8{
        "/usr/lib/libstdc++.so.6",
        "/usr/lib64/libstdc++.so.6",
        "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
        "/usr/lib/aarch64-linux-gnu/libstdc++.so.6",
    };
    for (candidates) |path| {
        if (std.Io.Dir.accessAbsolute(io, path, .{})) |_| {
            mod.addObjectFile(.{ .cwd_relative = path });
            return;
        } else |_| {}
    }
}

fn buildLunaSvg(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    plutovg: *std.Build.Dependency,
    lunasvg: *std.Build.Dependency,
) *std.Build.Step.Compile {
    const lib_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
    });
    lib_mod.addIncludePath(plutovg.path("include"));
    lib_mod.addIncludePath(plutovg.path("source"));
    lib_mod.addIncludePath(lunasvg.path("include"));
    lib_mod.addIncludePath(lunasvg.path("source"));

    const c_flags = [_][]const u8{
        "-O2",
        "-DPLUTOVG_BUILD_STATIC",
        "-fno-sanitize=undefined",
    };
    const cpp_flags = [_][]const u8{
        "-O2",
        "-std=c++17",
        "-DPLUTOVG_BUILD_STATIC",
        "-DLUNASVG_BUILD_STATIC",
        "-fno-sanitize=undefined",
    };

    lib_mod.addCSourceFiles(.{
        .root = plutovg.path("source"),
        .files = &.{
            "plutovg-blend.c",
            "plutovg-canvas.c",
            "plutovg-font.c",
            "plutovg-ft-math.c",
            "plutovg-ft-raster.c",
            "plutovg-ft-stroker.c",
            "plutovg-matrix.c",
            "plutovg-paint.c",
            "plutovg-path.c",
            "plutovg-rasterize.c",
            "plutovg-surface.c",
        },
        .flags = &c_flags,
    });
    lib_mod.addCSourceFiles(.{
        .root = lunasvg.path("source"),
        .files = &.{
            "graphics.cpp",
            "lunasvg.cpp",
            "svgelement.cpp",
            "svggeometryelement.cpp",
            "svglayoutstate.cpp",
            "svgpaintelement.cpp",
            "svgparser.cpp",
            "svgproperty.cpp",
            "svgrenderstate.cpp",
            "svgtextelement.cpp",
        },
        .flags = &cpp_flags,
    });
    lib_mod.addCSourceFile(.{
        .file = b.path("libs/svg/lunasvg_shim.cpp"),
        .flags = &cpp_flags,
    });

    return b.addLibrary(.{
        .name = "z3d_lunasvg",
        .linkage = .static,
        .root_module = lib_mod,
    });
}
