const std = @import("std");

pub const max_include_depth: u8 = 8;

pub const IncludeEntry = struct {
    name: []const u8,
    source: []const u8,
};

pub const DefineEntry = struct {
    prefix: []const u8,
};

pub const ComposeError = error{
    IncludeNotFound,
    IncludeCycleOrDepthExceeded,
    OutOfMemory,
};

/// Expands `// #include "name"` directives and prepends prefix snippets.
/// Returns a null-terminated WGSL source buffer owned by the caller.
pub fn compose(
    gpa: std.mem.Allocator,
    root_source: []const u8,
    includes: []const IncludeEntry,
    prefixes: []const []const u8,
) ComposeError![:0]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    for (prefixes) |prefix| {
        try out.appendSlice(gpa, prefix);
        if (prefix.len > 0 and prefix[prefix.len - 1] != '\n') {
            try out.append(gpa, '\n');
        }
    }

    try expandSource(gpa, &out, root_source, includes, 0);
    return try out.toOwnedSliceSentinel(gpa, 0);
}

fn expandSource(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    includes: []const IncludeEntry,
    depth: u8,
) ComposeError!void {
    if (depth >= max_include_depth) {
        return error.IncludeCycleOrDepthExceeded;
    }

    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |line| {
        if (parseIncludeDirective(line)) |inc_name| {
            const inc_src = findInclude(includes, inc_name) orelse return error.IncludeNotFound;
            try expandSource(gpa, out, inc_src, includes, depth + 1);
            continue;
        }
        try out.appendSlice(gpa, line);
        try out.append(gpa, '\n');
    }
}

fn parseIncludeDirective(line: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, line, " \t\r");
    const marker = "// #include \"";
    if (!std.mem.startsWith(u8, trimmed, marker)) return null;
    const rest = trimmed[marker.len..];
    const end_quote = std.mem.indexOfScalar(u8, rest, '"') orelse return null;
    return rest[0..end_quote];
}

fn findInclude(includes: []const IncludeEntry, name: []const u8) ?[]const u8 {
    for (includes) |entry| {
        if (std.mem.eql(u8, entry.name, name)) {
            return entry.source;
        }
    }
    return null;
}

test "shader composer expands nested includes and prefixes" {
    const includes = [_]IncludeEntry{
        .{ .name = "a.wgsl", .source = "const A = 1;\n// #include \"b.wgsl\"" },
        .{ .name = "b.wgsl", .source = "const B = 2;" },
    };
    const root = "// #include \"a.wgsl\"\nfn main() {}";
    const composed = try compose(std.testing.allocator, root, &includes, &.{"// prefix"});
    defer std.testing.allocator.free(composed);

    try std.testing.expect(std.mem.indexOf(u8, composed, "// prefix") != null);
    try std.testing.expect(std.mem.indexOf(u8, composed, "const A = 1;") != null);
    try std.testing.expect(std.mem.indexOf(u8, composed, "const B = 2;") != null);
    try std.testing.expect(std.mem.indexOf(u8, composed, "fn main() {}") != null);
}

test "shader composer rejects include cycles" {
    const includes = [_]IncludeEntry{
        .{ .name = "loop.wgsl", .source = "// #include \"loop.wgsl\"" },
    };
    const res = compose(std.testing.allocator, "// #include \"loop.wgsl\"", &includes, &.{});
    try std.testing.expectError(error.IncludeCycleOrDepthExceeded, res);
}
