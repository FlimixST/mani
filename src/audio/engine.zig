const std = @import("std");
const zaudio = @import("zaudio");
const handle = @import("../core/handle.zig");

pub const SoundTag = struct {};
pub const SoundId = handle.Handle(SoundTag);

pub const VoiceTag = struct {};
pub const VoiceId = handle.Handle(VoiceTag);

pub const EngineConfig = struct {
    no_device: bool = false,
    sample_rate: u32 = 0,
    channels: u32 = 0,
};

pub const ListenerOptions = struct {
    position: [3]f32,
    forward: [3]f32,
    up: [3]f32 = .{ 0.0, 1.0, 0.0 },
};

pub const Play2dOptions = struct {
    volume: f32 = 1.0,
    pitch: f32 = 1.0,
    loop: bool = false,
};

pub const Play3dOptions = struct {
    position: [3]f32,
    volume: f32 = 1.0,
    pitch: f32 = 1.0,
    loop: bool = false,
    min_distance: f32 = 1.0,
    max_distance: f32 = 100.0,
};

const SoundAsset = struct {
    template: *zaudio.Sound,
};

const VoiceEntry = struct {
    sound: *zaudio.Sound,
    paused: bool = false,
    looping: bool = false,
};

/// Unified audio engine owning a single miniaudio device, decoded SFX bank, and voice pool.
pub const AudioEngine = struct {
    gpa: std.mem.Allocator,
    engine: *zaudio.Engine,
    sounds: handle.Pool(SoundAsset, SoundTag) = .empty,
    voices: handle.Pool(VoiceEntry, VoiceTag) = .empty,

    pub fn init(gpa: std.mem.Allocator, config: EngineConfig) !AudioEngine {
        var cfg = zaudio.Engine.Config.init();
        cfg.no_device = if (config.no_device) .true32 else .false32;
        if (config.sample_rate > 0) {
            cfg.sample_rate = config.sample_rate;
        } else if (config.no_device) {
            cfg.sample_rate = 48_000;
        }
        if (config.channels > 0) {
            cfg.channels = config.channels;
        } else if (config.no_device) {
            cfg.channels = 2;
        }
        const engine = try zaudio.Engine.create(cfg);
        return .{
            .gpa = gpa,
            .engine = engine,
        };
    }

    pub fn deinit(self: *AudioEngine) void {
        self.stopAllVoices();
        var sound_it = self.sounds.iterator();
        while (sound_it.next()) |entry| {
            entry.value.template.destroy();
        }
        self.voices.deinit(self.gpa);
        self.sounds.deinit(self.gpa);
        self.engine.destroy();
        self.* = undefined;
    }

    pub fn setMasterVolume(self: *AudioEngine, volume: f32) !void {
        try self.engine.setVolume(volume);
    }

    pub fn setListener(self: *AudioEngine, options: ListenerOptions) void {
        self.engine.setListenerPosition(0, options.position);
        self.engine.setListenerDirection(0, options.forward);
        self.engine.setListenerWorldUp(0, options.up);
    }

    pub fn soundCount(self: *const AudioEngine) u32 {
        return self.sounds.count();
    }

    pub fn hasSound(self: *const AudioEngine, id: SoundId) bool {
        return self.sounds.contains(id);
    }

    pub fn voiceCount(self: *const AudioEngine) u32 {
        return self.voices.count();
    }

    pub fn loadSound(self: *AudioEngine, path: []const u8) !SoundId {
        const path_z = try self.gpa.dupeSentinel(u8, path, 0);
        defer self.gpa.free(path_z);

        const template = try self.engine.createSoundFromFile(path_z, .{
            .flags = .{ .decode = true },
        });
        errdefer template.destroy();

        return self.sounds.insert(self.gpa, .{ .template = template });
    }

    pub fn unloadSound(self: *AudioEngine, id: SoundId) bool {
        const asset = self.sounds.remove(self.gpa, id) orelse return false;
        asset.template.destroy();
        return true;
    }

    pub fn play2d(self: *AudioEngine, sound_id: SoundId, options: Play2dOptions) !VoiceId {
        const asset = self.sounds.get(sound_id) orelse return error.InvalidSoundId;
        const voice = try self.engine.createSoundCopy(
            asset.template,
            .{ .no_spatialization = true },
            null,
        );
        errdefer voice.destroy();

        voice.setSpatializationEnabled(false);
        voice.setLooping(options.loop);
        voice.setVolume(options.volume);
        voice.setPitch(options.pitch);
        try voice.start();

        return self.voices.insert(self.gpa, .{
            .sound = voice,
            .paused = false,
            .looping = options.loop,
        });
    }

    pub fn play3d(self: *AudioEngine, sound_id: SoundId, options: Play3dOptions) !VoiceId {
        const asset = self.sounds.get(sound_id) orelse return error.InvalidSoundId;
        const voice = try self.engine.createSoundCopy(asset.template, .{}, null);
        errdefer voice.destroy();

        voice.setSpatializationEnabled(true);
        voice.setPosition(options.position);
        voice.setMinDistance(options.min_distance);
        voice.setMaxDistance(options.max_distance);
        voice.setLooping(options.loop);
        voice.setVolume(options.volume);
        voice.setPitch(options.pitch);
        try voice.start();

        return self.voices.insert(self.gpa, .{
            .sound = voice,
            .paused = false,
            .looping = options.loop,
        });
    }

    pub fn stopVoice(self: *AudioEngine, id: VoiceId) bool {
        const entry = self.voices.remove(self.gpa, id) orelse return false;
        entry.sound.stop() catch |err| {
            std.log.warn("voice stop failed: {t}", .{err});
        };
        entry.sound.destroy();
        return true;
    }

    pub fn stopAllVoices(self: *AudioEngine) void {
        var it = self.voices.iterator();
        while (it.next()) |entry| {
            entry.value.sound.stop() catch |err| {
                std.log.warn("voice stop failed: {t}", .{err});
            };
            entry.value.sound.destroy();
        }
        self.voices.clearRetainingCapacity();
    }

    pub fn pauseVoice(self: *AudioEngine, id: VoiceId) bool {
        const entry = self.voices.get(id) orelse return false;
        entry.sound.stop() catch |err| {
            std.log.warn("voice pause failed: {t}", .{err});
            return false;
        };
        entry.paused = true;
        return true;
    }

    pub fn resumeVoice(self: *AudioEngine, id: VoiceId) bool {
        const entry = self.voices.get(id) orelse return false;
        entry.sound.start() catch |err| {
            std.log.warn("voice resume failed: {t}", .{err});
            return false;
        };
        entry.paused = false;
        return true;
    }

    pub fn setVoiceVolume(self: *AudioEngine, id: VoiceId, volume: f32) bool {
        const entry = self.voices.get(id) orelse return false;
        entry.sound.setVolume(volume);
        return true;
    }

    pub fn setVoicePitch(self: *AudioEngine, id: VoiceId, pitch: f32) bool {
        const entry = self.voices.get(id) orelse return false;
        entry.sound.setPitch(pitch);
        return true;
    }

    pub fn setVoicePosition(self: *AudioEngine, id: VoiceId, position: [3]f32) bool {
        const entry = self.voices.get(id) orelse return false;
        entry.sound.setPosition(position);
        return true;
    }

    pub fn isVoicePlaying(self: *const AudioEngine, id: VoiceId) bool {
        const entry = self.voices.getConst(id) orelse return false;
        return !entry.paused and entry.sound.isPlaying();
    }

    pub fn isVoicePaused(self: *const AudioEngine, id: VoiceId) bool {
        const entry = self.voices.getConst(id) orelse return false;
        return entry.paused;
    }

    /// Reaps voices that reached their end while preserving paused voices.
    pub fn update(self: *AudioEngine) void {
        var it = self.voices.iterator();
        while (it.next()) |entry| {
            const at_end = entry.value.sound.isAtEnd();
            if (shouldReapVoice(entry.value.paused, entry.value.looping, at_end)) {
                const removed = self.voices.remove(self.gpa, entry.id) orelse continue;
                removed.sound.destroy();
            }
        }
    }
};

fn shouldReapVoice(paused: bool, looping: bool, at_end: bool) bool {
    if (paused or looping) return false;
    return at_end;
}

/// Streaming music/timeline clock sharing an existing AudioEngine instance.
pub const AudioClock = struct {
    audio: *AudioEngine,
    sound: ?*zaudio.Sound = null,

    pub fn init(audio: *AudioEngine) AudioClock {
        return .{ .audio = audio };
    }

    pub fn deinit(self: *AudioClock) void {
        self.unload();
        self.* = undefined;
    }

    pub fn load(self: *AudioClock, path: []const u8, loop: bool) !void {
        self.unload();
        const path_z = try self.audio.gpa.dupeSentinel(u8, path, 0);
        defer self.audio.gpa.free(path_z);

        const sound = try self.audio.engine.createSoundFromFile(path_z, .{
            .flags = .{ .stream = true },
        });
        errdefer sound.destroy();
        sound.setLooping(loop);
        self.sound = sound;
    }

    pub fn unload(self: *AudioClock) void {
        if (self.sound) |s| {
            s.stop() catch |err| {
                std.log.warn("clock stop failed: {t}", .{err});
            };
            s.destroy();
            self.sound = null;
        }
    }

    pub fn play(self: *AudioClock) !void {
        const s = self.sound orelse return error.NotLoaded;
        try s.start();
    }

    pub fn pause(self: *AudioClock) !void {
        const s = self.sound orelse return;
        try s.stop();
    }

    pub fn stop(self: *AudioClock) void {
        const s = self.sound orelse return;
        s.stop() catch |err| {
            std.log.warn("clock stop failed: {t}", .{err});
        };
        s.seekToPcmFrame(0) catch |err| {
            std.log.warn("clock rewind failed: {t}", .{err});
        };
    }

    pub fn seek(self: *AudioClock, seconds: f32) !void {
        const s = self.sound orelse return error.NotLoaded;
        try s.seekToSecond(@max(seconds, 0.0));
    }

    pub fn positionSeconds(self: *const AudioClock) !?f32 {
        const s = self.sound orelse return null;
        return try s.getCursorInSeconds();
    }

    pub fn durationSeconds(self: *const AudioClock) !?f32 {
        const s = self.sound orelse return null;
        return try s.getLengthInSeconds();
    }

    pub fn isPlaying(self: *const AudioClock) bool {
        const s = self.sound orelse return false;
        return s.isPlaying();
    }

    pub fn setVolume(self: *AudioClock, volume: f32) void {
        const s = self.sound orelse return;
        s.setVolume(volume);
    }
};

test "shouldReapVoice keeps paused and looping voices alive" {
    try std.testing.expect(!shouldReapVoice(true, false, true));
    try std.testing.expect(!shouldReapVoice(true, false, false));
    try std.testing.expect(!shouldReapVoice(false, true, true));
    try std.testing.expect(!shouldReapVoice(false, false, false));
    try std.testing.expect(shouldReapVoice(false, false, true));
}

test "audio engine initializes headless and rejects invalid handles" {
    zaudio.init(std.testing.allocator);
    defer zaudio.deinit();

    var audio = try AudioEngine.init(std.testing.allocator, .{ .no_device = true });
    defer audio.deinit();

    try std.testing.expectEqual(@as(u32, 0), audio.soundCount());
    try std.testing.expectEqual(@as(u32, 0), audio.voiceCount());

    audio.setListener(.{
        .position = .{ 0.0, 1.5, 0.0 },
        .forward = .{ 0.0, 0.0, -1.0 },
    });
    try audio.setMasterVolume(0.8);

    try std.testing.expect(!audio.hasSound(.invalid));
    try std.testing.expect(!audio.unloadSound(.invalid));
    try std.testing.expectError(
        error.InvalidSoundId,
        audio.play2d(.invalid, .{}),
    );
    try std.testing.expectError(
        error.InvalidSoundId,
        audio.play3d(.invalid, .{ .position = .{ 1.0, 0.0, 0.0 } }),
    );
    try std.testing.expect(!audio.stopVoice(.invalid));
    try std.testing.expect(!audio.pauseVoice(.invalid));
    try std.testing.expect(!audio.resumeVoice(.invalid));
    try std.testing.expect(!audio.setVoiceVolume(.invalid, 0.5));
    try std.testing.expect(!audio.setVoicePitch(.invalid, 1.2));
    try std.testing.expect(!audio.setVoicePosition(.invalid, .{ 1.0, 2.0, 3.0 }));
    try std.testing.expect(!audio.isVoicePlaying(.invalid));
    try std.testing.expect(!audio.isVoicePaused(.invalid));

    audio.update();

    var clock = AudioClock.init(&audio);
    defer clock.deinit();
    try std.testing.expect(!clock.isPlaying());
    try std.testing.expectEqual(@as(?f32, null), try clock.positionSeconds());
    try std.testing.expectEqual(@as(?f32, null), try clock.durationSeconds());
    try std.testing.expectError(error.NotLoaded, clock.play());
    try std.testing.expectError(error.NotLoaded, clock.seek(1.0));
}
