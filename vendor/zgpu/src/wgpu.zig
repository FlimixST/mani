const std = @import("std");

test "extern struct ABI compatibility" {
    @setEvalBranchQuota(20_000);
    const wgpu = @import("dawn_webgpu");
    inline for (comptime std.meta.declarations(@This())) |decl| {
        const ZigType = @field(@This(), decl);
        if (@TypeOf(ZigType) != type) {
            continue;
        }
        if (comptime std.meta.activeTag(@typeInfo(ZigType)) == .@"struct" and
            @typeInfo(ZigType).@"struct".layout == .@"extern")
        {
            const wgpu_name = "WGPU" ++ decl;
            const CType = @field(wgpu, wgpu_name);
            std.testing.expectEqual(@sizeOf(CType), @sizeOf(ZigType)) catch |err| {
                std.log.err("@sizeOf({s}) != @sizeOf({s})", .{ wgpu_name, decl });
                return err;
            };
            comptime var i: usize = 0;
            inline for (comptime std.meta.fieldNames(CType)) |c_field_name| {
                std.testing.expectEqual(
                    @offsetOf(CType, c_field_name),
                    @offsetOf(ZigType, std.meta.fieldNames(ZigType)[i]),
                ) catch |err| {
                    std.log.err(
                        "@offsetOf({s}, {s}) != @offsetOf({s}, {s})",
                        .{ wgpu_name, c_field_name, decl, std.meta.fieldNames(ZigType)[i] },
                    );
                    return err;
                };
                i += 1;
            }
        }
    }
}

pub const strlen: usize = std.math.maxInt(usize);
pub const whole_size: u64 = std.math.maxInt(u64);
pub const whole_map_size: usize = std.math.maxInt(usize);
pub const depth_slice_undefined: u32 = std.math.maxInt(u32);
pub const mip_level_count_undefined: u32 = std.math.maxInt(u32);
pub const array_layer_count_undefined: u32 = std.math.maxInt(u32);
pub const copy_stride_undefined: u32 = std.math.maxInt(u32);
pub const query_set_index_undefined: u32 = std.math.maxInt(u32);

pub const U32Bool = enum(u32) {
    false = 0,
    true = 1,

    pub inline fn fromBool(v: bool) U32Bool {
        return if (v) .true else .false;
    }

    pub inline fn toBool(v: U32Bool) bool {
        return v != .false;
    }
};

pub const OptionalBool = enum(u32) {
    false = 0,
    true = 1,
    undef = 2,

    pub inline fn fromBool(v: bool) OptionalBool {
        return if (v) .true else .false;
    }
};

pub const StringView = extern struct {
    data: ?[*]const u8 = null,
    length: usize = strlen,

    pub const empty: StringView = .{ .data = null, .length = 0 };

    pub inline fn fromSlice(s: []const u8) StringView {
        return .{ .data = s.ptr, .length = s.len };
    }

    pub inline fn fromSentinel(s: ?[*:0]const u8) StringView {
        if (s) |ptr| {
            return .{ .data = ptr, .length = strlen };
        }
        return .{ .data = null, .length = strlen };
    }

    pub inline fn toSlice(self: StringView) []const u8 {
        const ptr = self.data orelse return "";
        if (self.length == strlen) {
            return std.mem.span(@as([*:0]const u8, @ptrCast(ptr)));
        }
        return ptr[0..self.length];
    }
};

pub const Future = extern struct {
    id: u64 = 0,
};

pub const FutureWaitInfo = extern struct {
    future: Future,
    completed: U32Bool = .false,
};

pub const StructType = SType;
pub const BufferMapAsyncStatus = MapAsyncStatus;

pub const AdapterType = enum(u32) {
    discrete_gpu = 0x00000001,
    integrated_gpu = 0x00000002,
    cpu = 0x00000003,
    unknown = 0x00000004,
};

pub const AddressMode = enum(u32) {
    undef = 0x00000000,
    clamp_to_edge = 0x00000001,
    repeat = 0x00000002,
    mirror_repeat = 0x00000003,
};

pub const AlphaMode = enum(u32) {
    opaq = 0x00000001,
    premultiplied = 0x00000002,
    unpremultiplied = 0x00000003,
};

pub const BackendType = enum(u32) {
    undef = 0x00000000,
    nul = 0x00000001,
    web_gpu = 0x00000002,
    d3_d11 = 0x00000003,
    d3_d12 = 0x00000004,
    metal = 0x00000005,
    vulkan = 0x00000006,
    open_gl = 0x00000007,
    open_gles = 0x00000008,
};

pub const BlendFactor = enum(u32) {
    undef = 0x00000000,
    zero = 0x00000001,
    one = 0x00000002,
    src = 0x00000003,
    one_minus_src = 0x00000004,
    src_alpha = 0x00000005,
    one_minus_src_alpha = 0x00000006,
    dst = 0x00000007,
    one_minus_dst = 0x00000008,
    dst_alpha = 0x00000009,
    one_minus_dst_alpha = 0x0000000A,
    src_alpha_saturated = 0x0000000B,
    constant = 0x0000000C,
    one_minus_constant = 0x0000000D,
    src1 = 0x0000000E,
    one_minus_src1 = 0x0000000F,
    src1_alpha = 0x00000010,
    one_minus_src1_alpha = 0x00000011,
};

pub const BlendOperation = enum(u32) {
    undef = 0x00000000,
    add = 0x00000001,
    subtract = 0x00000002,
    reverse_subtract = 0x00000003,
    min = 0x00000004,
    max = 0x00000005,
};

pub const BufferBindingType = enum(u32) {
    binding_not_used = 0x00000000,
    undef = 0x00000001,
    uniform = 0x00000002,
    storage = 0x00000003,
    read_only_storage = 0x00000004,
};

pub const BufferMapState = enum(u32) {
    unmapped = 0x00000001,
    pending = 0x00000002,
    mapped = 0x00000003,
};

pub const CallbackMode = enum(u32) {
    wait_any_only = 0x00000001,
    allow_process_events = 0x00000002,
    allow_spontaneous = 0x00000003,
};

pub const CompareFunction = enum(u32) {
    undef = 0x00000000,
    never = 0x00000001,
    less = 0x00000002,
    equal = 0x00000003,
    less_equal = 0x00000004,
    greater = 0x00000005,
    not_equal = 0x00000006,
    greater_equal = 0x00000007,
    always = 0x00000008,
};

pub const CompilationInfoRequestStatus = enum(u32) {
    success = 0x00000001,
    callback_cancelled = 0x00000002,
};

pub const CompilationMessageType = enum(u32) {
    err = 0x00000001,
    warning = 0x00000002,
    info = 0x00000003,
};

pub const CompositeAlphaMode = enum(u32) {
    auto = 0x00000000,
    opaq = 0x00000001,
    premultiplied = 0x00000002,
    unpremultiplied = 0x00000003,
    inherit = 0x00000004,
};

pub const CreatePipelineAsyncStatus = enum(u32) {
    success = 0x00000001,
    callback_cancelled = 0x00000002,
    validation_error = 0x00000003,
    internal_error = 0x00000004,
};

pub const CullMode = enum(u32) {
    undef = 0x00000000,
    none = 0x00000001,
    front = 0x00000002,
    back = 0x00000003,
};

pub const DeviceLostReason = enum(u32) {
    unknown = 0x00000001,
    destroyed = 0x00000002,
    callback_cancelled = 0x00000003,
    failed_creation = 0x00000004,
};

pub const ErrorFilter = enum(u32) {
    validation = 0x00000001,
    out_of_memory = 0x00000002,
    internal = 0x00000003,
};

pub const ErrorType = enum(u32) {
    no_error = 0x00000001,
    validation = 0x00000002,
    out_of_memory = 0x00000003,
    internal = 0x00000004,
    unknown = 0x00000005,
};

pub const FeatureLevel = enum(u32) {
    undef = 0x00000000,
    compatibility = 0x00000001,
    core = 0x00000002,
};

pub const FeatureName = enum(u32) {
    core_features_and_limits = 0x00000001,
    depth_clip_control = 0x00000002,
    depth32_float_stencil8 = 0x00000003,
    texture_compression_bc = 0x00000004,
    texture_compression_bc_sliced3_d = 0x00000005,
    texture_compression_etc2 = 0x00000006,
    texture_compression_astc = 0x00000007,
    texture_compression_astc_sliced3_d = 0x00000008,
    timestamp_query = 0x00000009,
    indirect_first_instance = 0x0000000A,
    shader_f16 = 0x0000000B,
    rg11_b10_ufloat_renderable = 0x0000000C,
    bgra8_unorm_storage = 0x0000000D,
    float32_filterable = 0x0000000E,
    float32_blendable = 0x0000000F,
    clip_distances = 0x00000010,
    dual_source_blending = 0x00000011,
    subgroups = 0x00000012,
    texture_formats_tier1 = 0x00000013,
    texture_formats_tier2 = 0x00000014,
    primitive_index = 0x00000015,
    texture_component_swizzle = 0x00000016,
    subgroup_size_control = 0x00000017,
    texture_compression_unaligned = 0x00000018,
    atomic_vec2u_min_max = 0x00000019,
    dawn_internal_usages = 0x00050000,
    dawn_multi_planar_formats = 0x00050001,
    dawn_native = 0x00050002,
    chromium_experimental_timestamp_query_inside_passes = 0x00050003,
    implicit_device_synchronization = 0x00050004,
    transient_attachments = 0x00050006,
    msaa_render_to_single_sampled = 0x00050007,
    d3_d11_multithread_protected = 0x00050008,
    angle_texture_sharing = 0x00050009,
    pixel_local_storage_coherent = 0x0005000A,
    pixel_local_storage_non_coherent = 0x0005000B,
    unorm16_texture_formats = 0x0005000C,
    multi_planar_format_extended_usages = 0x0005000D,
    multi_planar_format_p010 = 0x0005000E,
    host_mapped_pointer = 0x0005000F,
    multi_planar_render_targets = 0x00050010,
    multi_planar_format_nv12a = 0x00050011,
    framebuffer_fetch = 0x00050012,
    buffer_map_extended_usages = 0x00050013,
    adapter_properties_memory_heaps = 0x00050014,
    adapter_properties_d3_d = 0x00050015,
    adapter_properties_vk = 0x00050016,
    dawn_format_capabilities = 0x00050017,
    dawn_drm_format_capabilities = 0x00050018,
    multi_planar_format_nv16 = 0x00050019,
    multi_planar_format_nv24 = 0x0005001A,
    multi_planar_format_p210 = 0x0005001B,
    multi_planar_format_p410 = 0x0005001C,
    shared_texture_memory_vk_dedicated_allocation = 0x0005001D,
    shared_texture_memory_a_hardware_buffer = 0x0005001E,
    shared_texture_memory_dma_buf = 0x0005001F,
    shared_texture_memory_opaque_fd = 0x00050020,
    shared_texture_memory_zircon_handle = 0x00050021,
    shared_texture_memory_dxgi_shared_handle = 0x00050022,
    shared_texture_memory_d3_d11_texture2_d = 0x00050023,
    shared_texture_memory_io_surface = 0x00050024,
    shared_texture_memory_egl_image = 0x00050025,
    shared_fence_vk_semaphore_opaque_fd = 0x00050026,
    shared_fence_sync_fd = 0x00050027,
    shared_fence_vk_semaphore_zircon_handle = 0x00050028,
    shared_fence_dxgi_shared_handle = 0x00050029,
    shared_fence_mtl_shared_event = 0x0005002A,
    shared_buffer_memory_d3_d12_resource = 0x0005002B,
    static_samplers = 0x0005002C,
    y_cb_cr_vulkan_samplers = 0x0005002D,
    shader_module_compilation_options = 0x0005002E,
    dawn_load_resolve_texture = 0x0005002F,
    dawn_partial_load_resolve_texture = 0x00050030,
    multi_draw_indirect = 0x00050031,
    dawn_texel_copy_buffer_row_alignment = 0x00050032,
    flexible_texture_views = 0x00050033,
    chromium_experimental_subgroup_matrix = 0x00050034,
    shared_fence_egl_sync = 0x00050035,
    dawn_device_allocator_control = 0x00050036,
    adapter_properties_wgpu = 0x00050037,
    shared_buffer_memory_from_windows_handle = 0x00050038,
    shared_texture_memory_d3_d12_resource = 0x00050039,
    chromium_experimental_sampling_resource_table = 0x0005003A,
    unorm16_formats_for_external_texture = 0x0005003B,
    opaque_y_cb_cr_android_for_external_texture = 0x0005003C,
    unorm16_filterable = 0x0005003D,
    render_pass_render_area = 0x0005003E,
    adapter_properties_drm = 0x0005003F,
    dawn_allow_undefined_load_store_op = 0x00050040,
    buffer_map_write_extended_usages = 0x00050041,
    shared_buffer_memory_host_pointer = 0x00050042,
    shared_texture_memory_dxgiy410 = 0x00050043,
    shared_texture_memory_dxgiy210 = 0x00050044,
    dawn_multi_planar_plane_copy = 0x00050045,
};

pub const FilterMode = enum(u32) {
    undef = 0x00000000,
    nearest = 0x00000001,
    linear = 0x00000002,
};

pub const FrontFace = enum(u32) {
    undef = 0x00000000,
    ccw = 0x00000001,
    cw = 0x00000002,
};

pub const IndexFormat = enum(u32) {
    undef = 0x00000000,
    uint16 = 0x00000001,
    uint32 = 0x00000002,
};

pub const InstanceFeatureName = enum(u32) {
    timed_wait_any = 0x00000001,
    shader_source_spirv = 0x00000002,
    multiple_devices_per_adapter = 0x00000003,
};

pub const LoadOp = enum(u32) {
    undef = 0x00000000,
    load = 0x00000001,
    clear = 0x00000002,
    expand_resolve_texture = 0x00050003,
};

pub const LoggingType = enum(u32) {
    verbose = 0x00000001,
    info = 0x00000002,
    warning = 0x00000003,
    err = 0x00000004,
};

pub const MapAsyncStatus = enum(u32) {
    success = 0x00000001,
    callback_cancelled = 0x00000002,
    err = 0x00000003,
    aborted = 0x00000004,
};

pub const MipmapFilterMode = enum(u32) {
    undef = 0x00000000,
    nearest = 0x00000001,
    linear = 0x00000002,
};

pub const PopErrorScopeStatus = enum(u32) {
    success = 0x00000001,
    callback_cancelled = 0x00000002,
    err = 0x00000003,
};

pub const PowerPreference = enum(u32) {
    undef = 0x00000000,
    low_power = 0x00000001,
    high_performance = 0x00000002,
};

pub const PresentMode = enum(u32) {
    undef = 0x00000000,
    fifo = 0x00000001,
    fifo_relaxed = 0x00000002,
    immediate = 0x00000003,
    mailbox = 0x00000004,
};

pub const PrimitiveTopology = enum(u32) {
    undef = 0x00000000,
    point_list = 0x00000001,
    line_list = 0x00000002,
    line_strip = 0x00000003,
    triangle_list = 0x00000004,
    triangle_strip = 0x00000005,
};

pub const QueryType = enum(u32) {
    occlusion = 0x00000001,
    timestamp = 0x00000002,
};

pub const QueueWorkDoneStatus = enum(u32) {
    success = 0x00000001,
    callback_cancelled = 0x00000002,
    err = 0x00000003,
};

pub const RequestAdapterStatus = enum(u32) {
    success = 0x00000001,
    callback_cancelled = 0x00000002,
    unavailable = 0x00000003,
    err = 0x00000004,
};

pub const RequestDeviceStatus = enum(u32) {
    success = 0x00000001,
    callback_cancelled = 0x00000002,
    err = 0x00000003,
};

pub const SamplerBindingType = enum(u32) {
    binding_not_used = 0x00000000,
    undef = 0x00000001,
    filtering = 0x00000002,
    non_filtering = 0x00000003,
    comparison = 0x00000004,
};

pub const Status = enum(u32) {
    success = 0x00000001,
    err = 0x00000002,
};

pub const StencilOperation = enum(u32) {
    undef = 0x00000000,
    keep = 0x00000001,
    zero = 0x00000002,
    replace = 0x00000003,
    invert = 0x00000004,
    increment_clamp = 0x00000005,
    decrement_clamp = 0x00000006,
    increment_wrap = 0x00000007,
    decrement_wrap = 0x00000008,
};

pub const StorageTextureAccess = enum(u32) {
    binding_not_used = 0x00000000,
    undef = 0x00000001,
    write_only = 0x00000002,
    read_only = 0x00000003,
    read_write = 0x00000004,
};

pub const StoreOp = enum(u32) {
    undef = 0x00000000,
    store = 0x00000001,
    discard = 0x00000002,
};

pub const SType = enum(u32) {
    shader_source_spirv = 0x00000001,
    shader_source_wgsl = 0x00000002,
    render_pass_max_draw_count = 0x00000003,
    surface_source_metal_layer = 0x00000004,
    surface_source_windows_hwnd = 0x00000005,
    surface_source_xlib_window = 0x00000006,
    surface_source_wayland_surface = 0x00000007,
    surface_source_android_native_window = 0x00000008,
    surface_source_xcb_window = 0x00000009,
    surface_color_management = 0x0000000A,
    request_adapter_web_xr_options = 0x0000000B,
    texture_component_swizzle_descriptor = 0x0000000C,
    external_texture_binding_layout = 0x0000000D,
    external_texture_binding_entry = 0x0000000E,
    compatibility_mode_limits = 0x0000000F,
    texture_binding_view_dimension = 0x00000010,
    emscripten_surface_source_canvas_html_selector = 0x00040000,
    surface_descriptor_from_windows_core_window = 0x00050000,
    surface_descriptor_from_windows_uwp_swap_chain_panel = 0x00050003,
    dawn_texture_internal_usage_descriptor = 0x00050004,
    dawn_encoder_internal_usage_descriptor = 0x00050005,
    dawn_instance_descriptor = 0x00050006,
    dawn_cache_device_descriptor = 0x00050007,
    dawn_adapter_properties_power_preference = 0x00050008,
    dawn_buffer_descriptor_error_info_from_wire_client = 0x00050009,
    dawn_toggles_descriptor = 0x0005000A,
    dawn_shader_module_spirv_options_descriptor = 0x0005000B,
    request_adapter_options_luid = 0x0005000C,
    request_adapter_options_get_gl_proc = 0x0005000D,
    request_adapter_options_d3_d11_device = 0x0005000E,
    dawn_render_pass_sample_count = 0x0005000F,
    render_pass_pixel_local_storage = 0x00050010,
    pipeline_layout_pixel_local_storage = 0x00050011,
    buffer_host_mapped_pointer = 0x00050012,
    adapter_properties_memory_heaps = 0x00050013,
    adapter_properties_d3_d = 0x00050014,
    adapter_properties_vk = 0x00050015,
    dawn_wire_wgsl_control = 0x00050016,
    dawn_wgsl_blocklist = 0x00050017,
    dawn_drm_format_capabilities = 0x00050018,
    shader_module_compilation_options = 0x00050019,
    color_target_state_expand_resolve_texture_dawn = 0x0005001A,
    render_pass_render_area_rect = 0x0005001B,
    shared_texture_memory_vk_dedicated_allocation_descriptor = 0x0005001C,
    shared_texture_memory_a_hardware_buffer_descriptor = 0x0005001D,
    shared_texture_memory_dma_buf_descriptor = 0x0005001E,
    shared_texture_memory_opaque_fd_descriptor = 0x0005001F,
    shared_texture_memory_zircon_handle_descriptor = 0x00050020,
    shared_texture_memory_dxgi_shared_handle_descriptor = 0x00050021,
    shared_texture_memory_d3_d11_texture2_d_descriptor = 0x00050022,
    shared_texture_memory_io_surface_descriptor = 0x00050023,
    shared_texture_memory_egl_image_descriptor = 0x00050024,
    shared_texture_memory_initialized_begin_state = 0x00050025,
    shared_texture_memory_initialized_end_state = 0x00050026,
    shared_texture_memory_vk_image_layout_begin_state = 0x00050027,
    shared_texture_memory_vk_image_layout_end_state = 0x00050028,
    shared_texture_memory_d3_d_swapchain_begin_state = 0x00050029,
    shared_fence_vk_semaphore_opaque_fd_descriptor = 0x0005002A,
    shared_fence_vk_semaphore_opaque_fd_export_info = 0x0005002B,
    shared_fence_sync_fd_descriptor = 0x0005002C,
    shared_fence_sync_fd_export_info = 0x0005002D,
    shared_fence_vk_semaphore_zircon_handle_descriptor = 0x0005002E,
    shared_fence_vk_semaphore_zircon_handle_export_info = 0x0005002F,
    shared_fence_dxgi_shared_handle_descriptor = 0x00050030,
    shared_fence_dxgi_shared_handle_export_info = 0x00050031,
    shared_fence_mtl_shared_event_descriptor = 0x00050032,
    shared_fence_mtl_shared_event_export_info = 0x00050033,
    shared_buffer_memory_d3_d12_resource_descriptor = 0x00050034,
    static_sampler_binding_layout = 0x00050035,
    y_cb_cr_vk_descriptor = 0x00050036,
    shared_texture_memory_a_hardware_buffer_properties = 0x00050037,
    a_hardware_buffer_properties = 0x00050038,
    dawn_texel_copy_buffer_row_alignment_limits = 0x0005003A,
    adapter_properties_subgroup_matrix_configs = 0x0005003B,
    shared_fence_egl_sync_descriptor = 0x0005003C,
    shared_fence_egl_sync_export_info = 0x0005003D,
    dawn_injected_invalid_s_type = 0x0005003E,
    dawn_compilation_message_utf16 = 0x0005003F,
    dawn_fake_buffer_oom_for_testing = 0x00050040,
    surface_descriptor_from_windows_win_ui_swap_chain_panel = 0x00050041,
    dawn_device_allocator_control = 0x00050042,
    dawn_host_mapped_pointer_limits = 0x00050043,
    render_pass_descriptor_resolve_rect = 0x00050044,
    request_adapter_web_gpu_backend_options = 0x00050045,
    dawn_fake_device_initialize_error_for_testing = 0x00050046,
    shared_texture_memory_d3_d11_begin_state = 0x00050047,
    dawn_consume_adapter_descriptor = 0x00050048,
    texel_buffer_binding_entry = 0x00050049,
    texel_buffer_binding_layout = 0x0005004A,
    shared_texture_memory_metal_end_access_state = 0x0005004B,
    adapter_properties_wgpu = 0x0005004C,
    shared_buffer_memory_from_windows_handle_descriptor = 0x0005004D,
    shared_texture_memory_d3_d12_resource_descriptor = 0x0005004E,
    request_adapter_options_angle_virtualization_group = 0x0005004F,
    pipeline_layout_resource_table = 0x00050050,
    adapter_properties_drm = 0x00050051,
    render_bundle_encoder_resource_table = 0x00050052,
    dawn_shader_source_spirv = 0x00050053,
    shared_buffer_memory_host_pointer_descriptor = 0x00050054,
    request_adapter_options_vulkan_uui_ds = 0x00050055,
    adapter_properties_vulkan_uui_ds = 0x00050056,
    vulkan_instance_descriptor = 0x00050057,
};

pub const SurfaceGetCurrentTextureStatus = enum(u32) {
    success_optimal = 0x00000001,
    success_suboptimal = 0x00000002,
    timeout = 0x00000003,
    outdated = 0x00000004,
    lost = 0x00000005,
    err = 0x00000006,
};

pub const TextureAspect = enum(u32) {
    undef = 0x00000000,
    all = 0x00000001,
    stencil_only = 0x00000002,
    depth_only = 0x00000003,
    plane0_only = 0x00050000,
    plane1_only = 0x00050001,
    plane2_only = 0x00050002,
};

pub const TextureDimension = enum(u32) {
    undef = 0x00000000,
    tdim_1d = 0x00000001,
    tdim_2d = 0x00000002,
    tdim_3d = 0x00000003,
};

pub const TextureFormat = enum(u32) {
    undef = 0x00000000,
    r8_unorm = 0x00000001,
    r8_snorm = 0x00000002,
    r8_uint = 0x00000003,
    r8_sint = 0x00000004,
    r16_unorm = 0x00000005,
    r16_snorm = 0x00000006,
    r16_uint = 0x00000007,
    r16_sint = 0x00000008,
    r16_float = 0x00000009,
    rg8_unorm = 0x0000000A,
    rg8_snorm = 0x0000000B,
    rg8_uint = 0x0000000C,
    rg8_sint = 0x0000000D,
    r32_float = 0x0000000E,
    r32_uint = 0x0000000F,
    r32_sint = 0x00000010,
    rg16_unorm = 0x00000011,
    rg16_snorm = 0x00000012,
    rg16_uint = 0x00000013,
    rg16_sint = 0x00000014,
    rg16_float = 0x00000015,
    rgba8_unorm = 0x00000016,
    rgba8_unorm_srgb = 0x00000017,
    rgba8_snorm = 0x00000018,
    rgba8_uint = 0x00000019,
    rgba8_sint = 0x0000001A,
    bgra8_unorm = 0x0000001B,
    bgra8_unorm_srgb = 0x0000001C,
    rgb10_a2_uint = 0x0000001D,
    rgb10_a2_unorm = 0x0000001E,
    rg11_b10_ufloat = 0x0000001F,
    rgb9_e5_ufloat = 0x00000020,
    rg32_float = 0x00000021,
    rg32_uint = 0x00000022,
    rg32_sint = 0x00000023,
    rgba16_unorm = 0x00000024,
    rgba16_snorm = 0x00000025,
    rgba16_uint = 0x00000026,
    rgba16_sint = 0x00000027,
    rgba16_float = 0x00000028,
    rgba32_float = 0x00000029,
    rgba32_uint = 0x0000002A,
    rgba32_sint = 0x0000002B,
    stencil8 = 0x0000002C,
    depth16_unorm = 0x0000002D,
    depth24_plus = 0x0000002E,
    depth24_plus_stencil8 = 0x0000002F,
    depth32_float = 0x00000030,
    depth32_float_stencil8 = 0x00000031,
    bc1_rgba_unorm = 0x00000032,
    bc1_rgba_unorm_srgb = 0x00000033,
    bc2_rgba_unorm = 0x00000034,
    bc2_rgba_unorm_srgb = 0x00000035,
    bc3_rgba_unorm = 0x00000036,
    bc3_rgba_unorm_srgb = 0x00000037,
    bc4_runorm = 0x00000038,
    bc4_rsnorm = 0x00000039,
    bc5_rg_unorm = 0x0000003A,
    bc5_rg_snorm = 0x0000003B,
    bc6_hrgb_ufloat = 0x0000003C,
    bc6_hrgb_float = 0x0000003D,
    bc7_rgba_unorm = 0x0000003E,
    bc7_rgba_unorm_srgb = 0x0000003F,
    etc2_rgb8_unorm = 0x00000040,
    etc2_rgb8_unorm_srgb = 0x00000041,
    etc2_rgb8_a1_unorm = 0x00000042,
    etc2_rgb8_a1_unorm_srgb = 0x00000043,
    etc2_rgba8_unorm = 0x00000044,
    etc2_rgba8_unorm_srgb = 0x00000045,
    eacr11_unorm = 0x00000046,
    eacr11_snorm = 0x00000047,
    eacrg11_unorm = 0x00000048,
    eacrg11_snorm = 0x00000049,
    astc4x4_unorm = 0x0000004A,
    astc4x4_unorm_srgb = 0x0000004B,
    astc5x4_unorm = 0x0000004C,
    astc5x4_unorm_srgb = 0x0000004D,
    astc5x5_unorm = 0x0000004E,
    astc5x5_unorm_srgb = 0x0000004F,
    astc6x5_unorm = 0x00000050,
    astc6x5_unorm_srgb = 0x00000051,
    astc6x6_unorm = 0x00000052,
    astc6x6_unorm_srgb = 0x00000053,
    astc8x5_unorm = 0x00000054,
    astc8x5_unorm_srgb = 0x00000055,
    astc8x6_unorm = 0x00000056,
    astc8x6_unorm_srgb = 0x00000057,
    astc8x8_unorm = 0x00000058,
    astc8x8_unorm_srgb = 0x00000059,
    astc10x5_unorm = 0x0000005A,
    astc10x5_unorm_srgb = 0x0000005B,
    astc10x6_unorm = 0x0000005C,
    astc10x6_unorm_srgb = 0x0000005D,
    astc10x8_unorm = 0x0000005E,
    astc10x8_unorm_srgb = 0x0000005F,
    astc10x10_unorm = 0x00000060,
    astc10x10_unorm_srgb = 0x00000061,
    astc12x10_unorm = 0x00000062,
    astc12x10_unorm_srgb = 0x00000063,
    astc12x12_unorm = 0x00000064,
    astc12x12_unorm_srgb = 0x00000065,
    r8_bg8_biplanar420_unorm = 0x00050000,
    r10_x6_bg10_x6_biplanar420_unorm = 0x00050001,
    r8_bg8_a8_triplanar420_unorm = 0x00050002,
    r8_bg8_biplanar422_unorm = 0x00050003,
    r8_bg8_biplanar444_unorm = 0x00050004,
    r10_x6_bg10_x6_biplanar422_unorm = 0x00050005,
    r10_x6_bg10_x6_biplanar444_unorm = 0x00050006,
    opaque_y_cb_cr_android = 0x00050007,
};

pub const TextureSampleType = enum(u32) {
    binding_not_used = 0x00000000,
    undef = 0x00000001,
    float = 0x00000002,
    unfilterable_float = 0x00000003,
    depth = 0x00000004,
    sint = 0x00000005,
    uint = 0x00000006,
};

pub const TextureViewDimension = enum(u32) {
    undef = 0x00000000,
    tvdim_1d = 0x00000001,
    tvdim_2d = 0x00000002,
    tvdim_2d_array = 0x00000003,
    tvdim_cube = 0x00000004,
    tvdim_cube_array = 0x00000005,
    tvdim_3d = 0x00000006,
};

pub const VertexFormat = enum(u32) {
    uint8 = 0x00000001,
    uint8x2 = 0x00000002,
    uint8x4 = 0x00000003,
    sint8 = 0x00000004,
    sint8x2 = 0x00000005,
    sint8x4 = 0x00000006,
    unorm8 = 0x00000007,
    unorm8x2 = 0x00000008,
    unorm8x4 = 0x00000009,
    snorm8 = 0x0000000A,
    snorm8x2 = 0x0000000B,
    snorm8x4 = 0x0000000C,
    uint16 = 0x0000000D,
    uint16x2 = 0x0000000E,
    uint16x4 = 0x0000000F,
    sint16 = 0x00000010,
    sint16x2 = 0x00000011,
    sint16x4 = 0x00000012,
    unorm16 = 0x00000013,
    unorm16x2 = 0x00000014,
    unorm16x4 = 0x00000015,
    snorm16 = 0x00000016,
    snorm16x2 = 0x00000017,
    snorm16x4 = 0x00000018,
    float16 = 0x00000019,
    float16x2 = 0x0000001A,
    float16x4 = 0x0000001B,
    float32 = 0x0000001C,
    float32x2 = 0x0000001D,
    float32x3 = 0x0000001E,
    float32x4 = 0x0000001F,
    uint32 = 0x00000020,
    uint32x2 = 0x00000021,
    uint32x3 = 0x00000022,
    uint32x4 = 0x00000023,
    sint32 = 0x00000024,
    sint32x2 = 0x00000025,
    sint32x3 = 0x00000026,
    sint32x4 = 0x00000027,
    unorm10_10_10_2 = 0x00000028,
    unorm8x4_bgra = 0x00000029,
    snorm10_10_10_2 = 0x0000002A,
};

pub const VertexStepMode = enum(u32) {
    undef = 0x00000000,
    vertex = 0x00000001,
    instance = 0x00000002,
};

pub const WaitStatus = enum(u32) {
    success = 0x00000001,
    timed_out = 0x00000002,
    err = 0x00000003,
};

pub const BufferUsage = packed struct(u64) {
    map_read: bool = false,
    map_write: bool = false,
    copy_src: bool = false,
    copy_dst: bool = false,
    index: bool = false,
    vertex: bool = false,
    uniform: bool = false,
    storage: bool = false,
    indirect: bool = false,
    query_resolve: bool = false,
    _padding: u54 = 0,
};

pub const ColorWriteMask = packed struct(u64) {
    red: bool = false,
    green: bool = false,
    blue: bool = false,
    alpha: bool = false,
    _padding: u60 = 0,

    pub const all = ColorWriteMask{ .red = true, .green = true, .blue = true, .alpha = true };
};

pub const MapMode = packed struct(u64) {
    read: bool = false,
    write: bool = false,
    _padding: u62 = 0,
};

pub const ShaderStage = packed struct(u64) {
    vertex: bool = false,
    fragment: bool = false,
    compute: bool = false,
    _padding: u61 = 0,
};

pub const TextureUsage = packed struct(u64) {
    copy_src: bool = false,
    copy_dst: bool = false,
    texture_binding: bool = false,
    storage_binding: bool = false,
    render_attachment: bool = false,
    transient_attachment: bool = false,
    storage_attachment: bool = false,
    _padding: u57 = 0,
};

pub const ChainedStruct = extern struct {
    next: ?*const ChainedStruct = null,
    struct_type: SType,
};

pub const SurfaceSourceMetalLayer = extern struct {
    chain: ChainedStruct,
    layer: *anyopaque,
};

pub const SurfaceSourceWaylandSurface = extern struct {
    chain: ChainedStruct,
    display: *anyopaque,
    surface: *anyopaque,
};

pub const SurfaceSourceWindowsHWND = extern struct {
    chain: ChainedStruct,
    hinstance: *anyopaque,
    hwnd: *anyopaque,
};

pub const SurfaceSourceXlibWindow = extern struct {
    chain: ChainedStruct,
    display: *anyopaque,
    window: u64,
};

pub const AdapterInfo = extern struct {
    next_in_chain: ?*ChainedStruct = null,
    vendor: StringView = .empty,
    architecture: StringView = .empty,
    device: StringView = .empty,
    description: StringView = .empty,
    backend_type: BackendType = .undef,
    adapter_type: AdapterType = .unknown,
    vendor_id: u32 = 0,
    device_id: u32 = 0,
    subgroup_min_size: u32 = 0,
    subgroup_max_size: u32 = 0,

    pub fn freeMembers(info: AdapterInfo) void {
        wgpuAdapterInfoFreeMembers(info);
    }
    extern fn wgpuAdapterInfoFreeMembers(info: AdapterInfo) void;
};

pub const BindGroupEntry = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    binding: u32,
    buffer: ?Buffer = null,
    offset: u64 = 0,
    size: u64 = whole_size,
    sampler: ?Sampler = null,
    texture_view: ?TextureView = null,
};

pub const BindGroupDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    layout: BindGroupLayout,
    entry_count: usize,
    entries: ?[*]const BindGroupEntry,
};

pub const BufferBindingLayout = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    binding_type: BufferBindingType = .uniform,
    has_dynamic_offset: U32Bool = .false,
    min_binding_size: u64 = 0,
};

pub const SamplerBindingLayout = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    binding_type: SamplerBindingType = .filtering,
};

pub const TextureBindingLayout = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    sample_type: TextureSampleType = .float,
    view_dimension: TextureViewDimension = .tvdim_2d,
    multisampled: U32Bool = .false,
};

pub const StorageTextureBindingLayout = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    access: StorageTextureAccess = .write_only,
    format: TextureFormat,
    view_dimension: TextureViewDimension = .tvdim_2d,
};

pub const BindGroupLayoutEntry = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    binding: u32,
    visibility: ShaderStage,
    binding_array_size: u32 = 0,
    buffer: BufferBindingLayout = .{ .binding_type = .binding_not_used },
    sampler: SamplerBindingLayout = .{ .binding_type = .binding_not_used },
    texture: TextureBindingLayout = .{ .sample_type = .binding_not_used },
    storage_texture: StorageTextureBindingLayout = .{ .access = .binding_not_used, .format = .undef },
};

pub const BindGroupLayoutDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    entry_count: usize,
    entries: ?[*]const BindGroupLayoutEntry,
};

pub const BufferDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    usage: BufferUsage,
    size: u64,
    mapped_at_creation: U32Bool = .false,
};

pub const CommandEncoderDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
};

pub const ConstantEntry = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    key: StringView,
    value: f64,
};

pub const ComputeState = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    module: ShaderModule,
    entry_point: StringView = .empty,
    constant_count: usize = 0,
    constants: ?[*]const ConstantEntry = null,
};

pub const ComputePipelineDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    layout: ?PipelineLayout = null,
    compute: ComputeState,
};

pub const PipelineLayoutDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    bind_group_layout_count: usize,
    bind_group_layouts: ?[*]const BindGroupLayout,
    immediate_size: u32 = 0,
};

pub const QuerySetDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    query_type: QueryType,
    count: u32,
};

pub const RenderBundleEncoderDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    color_formats_count: usize,
    color_formats: ?[*]const TextureFormat,
    depth_stencil_format: TextureFormat,
    sample_count: u32,
    depth_read_only: U32Bool = .false,
    stencil_read_only: U32Bool = .false,
};

pub const VertexAttribute = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    format: VertexFormat,
    offset: u64,
    shader_location: u32,
};

pub const VertexBufferLayout = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    step_mode: VertexStepMode = .vertex,
    array_stride: u64,
    attribute_count: usize,
    attributes: [*]const VertexAttribute,
};

pub const VertexState = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    module: ShaderModule,
    entry_point: StringView = .empty,
    constant_count: usize = 0,
    constants: ?[*]const ConstantEntry = null,
    buffer_count: usize = 0,
    buffers: ?[*]const VertexBufferLayout = null,
};

pub const BlendComponent = extern struct {
    operation: BlendOperation = .add,
    src_factor: BlendFactor = .one,
    dst_factor: BlendFactor = .zero,
};

pub const BlendState = extern struct {
    color: BlendComponent,
    alpha: BlendComponent,
};

pub const ColorTargetState = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    format: TextureFormat,
    blend: ?*const BlendState = null,
    write_mask: ColorWriteMask = ColorWriteMask.all,
};

pub const FragmentState = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    module: ShaderModule,
    entry_point: StringView = .empty,
    constant_count: usize = 0,
    constants: ?[*]const ConstantEntry = null,
    target_count: usize = 0,
    targets: ?[*]const ColorTargetState = null,
};

pub const PrimitiveState = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    topology: PrimitiveTopology = .triangle_list,
    strip_index_format: IndexFormat = .undef,
    front_face: FrontFace = .ccw,
    cull_mode: CullMode = .none,
    unclipped_depth: U32Bool = .false,
};

pub const StencilFaceState = extern struct {
    compare: CompareFunction = .always,
    fail_op: StencilOperation = .keep,
    depth_fail_op: StencilOperation = .keep,
    pass_op: StencilOperation = .keep,
};

pub const DepthStencilState = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    format: TextureFormat,
    depth_write_enabled: OptionalBool = .undef,
    depth_compare: CompareFunction = .always,
    stencil_front: StencilFaceState = .{},
    stencil_back: StencilFaceState = .{},
    stencil_read_mask: u32 = 0xffff_ffff,
    stencil_write_mask: u32 = 0xffff_ffff,
    depth_bias: i32 = 0,
    depth_bias_slope_scale: f32 = 0.0,
    depth_bias_clamp: f32 = 0.0,
};

pub const MultisampleState = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    count: u32 = 1,
    mask: u32 = 0xffff_ffff,
    alpha_to_coverage_enabled: U32Bool = .false,
};

pub const RenderPipelineDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    layout: ?PipelineLayout = null,
    vertex: VertexState,
    primitive: PrimitiveState = .{},
    depth_stencil: ?*const DepthStencilState = null,
    multisample: MultisampleState = .{},
    fragment: ?*const FragmentState = null,
};

pub const SamplerDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    address_mode_u: AddressMode = .clamp_to_edge,
    address_mode_v: AddressMode = .clamp_to_edge,
    address_mode_w: AddressMode = .clamp_to_edge,
    mag_filter: FilterMode = .nearest,
    min_filter: FilterMode = .nearest,
    mipmap_filter: MipmapFilterMode = .nearest,
    lod_min_clamp: f32 = 0.0,
    lod_max_clamp: f32 = 32.0,
    compare: CompareFunction = .undef,
    max_anisotropy: u16 = 1,
};

pub const ShaderModuleDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
};

pub const ShaderSourceWGSL = extern struct {
    chain: ChainedStruct,
    code: StringView,
};

pub const SurfaceConfiguration = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    device: Device,
    format: TextureFormat,
    usage: TextureUsage,
    width: u32,
    height: u32,
    view_format_count: usize = 0,
    view_formats: ?[*]const TextureFormat = null,
    alpha_mode: CompositeAlphaMode = .auto,
    present_mode: PresentMode = .fifo,
};

pub const SurfaceTexture = extern struct {
    next_in_chain: ?*ChainedStruct = null,
    texture: ?Texture = null,
    status: SurfaceGetCurrentTextureStatus = .err,
};

pub const Extent2D = extern struct {
    width: u32,
    height: u32 = 1,
};

pub const Extent3D = extern struct {
    width: u32,
    height: u32 = 1,
    depth_or_array_layers: u32 = 1,
};

pub const TextureDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    usage: TextureUsage,
    dimension: TextureDimension = .tdim_2d,
    size: Extent3D,
    format: TextureFormat,
    mip_level_count: u32 = 1,
    sample_count: u32 = 1,
    view_format_count: usize = 0,
    view_formats: ?[*]const TextureFormat = null,
};

pub const Limits = extern struct {
    const u32_undefined: u32 = 0xFFFFFFFF;
    const u64_undefined: u64 = 0xFFFFFFFFFFFFFFFF;

    next_in_chain: ?*ChainedStruct = null,
    max_texture_dimension_1d: u32 = u32_undefined,
    max_texture_dimension_2d: u32 = u32_undefined,
    max_texture_dimension_3d: u32 = u32_undefined,
    max_texture_array_layers: u32 = u32_undefined,
    max_bind_groups: u32 = u32_undefined,
    max_bind_groups_plus_vertex_buffers: u32 = u32_undefined,
    max_bindings_per_bind_group: u32 = u32_undefined,
    max_dynamic_uniform_buffers_per_pipeline_layout: u32 = u32_undefined,
    max_dynamic_storage_buffers_per_pipeline_layout: u32 = u32_undefined,
    max_sampled_textures_per_shader_stage: u32 = u32_undefined,
    max_samplers_per_shader_stage: u32 = u32_undefined,
    max_storage_buffers_per_shader_stage: u32 = u32_undefined,
    max_storage_textures_per_shader_stage: u32 = u32_undefined,
    max_uniform_buffers_per_shader_stage: u32 = u32_undefined,
    max_uniform_buffer_binding_size: u64 = u64_undefined,
    max_storage_buffer_binding_size: u64 = u64_undefined,
    min_uniform_buffer_offset_alignment: u32 = u32_undefined,
    min_storage_buffer_offset_alignment: u32 = u32_undefined,
    max_vertex_buffers: u32 = u32_undefined,
    max_buffer_size: u64 = u64_undefined,
    max_vertex_attributes: u32 = u32_undefined,
    max_vertex_buffer_array_stride: u32 = u32_undefined,
    max_inter_stage_shader_variables: u32 = u32_undefined,
    max_color_attachments: u32 = u32_undefined,
    max_color_attachment_bytes_per_sample: u32 = u32_undefined,
    max_compute_workgroup_storage_size: u32 = u32_undefined,
    max_compute_invocations_per_workgroup: u32 = u32_undefined,
    max_compute_workgroup_size_x: u32 = u32_undefined,
    max_compute_workgroup_size_y: u32 = u32_undefined,
    max_compute_workgroup_size_z: u32 = u32_undefined,
    max_compute_workgroups_per_dimension: u32 = u32_undefined,
    max_immediate_size: u32 = u32_undefined,
};

pub const QueueDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
};

pub const DawnTogglesDescriptor = extern struct {
    chain: ChainedStruct,
    enabled_toggles_count: usize = 0,
    enabled_toggles: ?[*]const [*:0]const u8 = null,
    disabled_toggles_count: usize = 0,
    disabled_toggles: ?[*]const [*:0]const u8 = null,
};

pub const DeviceLostCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?DeviceLostCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const UncapturedErrorCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    callback: ?UncapturedErrorCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const LoggingCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    callback: ?LoggingCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const RequestAdapterCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?RequestAdapterCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const RequestDeviceCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?RequestDeviceCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const BufferMapCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?BufferMapCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const QueueWorkDoneCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?QueueWorkDoneCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const CreateComputePipelineAsyncCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?CreateComputePipelineAsyncCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const CreateRenderPipelineAsyncCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?CreateRenderPipelineAsyncCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const CompilationInfoCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?CompilationInfoCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const PopErrorScopeCallbackInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    mode: CallbackMode = .allow_spontaneous,
    callback: ?PopErrorScopeCallback = null,
    userdata1: ?*anyopaque = null,
    userdata2: ?*anyopaque = null,
};

pub const DeviceDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    required_features_count: usize = 0,
    required_features: ?[*]const FeatureName = null,
    required_limits: ?*const Limits = null,
    default_queue: QueueDescriptor = .{},
    device_lost_callback_info: DeviceLostCallbackInfo = .{},
    uncaptured_error_callback_info: UncapturedErrorCallbackInfo = .{},
};

pub const SurfaceDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
};

pub const RequestAdapterOptions = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    feature_level: FeatureLevel = .core,
    power_preference: PowerPreference = .undef,
    force_fallback_adapter: U32Bool = .false,
    backend_type: BackendType = .undef,
    compatible_surface: ?Surface = null,
};

pub const PassTimestampWrites = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    query_set: QuerySet,
    beginning_of_pass_write_index: u32 = query_set_index_undefined,
    end_of_pass_write_index: u32 = query_set_index_undefined,
};

pub const ComputePassDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    timestamp_writes: ?*const PassTimestampWrites = null,
};

pub const Color = extern struct {
    r: f64,
    g: f64,
    b: f64,
    a: f64,
};

pub const RenderPassColorAttachment = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    view: ?TextureView,
    depth_slice: u32 = depth_slice_undefined,
    resolve_target: ?TextureView = null,
    load_op: LoadOp,
    store_op: StoreOp,
    clear_value: Color = .{ .r = 0.0, .g = 0.0, .b = 0.0, .a = 0.0 },
};

pub const RenderPassDepthStencilAttachment = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    view: TextureView,
    depth_load_op: LoadOp = .undef,
    depth_store_op: StoreOp = .undef,
    depth_clear_value: f32 = 0.0,
    depth_read_only: U32Bool = .false,
    stencil_load_op: LoadOp = .undef,
    stencil_store_op: StoreOp = .undef,
    stencil_clear_value: u32 = 0,
    stencil_read_only: U32Bool = .false,
};

pub const RenderPassDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    color_attachment_count: usize,
    color_attachments: ?[*]const RenderPassColorAttachment,
    depth_stencil_attachment: ?*const RenderPassDepthStencilAttachment = null,
    occlusion_query_set: ?QuerySet = null,
    timestamp_writes: ?*const PassTimestampWrites = null,
};

pub const TexelCopyBufferLayout = extern struct {
    offset: u64 = 0,
    bytes_per_row: u32 = copy_stride_undefined,
    rows_per_image: u32 = copy_stride_undefined,
};

pub const Origin2D = extern struct {
    x: u32 = 0,
    y: u32 = 0,
};

pub const Origin3D = extern struct {
    x: u32 = 0,
    y: u32 = 0,
    z: u32 = 0,
};

pub const TexelCopyBufferInfo = extern struct {
    layout: TexelCopyBufferLayout,
    buffer: Buffer,
};

pub const TexelCopyTextureInfo = extern struct {
    texture: Texture,
    mip_level: u32 = 0,
    origin: Origin3D = .{},
    aspect: TextureAspect = .all,
};

pub const CommandBufferDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
};

pub const TextureViewDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
    format: TextureFormat = .undef,
    dimension: TextureViewDimension = .undef,
    base_mip_level: u32 = 0,
    mip_level_count: u32 = mip_level_count_undefined,
    base_array_layer: u32 = 0,
    array_layer_count: u32 = array_layer_count_undefined,
    aspect: TextureAspect = .all,
    usage: TextureUsage = .{},
};

pub const CompilationMessage = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    message: StringView = .empty,
    message_type: CompilationMessageType,
    line_num: u64,
    line_pos: u64,
    offset: u64,
    length: u64,
};

pub const CompilationInfo = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    message_count: usize,
    messages: ?[*]const CompilationMessage,
};

pub const RenderBundleDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    label: StringView = .empty,
};

pub const InstanceLimits = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    timed_wait_any_max_count: usize = 0,
};

pub const InstanceDescriptor = extern struct {
    next_in_chain: ?*const ChainedStruct = null,
    required_feature_count: usize = 0,
    required_features: ?[*]const InstanceFeatureName = null,
    required_limits: ?*const InstanceLimits = null,
};

pub const CreateComputePipelineAsyncCallback = *const fn (
    status: CreatePipelineAsyncStatus,
    pipeline: ?ComputePipeline,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const CreateRenderPipelineAsyncCallback = *const fn (
    status: CreatePipelineAsyncStatus,
    pipeline: ?RenderPipeline,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const UncapturedErrorCallback = *const fn (
    device: ?*const Device,
    err_type: ErrorType,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const PopErrorScopeCallback = *const fn (
    status: PopErrorScopeStatus,
    err_type: ErrorType,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const LoggingCallback = *const fn (
    log_type: LoggingType,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const DeviceLostCallback = *const fn (
    device: ?*const Device,
    reason: DeviceLostReason,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const RequestAdapterCallback = *const fn (
    status: RequestAdapterStatus,
    adapter: ?Adapter,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const RequestDeviceCallback = *const fn (
    status: RequestDeviceStatus,
    device: ?Device,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const BufferMapCallback = *const fn (
    status: MapAsyncStatus,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const QueueWorkDoneCallback = *const fn (
    status: QueueWorkDoneStatus,
    message: StringView,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const CompilationInfoCallback = *const fn (
    status: CompilationInfoRequestStatus,
    info: *const CompilationInfo,
    userdata1: ?*anyopaque,
    userdata2: ?*anyopaque,
) callconv(.c) void;

pub const SharedTextureMemory = *opaque {
    pub fn addRef(memory: SharedTextureMemory) void {
        wgpuSharedTextureMemoryAddRef(memory);
    }
    extern fn wgpuSharedTextureMemoryAddRef(memory: SharedTextureMemory) void;

    pub fn release(memory: SharedTextureMemory) void {
        wgpuSharedTextureMemoryRelease(memory);
    }
    extern fn wgpuSharedTextureMemoryRelease(memory: SharedTextureMemory) void;
};

pub const SharedFence = *opaque {
    pub fn addRef(fence: SharedFence) void {
        wgpuSharedFenceAddRef(fence);
    }
    extern fn wgpuSharedFenceAddRef(fence: SharedFence) void;

    pub fn release(fence: SharedFence) void {
        wgpuSharedFenceRelease(fence);
    }
    extern fn wgpuSharedFenceRelease(fence: SharedFence) void;
};

pub const Adapter = *opaque {
    pub fn createDevice(adapter: Adapter, descriptor: DeviceDescriptor) Device {
        return wgpuAdapterCreateDevice(adapter, &descriptor);
    }
    extern fn wgpuAdapterCreateDevice(adapter: Adapter, descriptor: *const DeviceDescriptor) Device;

    pub fn getLimits(adapter: Adapter, limits: *Limits) Status {
        return wgpuAdapterGetLimits(adapter, limits);
    }
    extern fn wgpuAdapterGetLimits(adapter: Adapter, limits: *Limits) Status;

    pub fn getInfo(adapter: Adapter, info: *AdapterInfo) Status {
        return wgpuAdapterGetInfo(adapter, info);
    }
    extern fn wgpuAdapterGetInfo(adapter: Adapter, info: *AdapterInfo) Status;

    pub fn hasFeature(adapter: Adapter, feature: FeatureName) bool {
        return wgpuAdapterHasFeature(adapter, feature) != 0;
    }
    extern fn wgpuAdapterHasFeature(adapter: Adapter, feature: FeatureName) u32;

    pub fn requestDevice(
        adapter: Adapter,
        descriptor: DeviceDescriptor,
        callback_info: RequestDeviceCallbackInfo,
    ) Future {
        return wgpuAdapterRequestDevice(adapter, &descriptor, callback_info);
    }
    extern fn wgpuAdapterRequestDevice(
        adapter: Adapter,
        descriptor: *const DeviceDescriptor,
        callback_info: RequestDeviceCallbackInfo,
    ) Future;

    pub fn addRef(adapter: Adapter) void {
        wgpuAdapterAddRef(adapter);
    }
    extern fn wgpuAdapterAddRef(adapter: Adapter) void;

    pub fn reference(adapter: Adapter) void {
        wgpuAdapterAddRef(adapter);
    }

    pub fn release(adapter: Adapter) void {
        wgpuAdapterRelease(adapter);
    }
    extern fn wgpuAdapterRelease(adapter: Adapter) void;
};

pub const BindGroup = *opaque {
    pub fn setLabel(bind_group: BindGroup, label: StringView) void {
        wgpuBindGroupSetLabel(bind_group, label);
    }
    extern fn wgpuBindGroupSetLabel(bind_group: BindGroup, label: StringView) void;

    pub fn addRef(bind_group: BindGroup) void {
        wgpuBindGroupAddRef(bind_group);
    }
    extern fn wgpuBindGroupAddRef(bind_group: BindGroup) void;

    pub fn reference(bind_group: BindGroup) void {
        wgpuBindGroupAddRef(bind_group);
    }

    pub fn release(bind_group: BindGroup) void {
        wgpuBindGroupRelease(bind_group);
    }
    extern fn wgpuBindGroupRelease(bind_group: BindGroup) void;
};

pub const BindGroupLayout = *opaque {
    pub fn setLabel(bind_group_layout: BindGroupLayout, label: StringView) void {
        wgpuBindGroupLayoutSetLabel(bind_group_layout, label);
    }
    extern fn wgpuBindGroupLayoutSetLabel(bind_group_layout: BindGroupLayout, label: StringView) void;

    pub fn addRef(bind_group_layout: BindGroupLayout) void {
        wgpuBindGroupLayoutAddRef(bind_group_layout);
    }
    extern fn wgpuBindGroupLayoutAddRef(bind_group_layout: BindGroupLayout) void;

    pub fn reference(bind_group_layout: BindGroupLayout) void {
        wgpuBindGroupLayoutAddRef(bind_group_layout);
    }

    pub fn release(bind_group_layout: BindGroupLayout) void {
        wgpuBindGroupLayoutRelease(bind_group_layout);
    }
    extern fn wgpuBindGroupLayoutRelease(bind_group_layout: BindGroupLayout) void;
};

pub const Buffer = *opaque {
    pub fn destroy(buffer: Buffer) void {
        wgpuBufferDestroy(buffer);
    }
    extern fn wgpuBufferDestroy(buffer: Buffer) void;

    pub fn getConstMappedRange(buffer: Buffer, comptime T: type, offset: usize, len: usize) ?[]const T {
        if (len == 0) return null;
        const ptr = wgpuBufferGetConstMappedRange(buffer, offset, @sizeOf(T) * len);
        if (ptr == null) return null;
        return @as([*]const T, @ptrCast(@alignCast(ptr)))[0..len];
    }
    extern fn wgpuBufferGetConstMappedRange(buffer: Buffer, offset: usize, size: usize) ?*const anyopaque;

    pub fn getMappedRange(buffer: Buffer, comptime T: type, offset: usize, len: usize) ?[]T {
        if (len == 0) return null;
        const ptr = wgpuBufferGetMappedRange(buffer, offset, @sizeOf(T) * len);
        if (ptr == null) return null;
        return @as([*]T, @ptrCast(@alignCast(ptr)))[0..len];
    }
    extern fn wgpuBufferGetMappedRange(buffer: Buffer, offset: usize, size: usize) ?*anyopaque;

    pub fn getMapState(buffer: Buffer) BufferMapState {
        return wgpuBufferGetMapState(buffer);
    }
    extern fn wgpuBufferGetMapState(buffer: Buffer) BufferMapState;

    pub fn getSize(buffer: Buffer) usize {
        return @intCast(wgpuBufferGetSize(buffer));
    }
    extern fn wgpuBufferGetSize(buffer: Buffer) u64;

    pub fn getUsage(buffer: Buffer) BufferUsage {
        return wgpuBufferGetUsage(buffer);
    }
    extern fn wgpuBufferGetUsage(buffer: Buffer) BufferUsage;

    pub fn mapAsync(
        buffer: Buffer,
        mode: MapMode,
        offset: usize,
        size: usize,
        callback_info: BufferMapCallbackInfo,
    ) Future {
        return wgpuBufferMapAsync(buffer, mode, offset, size, callback_info);
    }
    extern fn wgpuBufferMapAsync(
        buffer: Buffer,
        mode: MapMode,
        offset: usize,
        size: usize,
        callback_info: BufferMapCallbackInfo,
    ) Future;

    pub fn setLabel(buffer: Buffer, label: StringView) void {
        wgpuBufferSetLabel(buffer, label);
    }
    extern fn wgpuBufferSetLabel(buffer: Buffer, label: StringView) void;

    pub fn unmap(buffer: Buffer) void {
        wgpuBufferUnmap(buffer);
    }
    extern fn wgpuBufferUnmap(buffer: Buffer) void;

    pub fn addRef(buffer: Buffer) void {
        wgpuBufferAddRef(buffer);
    }
    extern fn wgpuBufferAddRef(buffer: Buffer) void;

    pub fn reference(buffer: Buffer) void {
        wgpuBufferAddRef(buffer);
    }

    pub fn release(buffer: Buffer) void {
        wgpuBufferRelease(buffer);
    }
    extern fn wgpuBufferRelease(buffer: Buffer) void;
};

pub const CommandBuffer = *opaque {
    pub fn setLabel(command_buffer: CommandBuffer, label: StringView) void {
        wgpuCommandBufferSetLabel(command_buffer, label);
    }
    extern fn wgpuCommandBufferSetLabel(command_buffer: CommandBuffer, label: StringView) void;

    pub fn addRef(command_buffer: CommandBuffer) void {
        wgpuCommandBufferAddRef(command_buffer);
    }
    extern fn wgpuCommandBufferAddRef(command_buffer: CommandBuffer) void;

    pub fn reference(command_buffer: CommandBuffer) void {
        wgpuCommandBufferAddRef(command_buffer);
    }

    pub fn release(command_buffer: CommandBuffer) void {
        wgpuCommandBufferRelease(command_buffer);
    }
    extern fn wgpuCommandBufferRelease(command_buffer: CommandBuffer) void;
};

pub const CommandEncoder = *opaque {
    pub fn beginComputePass(
        command_encoder: CommandEncoder,
        descriptor: ?ComputePassDescriptor,
    ) ComputePassEncoder {
        return wgpuCommandEncoderBeginComputePass(command_encoder, if (descriptor) |d| &d else null);
    }
    extern fn wgpuCommandEncoderBeginComputePass(
        command_encoder: CommandEncoder,
        descriptor: ?*const ComputePassDescriptor,
    ) ComputePassEncoder;

    pub fn beginRenderPass(
        command_encoder: CommandEncoder,
        descriptor: RenderPassDescriptor,
    ) RenderPassEncoder {
        return wgpuCommandEncoderBeginRenderPass(command_encoder, &descriptor);
    }
    extern fn wgpuCommandEncoderBeginRenderPass(
        command_encoder: CommandEncoder,
        descriptor: *const RenderPassDescriptor,
    ) RenderPassEncoder;

    pub fn clearBuffer(command_encoder: CommandEncoder, buffer: Buffer, offset: u64, size: u64) void {
        wgpuCommandEncoderClearBuffer(command_encoder, buffer, offset, size);
    }
    extern fn wgpuCommandEncoderClearBuffer(
        command_encoder: CommandEncoder,
        buffer: Buffer,
        offset: u64,
        size: u64,
    ) void;

    pub fn copyBufferToBuffer(
        command_encoder: CommandEncoder,
        source: Buffer,
        source_offset: u64,
        destination: Buffer,
        destination_offset: u64,
        size: u64,
    ) void {
        wgpuCommandEncoderCopyBufferToBuffer(
            command_encoder,
            source,
            source_offset,
            destination,
            destination_offset,
            size,
        );
    }
    extern fn wgpuCommandEncoderCopyBufferToBuffer(
        command_encoder: CommandEncoder,
        source: Buffer,
        source_offset: u64,
        destination: Buffer,
        destination_offset: u64,
        size: u64,
    ) void;

    pub fn copyBufferToTexture(
        command_encoder: CommandEncoder,
        source: TexelCopyBufferInfo,
        destination: TexelCopyTextureInfo,
        copy_size: Extent3D,
    ) void {
        wgpuCommandEncoderCopyBufferToTexture(command_encoder, &source, &destination, &copy_size);
    }
    extern fn wgpuCommandEncoderCopyBufferToTexture(
        command_encoder: CommandEncoder,
        source: *const TexelCopyBufferInfo,
        destination: *const TexelCopyTextureInfo,
        copy_size: *const Extent3D,
    ) void;

    pub fn copyTextureToBuffer(
        command_encoder: CommandEncoder,
        source: TexelCopyTextureInfo,
        destination: TexelCopyBufferInfo,
        copy_size: Extent3D,
    ) void {
        wgpuCommandEncoderCopyTextureToBuffer(command_encoder, &source, &destination, &copy_size);
    }
    extern fn wgpuCommandEncoderCopyTextureToBuffer(
        command_encoder: CommandEncoder,
        source: *const TexelCopyTextureInfo,
        destination: *const TexelCopyBufferInfo,
        copy_size: *const Extent3D,
    ) void;

    pub fn copyTextureToTexture(
        command_encoder: CommandEncoder,
        source: TexelCopyTextureInfo,
        destination: TexelCopyTextureInfo,
        copy_size: Extent3D,
    ) void {
        wgpuCommandEncoderCopyTextureToTexture(command_encoder, &source, &destination, &copy_size);
    }
    extern fn wgpuCommandEncoderCopyTextureToTexture(
        command_encoder: CommandEncoder,
        source: *const TexelCopyTextureInfo,
        destination: *const TexelCopyTextureInfo,
        copy_size: *const Extent3D,
    ) void;

    pub fn finish(command_encoder: CommandEncoder, descriptor: ?CommandBufferDescriptor) CommandBuffer {
        return wgpuCommandEncoderFinish(command_encoder, if (descriptor) |d| &d else null);
    }
    extern fn wgpuCommandEncoderFinish(
        command_encoder: CommandEncoder,
        descriptor: ?*const CommandBufferDescriptor,
    ) CommandBuffer;

    pub fn injectValidationError(command_encoder: CommandEncoder, message: StringView) void {
        wgpuCommandEncoderInjectValidationError(command_encoder, message);
    }
    extern fn wgpuCommandEncoderInjectValidationError(command_encoder: CommandEncoder, message: StringView) void;

    pub fn insertDebugMarker(command_encoder: CommandEncoder, marker_label: StringView) void {
        wgpuCommandEncoderInsertDebugMarker(command_encoder, marker_label);
    }
    extern fn wgpuCommandEncoderInsertDebugMarker(command_encoder: CommandEncoder, marker_label: StringView) void;

    pub fn popDebugGroup(command_encoder: CommandEncoder) void {
        wgpuCommandEncoderPopDebugGroup(command_encoder);
    }
    extern fn wgpuCommandEncoderPopDebugGroup(command_encoder: CommandEncoder) void;

    pub fn pushDebugGroup(command_encoder: CommandEncoder, group_label: StringView) void {
        wgpuCommandEncoderPushDebugGroup(command_encoder, group_label);
    }
    extern fn wgpuCommandEncoderPushDebugGroup(command_encoder: CommandEncoder, group_label: StringView) void;

    pub fn resolveQuerySet(
        command_encoder: CommandEncoder,
        query_set: QuerySet,
        first_query: u32,
        query_count: u32,
        destination: Buffer,
        destination_offset: u64,
    ) void {
        wgpuCommandEncoderResolveQuerySet(
            command_encoder,
            query_set,
            first_query,
            query_count,
            destination,
            destination_offset,
        );
    }
    extern fn wgpuCommandEncoderResolveQuerySet(
        command_encoder: CommandEncoder,
        query_set: QuerySet,
        first_query: u32,
        query_count: u32,
        destination: Buffer,
        destination_offset: u64,
    ) void;

    pub fn setLabel(command_encoder: CommandEncoder, label: StringView) void {
        wgpuCommandEncoderSetLabel(command_encoder, label);
    }
    extern fn wgpuCommandEncoderSetLabel(command_encoder: CommandEncoder, label: StringView) void;

    pub fn writeBuffer(
        command_encoder: CommandEncoder,
        buffer: Buffer,
        buffer_offset: u64,
        comptime T: type,
        data: []const T,
    ) void {
        wgpuCommandEncoderWriteBuffer(
            command_encoder,
            buffer,
            buffer_offset,
            @as(*const anyopaque, @ptrCast(data.ptr)),
            data.len * @sizeOf(T),
        );
    }
    extern fn wgpuCommandEncoderWriteBuffer(
        command_encoder: CommandEncoder,
        buffer: Buffer,
        buffer_offset: u64,
        data: *const anyopaque,
        size: usize,
    ) void;

    pub fn writeTimestamp(command_encoder: CommandEncoder, query_set: QuerySet, query_index: u32) void {
        wgpuCommandEncoderWriteTimestamp(command_encoder, query_set, query_index);
    }
    extern fn wgpuCommandEncoderWriteTimestamp(
        command_encoder: CommandEncoder,
        query_set: QuerySet,
        query_index: u32,
    ) void;

    pub fn addRef(command_encoder: CommandEncoder) void {
        wgpuCommandEncoderAddRef(command_encoder);
    }
    extern fn wgpuCommandEncoderAddRef(command_encoder: CommandEncoder) void;

    pub fn reference(command_encoder: CommandEncoder) void {
        wgpuCommandEncoderAddRef(command_encoder);
    }

    pub fn release(command_encoder: CommandEncoder) void {
        wgpuCommandEncoderRelease(command_encoder);
    }
    extern fn wgpuCommandEncoderRelease(command_encoder: CommandEncoder) void;
};

pub const ComputePassEncoder = *opaque {
    pub fn dispatchWorkgroups(
        compute_pass_encoder: ComputePassEncoder,
        workgroup_count_x: u32,
        workgroup_count_y: u32,
        workgroup_count_z: u32,
    ) void {
        wgpuComputePassEncoderDispatchWorkgroups(
            compute_pass_encoder,
            workgroup_count_x,
            workgroup_count_y,
            workgroup_count_z,
        );
    }
    extern fn wgpuComputePassEncoderDispatchWorkgroups(
        compute_pass_encoder: ComputePassEncoder,
        workgroup_count_x: u32,
        workgroup_count_y: u32,
        workgroup_count_z: u32,
    ) void;

    pub fn dispatchWorkgroupsIndirect(
        compute_pass_encoder: ComputePassEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void {
        wgpuComputePassEncoderDispatchWorkgroupsIndirect(compute_pass_encoder, indirect_buffer, indirect_offset);
    }
    extern fn wgpuComputePassEncoderDispatchWorkgroupsIndirect(
        compute_pass_encoder: ComputePassEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void;

    pub fn end(compute_pass_encoder: ComputePassEncoder) void {
        wgpuComputePassEncoderEnd(compute_pass_encoder);
    }
    extern fn wgpuComputePassEncoderEnd(compute_pass_encoder: ComputePassEncoder) void;

    pub fn insertDebugMarker(compute_pass_encoder: ComputePassEncoder, marker_label: StringView) void {
        wgpuComputePassEncoderInsertDebugMarker(compute_pass_encoder, marker_label);
    }
    extern fn wgpuComputePassEncoderInsertDebugMarker(
        compute_pass_encoder: ComputePassEncoder,
        marker_label: StringView,
    ) void;

    pub fn popDebugGroup(compute_pass_encoder: ComputePassEncoder) void {
        wgpuComputePassEncoderPopDebugGroup(compute_pass_encoder);
    }
    extern fn wgpuComputePassEncoderPopDebugGroup(compute_pass_encoder: ComputePassEncoder) void;

    pub fn pushDebugGroup(compute_pass_encoder: ComputePassEncoder, group_label: StringView) void {
        wgpuComputePassEncoderPushDebugGroup(compute_pass_encoder, group_label);
    }
    extern fn wgpuComputePassEncoderPushDebugGroup(
        compute_pass_encoder: ComputePassEncoder,
        group_label: StringView,
    ) void;

    pub fn setBindGroup(
        compute_pass_encoder: ComputePassEncoder,
        group_index: u32,
        bind_group: ?BindGroup,
        dynamic_offsets: ?[]const u32,
    ) void {
        wgpuComputePassEncoderSetBindGroup(
            compute_pass_encoder,
            group_index,
            bind_group,
            if (dynamic_offsets) |dynoff| dynoff.len else 0,
            if (dynamic_offsets) |dynoff| dynoff.ptr else null,
        );
    }
    extern fn wgpuComputePassEncoderSetBindGroup(
        compute_pass_encoder: ComputePassEncoder,
        group_index: u32,
        bind_group: ?BindGroup,
        dynamic_offset_count: usize,
        dynamic_offsets: ?[*]const u32,
    ) void;

    pub fn setLabel(compute_pass_encoder: ComputePassEncoder, label: StringView) void {
        wgpuComputePassEncoderSetLabel(compute_pass_encoder, label);
    }
    extern fn wgpuComputePassEncoderSetLabel(compute_pass_encoder: ComputePassEncoder, label: StringView) void;

    pub fn setPipeline(compute_pass_encoder: ComputePassEncoder, pipeline: ComputePipeline) void {
        wgpuComputePassEncoderSetPipeline(compute_pass_encoder, pipeline);
    }
    extern fn wgpuComputePassEncoderSetPipeline(
        compute_pass_encoder: ComputePassEncoder,
        pipeline: ComputePipeline,
    ) void;

    pub fn writeTimestamp(
        compute_pass_encoder: ComputePassEncoder,
        query_set: QuerySet,
        query_index: u32,
    ) void {
        wgpuComputePassEncoderWriteTimestamp(compute_pass_encoder, query_set, query_index);
    }
    extern fn wgpuComputePassEncoderWriteTimestamp(
        compute_pass_encoder: ComputePassEncoder,
        query_set: QuerySet,
        query_index: u32,
    ) void;

    pub fn addRef(compute_pass_encoder: ComputePassEncoder) void {
        wgpuComputePassEncoderAddRef(compute_pass_encoder);
    }
    extern fn wgpuComputePassEncoderAddRef(compute_pass_encoder: ComputePassEncoder) void;

    pub fn reference(compute_pass_encoder: ComputePassEncoder) void {
        wgpuComputePassEncoderAddRef(compute_pass_encoder);
    }

    pub fn release(compute_pass_encoder: ComputePassEncoder) void {
        wgpuComputePassEncoderRelease(compute_pass_encoder);
    }
    extern fn wgpuComputePassEncoderRelease(compute_pass_encoder: ComputePassEncoder) void;
};

pub const ComputePipeline = *opaque {
    pub fn getBindGroupLayout(compute_pipeline: ComputePipeline, group_index: u32) BindGroupLayout {
        return wgpuComputePipelineGetBindGroupLayout(compute_pipeline, group_index);
    }
    extern fn wgpuComputePipelineGetBindGroupLayout(
        compute_pipeline: ComputePipeline,
        group_index: u32,
    ) BindGroupLayout;

    pub fn setLabel(compute_pipeline: ComputePipeline, label: StringView) void {
        wgpuComputePipelineSetLabel(compute_pipeline, label);
    }
    extern fn wgpuComputePipelineSetLabel(compute_pipeline: ComputePipeline, label: StringView) void;

    pub fn addRef(compute_pipeline: ComputePipeline) void {
        wgpuComputePipelineAddRef(compute_pipeline);
    }
    extern fn wgpuComputePipelineAddRef(compute_pipeline: ComputePipeline) void;

    pub fn reference(compute_pipeline: ComputePipeline) void {
        wgpuComputePipelineAddRef(compute_pipeline);
    }

    pub fn release(compute_pipeline: ComputePipeline) void {
        wgpuComputePipelineRelease(compute_pipeline);
    }
    extern fn wgpuComputePipelineRelease(compute_pipeline: ComputePipeline) void;
};

pub const Device = *opaque {
    pub fn createBindGroup(device: Device, descriptor: BindGroupDescriptor) BindGroup {
        return wgpuDeviceCreateBindGroup(device, &descriptor);
    }
    extern fn wgpuDeviceCreateBindGroup(device: Device, descriptor: *const BindGroupDescriptor) BindGroup;

    pub fn createBindGroupLayout(device: Device, descriptor: BindGroupLayoutDescriptor) BindGroupLayout {
        return wgpuDeviceCreateBindGroupLayout(device, &descriptor);
    }
    extern fn wgpuDeviceCreateBindGroupLayout(
        device: Device,
        descriptor: *const BindGroupLayoutDescriptor,
    ) BindGroupLayout;

    pub fn createBuffer(device: Device, descriptor: BufferDescriptor) Buffer {
        return wgpuDeviceCreateBuffer(device, &descriptor);
    }
    extern fn wgpuDeviceCreateBuffer(device: Device, descriptor: *const BufferDescriptor) Buffer;

    pub fn createCommandEncoder(device: Device, descriptor: ?CommandEncoderDescriptor) CommandEncoder {
        return wgpuDeviceCreateCommandEncoder(device, if (descriptor) |d| &d else null);
    }
    extern fn wgpuDeviceCreateCommandEncoder(
        device: Device,
        descriptor: ?*const CommandEncoderDescriptor,
    ) CommandEncoder;

    pub fn createComputePipeline(device: Device, descriptor: ComputePipelineDescriptor) ComputePipeline {
        return wgpuDeviceCreateComputePipeline(device, &descriptor);
    }
    extern fn wgpuDeviceCreateComputePipeline(
        device: Device,
        descriptor: *const ComputePipelineDescriptor,
    ) ComputePipeline;

    pub fn createComputePipelineAsync(
        device: Device,
        descriptor: ComputePipelineDescriptor,
        callback_info: CreateComputePipelineAsyncCallbackInfo,
    ) Future {
        return wgpuDeviceCreateComputePipelineAsync(device, &descriptor, callback_info);
    }
    extern fn wgpuDeviceCreateComputePipelineAsync(
        device: Device,
        descriptor: *const ComputePipelineDescriptor,
        callback_info: CreateComputePipelineAsyncCallbackInfo,
    ) Future;

    pub fn createErrorBuffer(device: Device, descriptor: BufferDescriptor) Buffer {
        return wgpuDeviceCreateErrorBuffer(device, &descriptor);
    }
    extern fn wgpuDeviceCreateErrorBuffer(device: Device, descriptor: *const BufferDescriptor) Buffer;

    pub fn createPipelineLayout(device: Device, descriptor: PipelineLayoutDescriptor) PipelineLayout {
        return wgpuDeviceCreatePipelineLayout(device, &descriptor);
    }
    extern fn wgpuDeviceCreatePipelineLayout(
        device: Device,
        descriptor: *const PipelineLayoutDescriptor,
    ) PipelineLayout;

    pub fn createQuerySet(device: Device, descriptor: QuerySetDescriptor) QuerySet {
        return wgpuDeviceCreateQuerySet(device, &descriptor);
    }
    extern fn wgpuDeviceCreateQuerySet(device: Device, descriptor: *const QuerySetDescriptor) QuerySet;

    pub fn createRenderBundleEncoder(
        device: Device,
        descriptor: RenderBundleEncoderDescriptor,
    ) RenderBundleEncoder {
        return wgpuDeviceCreateRenderBundleEncoder(device, &descriptor);
    }
    extern fn wgpuDeviceCreateRenderBundleEncoder(
        device: Device,
        descriptor: *const RenderBundleEncoderDescriptor,
    ) RenderBundleEncoder;

    pub fn createRenderPipeline(device: Device, descriptor: RenderPipelineDescriptor) RenderPipeline {
        return wgpuDeviceCreateRenderPipeline(device, &descriptor);
    }
    extern fn wgpuDeviceCreateRenderPipeline(
        device: Device,
        descriptor: *const RenderPipelineDescriptor,
    ) RenderPipeline;

    pub fn createRenderPipelineAsync(
        device: Device,
        descriptor: RenderPipelineDescriptor,
        callback_info: CreateRenderPipelineAsyncCallbackInfo,
    ) Future {
        return wgpuDeviceCreateRenderPipelineAsync(device, &descriptor, callback_info);
    }
    extern fn wgpuDeviceCreateRenderPipelineAsync(
        device: Device,
        descriptor: *const RenderPipelineDescriptor,
        callback_info: CreateRenderPipelineAsyncCallbackInfo,
    ) Future;

    pub fn createSampler(device: Device, descriptor: SamplerDescriptor) Sampler {
        return wgpuDeviceCreateSampler(device, &descriptor);
    }
    extern fn wgpuDeviceCreateSampler(device: Device, descriptor: *const SamplerDescriptor) Sampler;

    pub fn createShaderModule(device: Device, descriptor: ShaderModuleDescriptor) ShaderModule {
        return wgpuDeviceCreateShaderModule(device, &descriptor);
    }
    extern fn wgpuDeviceCreateShaderModule(device: Device, descriptor: *const ShaderModuleDescriptor) ShaderModule;

    pub fn createTexture(device: Device, descriptor: TextureDescriptor) Texture {
        return wgpuDeviceCreateTexture(device, &descriptor);
    }
    extern fn wgpuDeviceCreateTexture(device: Device, descriptor: *const TextureDescriptor) Texture;

    pub fn destroy(device: Device) void {
        wgpuDeviceDestroy(device);
    }
    extern fn wgpuDeviceDestroy(device: Device) void;

    pub fn getLimits(device: Device, limits: *Limits) Status {
        return wgpuDeviceGetLimits(device, limits);
    }
    extern fn wgpuDeviceGetLimits(device: Device, limits: *Limits) Status;

    pub fn getQueue(device: Device) Queue {
        return wgpuDeviceGetQueue(device);
    }
    extern fn wgpuDeviceGetQueue(device: Device) Queue;

    pub fn hasFeature(device: Device, feature: FeatureName) bool {
        return wgpuDeviceHasFeature(device, feature) != 0;
    }
    extern fn wgpuDeviceHasFeature(device: Device, feature: FeatureName) u32;

    pub fn injectError(device: Device, err_type: ErrorType, message: StringView) void {
        wgpuDeviceInjectError(device, err_type, message);
    }
    extern fn wgpuDeviceInjectError(device: Device, err_type: ErrorType, message: StringView) void;

    pub fn forceLoss(device: Device, reason: DeviceLostReason, message: StringView) void {
        wgpuDeviceForceLoss(device, reason, message);
    }
    extern fn wgpuDeviceForceLoss(device: Device, reason: DeviceLostReason, message: StringView) void;

    pub fn getAdapter(device: Device) Adapter {
        return wgpuDeviceGetAdapter(device);
    }
    extern fn wgpuDeviceGetAdapter(device: Device) Adapter;

    pub fn popErrorScope(device: Device, callback_info: PopErrorScopeCallbackInfo) Future {
        return wgpuDevicePopErrorScope(device, callback_info);
    }
    extern fn wgpuDevicePopErrorScope(device: Device, callback_info: PopErrorScopeCallbackInfo) Future;

    pub fn pushErrorScope(device: Device, filter: ErrorFilter) void {
        wgpuDevicePushErrorScope(device, filter);
    }
    extern fn wgpuDevicePushErrorScope(device: Device, filter: ErrorFilter) void;

    pub fn setLabel(device: Device, label: StringView) void {
        wgpuDeviceSetLabel(device, label);
    }
    extern fn wgpuDeviceSetLabel(device: Device, label: StringView) void;

    pub fn setLoggingCallback(device: Device, callback_info: LoggingCallbackInfo) void {
        wgpuDeviceSetLoggingCallback(device, callback_info);
    }
    extern fn wgpuDeviceSetLoggingCallback(device: Device, callback_info: LoggingCallbackInfo) void;

    pub fn tick(device: Device) void {
        wgpuDeviceTick(device);
    }
    extern fn wgpuDeviceTick(device: Device) void;

    pub fn addRef(device: Device) void {
        wgpuDeviceAddRef(device);
    }
    extern fn wgpuDeviceAddRef(device: Device) void;

    pub fn reference(device: Device) void {
        wgpuDeviceAddRef(device);
    }

    pub fn release(device: Device) void {
        wgpuDeviceRelease(device);
    }
    extern fn wgpuDeviceRelease(device: Device) void;
};

pub const Instance = *opaque {
    pub fn createSurface(instance: Instance, descriptor: SurfaceDescriptor) Surface {
        return wgpuInstanceCreateSurface(instance, &descriptor);
    }
    extern fn wgpuInstanceCreateSurface(instance: Instance, descriptor: *const SurfaceDescriptor) Surface;

    pub fn processEvents(instance: Instance) void {
        wgpuInstanceProcessEvents(instance);
    }
    extern fn wgpuInstanceProcessEvents(instance: Instance) void;

    pub fn waitAny(instance: Instance, futures: []FutureWaitInfo, timeout_ns: u64) WaitStatus {
        return wgpuInstanceWaitAny(instance, futures.len, if (futures.len > 0) futures.ptr else null, timeout_ns);
    }
    extern fn wgpuInstanceWaitAny(
        instance: Instance,
        future_count: usize,
        futures: ?[*]FutureWaitInfo,
        timeout_ns: u64,
    ) WaitStatus;

    pub fn requestAdapter(
        instance: Instance,
        options: ?RequestAdapterOptions,
        callback_info: RequestAdapterCallbackInfo,
    ) Future {
        return wgpuInstanceRequestAdapter(instance, if (options) |o| &o else null, callback_info);
    }
    extern fn wgpuInstanceRequestAdapter(
        instance: Instance,
        options: ?*const RequestAdapterOptions,
        callback_info: RequestAdapterCallbackInfo,
    ) Future;

    pub fn addRef(instance: Instance) void {
        wgpuInstanceAddRef(instance);
    }
    extern fn wgpuInstanceAddRef(instance: Instance) void;

    pub fn reference(instance: Instance) void {
        wgpuInstanceAddRef(instance);
    }

    pub fn release(instance: Instance) void {
        wgpuInstanceRelease(instance);
    }
    extern fn wgpuInstanceRelease(instance: Instance) void;
};

pub const PipelineLayout = *opaque {
    pub fn setLabel(pipeline_layout: PipelineLayout, label: StringView) void {
        wgpuPipelineLayoutSetLabel(pipeline_layout, label);
    }
    extern fn wgpuPipelineLayoutSetLabel(pipeline_layout: PipelineLayout, label: StringView) void;

    pub fn addRef(pipeline_layout: PipelineLayout) void {
        wgpuPipelineLayoutAddRef(pipeline_layout);
    }
    extern fn wgpuPipelineLayoutAddRef(pipeline_layout: PipelineLayout) void;

    pub fn reference(pipeline_layout: PipelineLayout) void {
        wgpuPipelineLayoutAddRef(pipeline_layout);
    }

    pub fn release(pipeline_layout: PipelineLayout) void {
        wgpuPipelineLayoutRelease(pipeline_layout);
    }
    extern fn wgpuPipelineLayoutRelease(pipeline_layout: PipelineLayout) void;
};

pub const QuerySet = *opaque {
    pub fn destroy(query_set: QuerySet) void {
        wgpuQuerySetDestroy(query_set);
    }
    extern fn wgpuQuerySetDestroy(query_set: QuerySet) void;

    pub fn setLabel(query_set: QuerySet, label: StringView) void {
        wgpuQuerySetSetLabel(query_set, label);
    }
    extern fn wgpuQuerySetSetLabel(query_set: QuerySet, label: StringView) void;

    pub fn addRef(query_set: QuerySet) void {
        wgpuQuerySetAddRef(query_set);
    }
    extern fn wgpuQuerySetAddRef(query_set: QuerySet) void;

    pub fn reference(query_set: QuerySet) void {
        wgpuQuerySetAddRef(query_set);
    }

    pub fn release(query_set: QuerySet) void {
        wgpuQuerySetRelease(query_set);
    }
    extern fn wgpuQuerySetRelease(query_set: QuerySet) void;
};

pub const Queue = *opaque {
    pub fn onSubmittedWorkDone(
        queue: Queue,
        callback_info: QueueWorkDoneCallbackInfo,
    ) Future {
        return wgpuQueueOnSubmittedWorkDone(queue, callback_info);
    }
    extern fn wgpuQueueOnSubmittedWorkDone(
        queue: Queue,
        callback_info: QueueWorkDoneCallbackInfo,
    ) Future;

    pub fn setLabel(queue: Queue, label: StringView) void {
        wgpuQueueSetLabel(queue, label);
    }
    extern fn wgpuQueueSetLabel(queue: Queue, label: StringView) void;

    pub fn submit(queue: Queue, commands: []const CommandBuffer) void {
        wgpuQueueSubmit(queue, commands.len, commands.ptr);
    }
    extern fn wgpuQueueSubmit(queue: Queue, command_count: usize, commands: [*]const CommandBuffer) void;

    pub fn writeBuffer(
        queue: Queue,
        buffer: Buffer,
        buffer_offset: usize,
        comptime T: type,
        data: []const T,
    ) void {
        wgpuQueueWriteBuffer(
            queue,
            buffer,
            @intCast(buffer_offset),
            @as(*const anyopaque, @ptrCast(data.ptr)),
            data.len * @sizeOf(T),
        );
    }
    extern fn wgpuQueueWriteBuffer(
        queue: Queue,
        buffer: Buffer,
        buffer_offset: u64,
        data: *const anyopaque,
        size: usize,
    ) void;

    pub fn writeTexture(
        queue: Queue,
        destination: TexelCopyTextureInfo,
        data_layout: TexelCopyBufferLayout,
        write_size: Extent3D,
        comptime T: type,
        data: []const T,
    ) void {
        wgpuQueueWriteTexture(
            queue,
            &destination,
            @as(*const anyopaque, @ptrCast(data.ptr)),
            data.len * @sizeOf(T),
            &data_layout,
            &write_size,
        );
    }
    extern fn wgpuQueueWriteTexture(
        queue: Queue,
        destination: *const TexelCopyTextureInfo,
        data: *const anyopaque,
        data_size: usize,
        data_layout: *const TexelCopyBufferLayout,
        write_size: *const Extent3D,
    ) void;

    pub fn addRef(queue: Queue) void {
        wgpuQueueAddRef(queue);
    }
    extern fn wgpuQueueAddRef(queue: Queue) void;

    pub fn reference(queue: Queue) void {
        wgpuQueueAddRef(queue);
    }

    pub fn release(queue: Queue) void {
        wgpuQueueRelease(queue);
    }
    extern fn wgpuQueueRelease(queue: Queue) void;
};

pub const RenderBundle = *opaque {
    pub fn addRef(render_bundle: RenderBundle) void {
        wgpuRenderBundleAddRef(render_bundle);
    }
    extern fn wgpuRenderBundleAddRef(render_bundle: RenderBundle) void;

    pub fn reference(render_bundle: RenderBundle) void {
        wgpuRenderBundleAddRef(render_bundle);
    }

    pub fn release(render_bundle: RenderBundle) void {
        wgpuRenderBundleRelease(render_bundle);
    }
    extern fn wgpuRenderBundleRelease(render_bundle: RenderBundle) void;
};

pub const RenderBundleEncoder = *opaque {
    pub fn draw(
        render_bundle_encoder: RenderBundleEncoder,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) void {
        wgpuRenderBundleEncoderDraw(
            render_bundle_encoder,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        );
    }
    extern fn wgpuRenderBundleEncoderDraw(
        render_bundle_encoder: RenderBundleEncoder,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) void;

    pub fn drawIndexed(
        render_bundle_encoder: RenderBundleEncoder,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) void {
        wgpuRenderBundleEncoderDrawIndexed(
            render_bundle_encoder,
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        );
    }
    extern fn wgpuRenderBundleEncoderDrawIndexed(
        render_bundle_encoder: RenderBundleEncoder,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) void;

    pub fn drawIndexedIndirect(
        render_bundle_encoder: RenderBundleEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void {
        wgpuRenderBundleEncoderDrawIndexedIndirect(render_bundle_encoder, indirect_buffer, indirect_offset);
    }
    extern fn wgpuRenderBundleEncoderDrawIndexedIndirect(
        render_bundle_encoder: RenderBundleEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void;

    pub fn drawIndirect(
        render_bundle_encoder: RenderBundleEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void {
        wgpuRenderBundleEncoderDrawIndirect(render_bundle_encoder, indirect_buffer, indirect_offset);
    }
    extern fn wgpuRenderBundleEncoderDrawIndirect(
        render_bundle_encoder: RenderBundleEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void;

    pub fn finish(
        render_bundle_encoder: RenderBundleEncoder,
        descriptor: RenderBundleDescriptor,
    ) RenderBundle {
        return wgpuRenderBundleEncoderFinish(render_bundle_encoder, &descriptor);
    }
    extern fn wgpuRenderBundleEncoderFinish(
        render_bundle_encoder: RenderBundleEncoder,
        descriptor: *const RenderBundleDescriptor,
    ) RenderBundle;

    pub fn insertDebugMarker(
        render_bundle_encoder: RenderBundleEncoder,
        marker_label: StringView,
    ) void {
        wgpuRenderBundleEncoderInsertDebugMarker(render_bundle_encoder, marker_label);
    }
    extern fn wgpuRenderBundleEncoderInsertDebugMarker(
        render_bundle_encoder: RenderBundleEncoder,
        marker_label: StringView,
    ) void;

    pub fn popDebugGroup(render_bundle_encoder: RenderBundleEncoder) void {
        wgpuRenderBundleEncoderPopDebugGroup(render_bundle_encoder);
    }
    extern fn wgpuRenderBundleEncoderPopDebugGroup(render_bundle_encoder: RenderBundleEncoder) void;

    pub fn pushDebugGroup(render_bundle_encoder: RenderBundleEncoder, group_label: StringView) void {
        wgpuRenderBundleEncoderPushDebugGroup(render_bundle_encoder, group_label);
    }
    extern fn wgpuRenderBundleEncoderPushDebugGroup(
        render_bundle_encoder: RenderBundleEncoder,
        group_label: StringView,
    ) void;

    pub fn setBindGroup(
        render_bundle_encoder: RenderBundleEncoder,
        group_index: u32,
        group: ?BindGroup,
        dynamic_offsets: ?[]const u32,
    ) void {
        wgpuRenderBundleEncoderSetBindGroup(
            render_bundle_encoder,
            group_index,
            group,
            if (dynamic_offsets) |dynoff| dynoff.len else 0,
            if (dynamic_offsets) |dynoff| dynoff.ptr else null,
        );
    }
    extern fn wgpuRenderBundleEncoderSetBindGroup(
        render_bundle_encoder: RenderBundleEncoder,
        group_index: u32,
        group: ?BindGroup,
        dynamic_offset_count: usize,
        dynamic_offsets: ?[*]const u32,
    ) void;

    pub fn setIndexBuffer(
        render_bundle_encoder: RenderBundleEncoder,
        buffer: Buffer,
        format: IndexFormat,
        offset: u64,
        size: u64,
    ) void {
        wgpuRenderBundleEncoderSetIndexBuffer(render_bundle_encoder, buffer, format, offset, size);
    }
    extern fn wgpuRenderBundleEncoderSetIndexBuffer(
        render_bundle_encoder: RenderBundleEncoder,
        buffer: Buffer,
        format: IndexFormat,
        offset: u64,
        size: u64,
    ) void;

    pub fn setLabel(render_bundle_encoder: RenderBundleEncoder, label: StringView) void {
        wgpuRenderBundleEncoderSetLabel(render_bundle_encoder, label);
    }
    extern fn wgpuRenderBundleEncoderSetLabel(
        render_bundle_encoder: RenderBundleEncoder,
        label: StringView,
    ) void;

    pub fn setPipeline(render_bundle_encoder: RenderBundleEncoder, pipeline: RenderPipeline) void {
        wgpuRenderBundleEncoderSetPipeline(render_bundle_encoder, pipeline);
    }
    extern fn wgpuRenderBundleEncoderSetPipeline(
        render_bundle_encoder: RenderBundleEncoder,
        pipeline: RenderPipeline,
    ) void;

    pub fn setVertexBuffer(
        render_bundle_encoder: RenderBundleEncoder,
        slot: u32,
        buffer: Buffer,
        offset: u64,
        size: u64,
    ) void {
        wgpuRenderBundleEncoderSetVertexBuffer(render_bundle_encoder, slot, buffer, offset, size);
    }
    extern fn wgpuRenderBundleEncoderSetVertexBuffer(
        render_bundle_encoder: RenderBundleEncoder,
        slot: u32,
        buffer: Buffer,
        offset: u64,
        size: u64,
    ) void;

    pub fn addRef(render_bundle_encoder: RenderBundleEncoder) void {
        wgpuRenderBundleEncoderAddRef(render_bundle_encoder);
    }
    extern fn wgpuRenderBundleEncoderAddRef(render_bundle_encoder: RenderBundleEncoder) void;

    pub fn reference(render_bundle_encoder: RenderBundleEncoder) void {
        wgpuRenderBundleEncoderAddRef(render_bundle_encoder);
    }

    pub fn release(render_bundle_encoder: RenderBundleEncoder) void {
        wgpuRenderBundleEncoderRelease(render_bundle_encoder);
    }
    extern fn wgpuRenderBundleEncoderRelease(render_bundle_encoder: RenderBundleEncoder) void;
};

pub const RenderPassEncoder = *opaque {
    pub fn beginOcclusionQuery(render_pass_encoder: RenderPassEncoder, query_index: u32) void {
        wgpuRenderPassEncoderBeginOcclusionQuery(render_pass_encoder, query_index);
    }
    extern fn wgpuRenderPassEncoderBeginOcclusionQuery(
        render_pass_encoder: RenderPassEncoder,
        query_index: u32,
    ) void;

    pub fn draw(
        render_pass_encoder: RenderPassEncoder,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) void {
        wgpuRenderPassEncoderDraw(render_pass_encoder, vertex_count, instance_count, first_vertex, first_instance);
    }
    extern fn wgpuRenderPassEncoderDraw(
        render_pass_encoder: RenderPassEncoder,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) void;

    pub fn drawIndexed(
        render_pass_encoder: RenderPassEncoder,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) void {
        wgpuRenderPassEncoderDrawIndexed(
            render_pass_encoder,
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        );
    }
    extern fn wgpuRenderPassEncoderDrawIndexed(
        render_pass_encoder: RenderPassEncoder,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) void;

    pub fn drawIndexedIndirect(
        render_pass_encoder: RenderPassEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void {
        wgpuRenderPassEncoderDrawIndexedIndirect(render_pass_encoder, indirect_buffer, indirect_offset);
    }
    extern fn wgpuRenderPassEncoderDrawIndexedIndirect(
        render_pass_encoder: RenderPassEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void;

    pub fn drawIndirect(
        render_pass_encoder: RenderPassEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void {
        wgpuRenderPassEncoderDrawIndirect(render_pass_encoder, indirect_buffer, indirect_offset);
    }
    extern fn wgpuRenderPassEncoderDrawIndirect(
        render_pass_encoder: RenderPassEncoder,
        indirect_buffer: Buffer,
        indirect_offset: u64,
    ) void;

    pub fn end(render_pass_encoder: RenderPassEncoder) void {
        wgpuRenderPassEncoderEnd(render_pass_encoder);
    }
    extern fn wgpuRenderPassEncoderEnd(render_pass_encoder: RenderPassEncoder) void;

    pub fn endOcclusionQuery(render_pass_encoder: RenderPassEncoder) void {
        wgpuRenderPassEncoderEndOcclusionQuery(render_pass_encoder);
    }
    extern fn wgpuRenderPassEncoderEndOcclusionQuery(render_pass_encoder: RenderPassEncoder) void;

    pub fn executeBundles(
        render_pass_encoder: RenderPassEncoder,
        bundles: []const RenderBundle,
    ) void {
        wgpuRenderPassEncoderExecuteBundles(render_pass_encoder, bundles.len, bundles.ptr);
    }
    extern fn wgpuRenderPassEncoderExecuteBundles(
        render_pass_encoder: RenderPassEncoder,
        bundle_count: usize,
        bundles: [*]const RenderBundle,
    ) void;

    pub fn insertDebugMarker(render_pass_encoder: RenderPassEncoder, marker_label: StringView) void {
        wgpuRenderPassEncoderInsertDebugMarker(render_pass_encoder, marker_label);
    }
    extern fn wgpuRenderPassEncoderInsertDebugMarker(
        render_pass_encoder: RenderPassEncoder,
        marker_label: StringView,
    ) void;

    pub fn popDebugGroup(render_pass_encoder: RenderPassEncoder) void {
        wgpuRenderPassEncoderPopDebugGroup(render_pass_encoder);
    }
    extern fn wgpuRenderPassEncoderPopDebugGroup(render_pass_encoder: RenderPassEncoder) void;

    pub fn pushDebugGroup(render_pass_encoder: RenderPassEncoder, group_label: StringView) void {
        wgpuRenderPassEncoderPushDebugGroup(render_pass_encoder, group_label);
    }
    extern fn wgpuRenderPassEncoderPushDebugGroup(
        render_pass_encoder: RenderPassEncoder,
        group_label: StringView,
    ) void;

    pub fn setBindGroup(
        render_pass_encoder: RenderPassEncoder,
        group_index: u32,
        group: ?BindGroup,
        dynamic_offsets: ?[]const u32,
    ) void {
        wgpuRenderPassEncoderSetBindGroup(
            render_pass_encoder,
            group_index,
            group,
            if (dynamic_offsets) |dynoff| dynoff.len else 0,
            if (dynamic_offsets) |dynoff| dynoff.ptr else null,
        );
    }
    extern fn wgpuRenderPassEncoderSetBindGroup(
        render_pass_encoder: RenderPassEncoder,
        group_index: u32,
        group: ?BindGroup,
        dynamic_offset_count: usize,
        dynamic_offsets: ?[*]const u32,
    ) void;

    pub fn setBlendConstant(render_pass_encoder: RenderPassEncoder, color: Color) void {
        wgpuRenderPassEncoderSetBlendConstant(render_pass_encoder, &color);
    }
    extern fn wgpuRenderPassEncoderSetBlendConstant(
        render_pass_encoder: RenderPassEncoder,
        color: *const Color,
    ) void;

    pub fn setIndexBuffer(
        render_pass_encoder: RenderPassEncoder,
        buffer: Buffer,
        format: IndexFormat,
        offset: u64,
        size: u64,
    ) void {
        wgpuRenderPassEncoderSetIndexBuffer(render_pass_encoder, buffer, format, offset, size);
    }
    extern fn wgpuRenderPassEncoderSetIndexBuffer(
        render_pass_encoder: RenderPassEncoder,
        buffer: Buffer,
        format: IndexFormat,
        offset: u64,
        size: u64,
    ) void;

    pub fn setLabel(render_pass_encoder: RenderPassEncoder, label: StringView) void {
        wgpuRenderPassEncoderSetLabel(render_pass_encoder, label);
    }
    extern fn wgpuRenderPassEncoderSetLabel(render_pass_encoder: RenderPassEncoder, label: StringView) void;

    pub fn setPipeline(render_pass_encoder: RenderPassEncoder, pipeline: RenderPipeline) void {
        wgpuRenderPassEncoderSetPipeline(render_pass_encoder, pipeline);
    }
    extern fn wgpuRenderPassEncoderSetPipeline(
        render_pass_encoder: RenderPassEncoder,
        pipeline: RenderPipeline,
    ) void;

    pub fn setScissorRect(
        render_pass_encoder: RenderPassEncoder,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) void {
        wgpuRenderPassEncoderSetScissorRect(render_pass_encoder, x, y, width, height);
    }
    extern fn wgpuRenderPassEncoderSetScissorRect(
        render_pass_encoder: RenderPassEncoder,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) void;

    pub fn setStencilReference(render_pass_encoder: RenderPassEncoder, ref: u32) void {
        wgpuRenderPassEncoderSetStencilReference(render_pass_encoder, ref);
    }
    extern fn wgpuRenderPassEncoderSetStencilReference(render_pass_encoder: RenderPassEncoder, ref: u32) void;

    pub fn setVertexBuffer(
        render_pass_encoder: RenderPassEncoder,
        slot: u32,
        buffer: Buffer,
        offset: u64,
        size: u64,
    ) void {
        wgpuRenderPassEncoderSetVertexBuffer(render_pass_encoder, slot, buffer, offset, size);
    }
    extern fn wgpuRenderPassEncoderSetVertexBuffer(
        render_pass_encoder: RenderPassEncoder,
        slot: u32,
        buffer: Buffer,
        offset: u64,
        size: u64,
    ) void;

    pub fn setViewport(
        render_pass_encoder: RenderPassEncoder,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) void {
        wgpuRenderPassEncoderSetViewport(render_pass_encoder, x, y, width, height, min_depth, max_depth);
    }
    extern fn wgpuRenderPassEncoderSetViewport(
        render_pass_encoder: RenderPassEncoder,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) void;

    pub fn writeTimestamp(
        render_pass_encoder: RenderPassEncoder,
        query_set: QuerySet,
        query_index: u32,
    ) void {
        wgpuRenderPassEncoderWriteTimestamp(render_pass_encoder, query_set, query_index);
    }
    extern fn wgpuRenderPassEncoderWriteTimestamp(
        render_pass_encoder: RenderPassEncoder,
        query_set: QuerySet,
        query_index: u32,
    ) void;

    pub fn addRef(render_pass_encoder: RenderPassEncoder) void {
        wgpuRenderPassEncoderAddRef(render_pass_encoder);
    }
    extern fn wgpuRenderPassEncoderAddRef(render_pass_encoder: RenderPassEncoder) void;

    pub fn reference(render_pass_encoder: RenderPassEncoder) void {
        wgpuRenderPassEncoderAddRef(render_pass_encoder);
    }

    pub fn release(render_pass_encoder: RenderPassEncoder) void {
        wgpuRenderPassEncoderRelease(render_pass_encoder);
    }
    extern fn wgpuRenderPassEncoderRelease(render_pass_encoder: RenderPassEncoder) void;
};

pub const RenderPipeline = *opaque {
    pub fn getBindGroupLayout(render_pipeline: RenderPipeline, group_index: u32) BindGroupLayout {
        return wgpuRenderPipelineGetBindGroupLayout(render_pipeline, group_index);
    }
    extern fn wgpuRenderPipelineGetBindGroupLayout(
        render_pipeline: RenderPipeline,
        group_index: u32,
    ) BindGroupLayout;

    pub fn setLabel(render_pipeline: RenderPipeline, label: StringView) void {
        wgpuRenderPipelineSetLabel(render_pipeline, label);
    }
    extern fn wgpuRenderPipelineSetLabel(render_pipeline: RenderPipeline, label: StringView) void;

    pub fn addRef(render_pipeline: RenderPipeline) void {
        wgpuRenderPipelineAddRef(render_pipeline);
    }
    extern fn wgpuRenderPipelineAddRef(render_pipeline: RenderPipeline) void;

    pub fn reference(render_pipeline: RenderPipeline) void {
        wgpuRenderPipelineAddRef(render_pipeline);
    }

    pub fn release(render_pipeline: RenderPipeline) void {
        wgpuRenderPipelineRelease(render_pipeline);
    }
    extern fn wgpuRenderPipelineRelease(render_pipeline: RenderPipeline) void;
};

pub const Sampler = *opaque {
    pub fn setLabel(sampler: Sampler, label: StringView) void {
        wgpuSamplerSetLabel(sampler, label);
    }
    extern fn wgpuSamplerSetLabel(sampler: Sampler, label: StringView) void;

    pub fn addRef(sampler: Sampler) void {
        wgpuSamplerAddRef(sampler);
    }
    extern fn wgpuSamplerAddRef(sampler: Sampler) void;

    pub fn reference(sampler: Sampler) void {
        wgpuSamplerAddRef(sampler);
    }

    pub fn release(sampler: Sampler) void {
        wgpuSamplerRelease(sampler);
    }
    extern fn wgpuSamplerRelease(sampler: Sampler) void;
};

pub const ShaderModule = *opaque {
    pub fn getCompilationInfo(
        shader_module: ShaderModule,
        callback_info: CompilationInfoCallbackInfo,
    ) Future {
        return wgpuShaderModuleGetCompilationInfo(shader_module, callback_info);
    }
    extern fn wgpuShaderModuleGetCompilationInfo(
        shader_module: ShaderModule,
        callback_info: CompilationInfoCallbackInfo,
    ) Future;

    pub fn setLabel(shader_module: ShaderModule, label: StringView) void {
        wgpuShaderModuleSetLabel(shader_module, label);
    }
    extern fn wgpuShaderModuleSetLabel(shader_module: ShaderModule, label: StringView) void;

    pub fn addRef(shader_module: ShaderModule) void {
        wgpuShaderModuleAddRef(shader_module);
    }
    extern fn wgpuShaderModuleAddRef(shader_module: ShaderModule) void;

    pub fn reference(shader_module: ShaderModule) void {
        wgpuShaderModuleAddRef(shader_module);
    }

    pub fn release(shader_module: ShaderModule) void {
        wgpuShaderModuleRelease(shader_module);
    }
    extern fn wgpuShaderModuleRelease(shader_module: ShaderModule) void;
};

pub const Surface = *opaque {
    pub fn configure(surface: Surface, config: SurfaceConfiguration) void {
        wgpuSurfaceConfigure(surface, &config);
    }
    extern fn wgpuSurfaceConfigure(surface: Surface, config: *const SurfaceConfiguration) void;

    pub fn unconfigure(surface: Surface) void {
        wgpuSurfaceUnconfigure(surface);
    }
    extern fn wgpuSurfaceUnconfigure(surface: Surface) void;

    pub fn getCurrentTexture(surface: Surface, surface_texture: *SurfaceTexture) void {
        wgpuSurfaceGetCurrentTexture(surface, surface_texture);
    }
    extern fn wgpuSurfaceGetCurrentTexture(surface: Surface, surface_texture: *SurfaceTexture) void;

    pub fn present(surface: Surface) Status {
        return wgpuSurfacePresent(surface);
    }
    extern fn wgpuSurfacePresent(surface: Surface) Status;

    pub fn addRef(surface: Surface) void {
        wgpuSurfaceAddRef(surface);
    }
    extern fn wgpuSurfaceAddRef(surface: Surface) void;

    pub fn reference(surface: Surface) void {
        wgpuSurfaceAddRef(surface);
    }

    pub fn release(surface: Surface) void {
        wgpuSurfaceRelease(surface);
    }
    extern fn wgpuSurfaceRelease(surface: Surface) void;
};

pub const Texture = *opaque {
    pub fn createView(texture: Texture, descriptor: TextureViewDescriptor) TextureView {
        return wgpuTextureCreateView(texture, &descriptor);
    }
    extern fn wgpuTextureCreateView(texture: Texture, descriptor: *const TextureViewDescriptor) TextureView;

    pub fn destroy(texture: Texture) void {
        wgpuTextureDestroy(texture);
    }
    extern fn wgpuTextureDestroy(texture: Texture) void;

    pub fn setLabel(texture: Texture, label: StringView) void {
        wgpuTextureSetLabel(texture, label);
    }
    extern fn wgpuTextureSetLabel(texture: Texture, label: StringView) void;

    pub fn addRef(texture: Texture) void {
        wgpuTextureAddRef(texture);
    }
    extern fn wgpuTextureAddRef(texture: Texture) void;

    pub fn reference(texture: Texture) void {
        wgpuTextureAddRef(texture);
    }

    pub fn release(texture: Texture) void {
        wgpuTextureRelease(texture);
    }
    extern fn wgpuTextureRelease(texture: Texture) void;
};

pub const TextureView = *opaque {
    pub fn setLabel(texture_view: TextureView, label: StringView) void {
        wgpuTextureViewSetLabel(texture_view, label);
    }
    extern fn wgpuTextureViewSetLabel(texture_view: TextureView, label: StringView) void;

    pub fn addRef(texture_view: TextureView) void {
        wgpuTextureViewAddRef(texture_view);
    }
    extern fn wgpuTextureViewAddRef(texture_view: TextureView) void;

    pub fn reference(texture_view: TextureView) void {
        wgpuTextureViewAddRef(texture_view);
    }

    pub fn release(texture_view: TextureView) void {
        wgpuTextureViewRelease(texture_view);
    }
    extern fn wgpuTextureViewRelease(texture_view: TextureView) void;
};

pub inline fn createInstance(desc: ?InstanceDescriptor) Instance {
    return wgpuCreateInstance(if (desc) |d| &d else null);
}
extern fn wgpuCreateInstance(desc: ?*const InstanceDescriptor) Instance;
