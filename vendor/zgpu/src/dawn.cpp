#include "dawn/native/DawnNative.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#if defined(__linux__) && defined(__x86_64__)
#include "dawn/native/VulkanBackend.h"
#include <linux/dma-buf.h>
#include <mutex>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>
#endif

#if defined(__linux__) && defined(__x86_64__)
namespace {

// Prebuilt mach-gpu-dawn hardcodes VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR in
// vulkan::SwapChain::ChooseConfig and exposes no WGPUSurfaceConfiguration API.
// These offsets are verified against GetDeviceProcAddr before patching.
constexpr size_t kDeviceVkDeviceOffset = 0x3b30;
constexpr size_t kDeviceCreateSwapchainKhrOffset = 0x32d8;
constexpr size_t kTrackedSurfacesMax = 128;

std::mutex g_swapchain_hook_mutex;
PFN_vkCreateSwapchainKHR g_real_create_swapchain = nullptr;
VkSurfaceKHR g_premultiplied_surfaces[kTrackedSurfacesMax] = {};
size_t g_premultiplied_surface_count = 0;
thread_local int32_t t_next_swapchain_alpha_mode = -1;

void trackPremultipliedSurface(VkSurfaceKHR surface, bool premultiplied) {
    std::lock_guard<std::mutex> lock(g_swapchain_hook_mutex);
    for (size_t i = 0; i < g_premultiplied_surface_count; ++i) {
        if (g_premultiplied_surfaces[i] == surface) {
            if (!premultiplied) {
                g_premultiplied_surfaces[i] =
                    g_premultiplied_surfaces[g_premultiplied_surface_count - 1];
                g_premultiplied_surface_count -= 1;
            }
            return;
        }
    }
    if (!premultiplied) return;
    if (g_premultiplied_surface_count < kTrackedSurfacesMax) {
        g_premultiplied_surfaces[g_premultiplied_surface_count] = surface;
        g_premultiplied_surface_count += 1;
    } else {
        g_premultiplied_surfaces[0] = surface;
    }
}

bool isTrackedPremultipliedSurface(VkSurfaceKHR surface) {
    std::lock_guard<std::mutex> lock(g_swapchain_hook_mutex);
    for (size_t i = 0; i < g_premultiplied_surface_count; ++i) {
        if (g_premultiplied_surfaces[i] == surface) return true;
    }
    return false;
}

VKAPI_ATTR VkResult VKAPI_CALL hookedCreateSwapchainKHR(
    VkDevice device,
    const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkSwapchainKHR* pSwapchain) {
    PFN_vkCreateSwapchainKHR real_fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_swapchain_hook_mutex);
        real_fn = g_real_create_swapchain;
    }
    assert(real_fn != nullptr);

    if (pCreateInfo != nullptr) {
        bool want_premultiplied = false;
        if (t_next_swapchain_alpha_mode == 1) {
            trackPremultipliedSurface(pCreateInfo->surface, true);
            want_premultiplied = true;
        } else if (t_next_swapchain_alpha_mode == 0) {
            trackPremultipliedSurface(pCreateInfo->surface, false);
            want_premultiplied = false;
        } else {
            want_premultiplied = isTrackedPremultipliedSurface(pCreateInfo->surface);
        }

        if (want_premultiplied) {
            VkSwapchainCreateInfoKHR modified = *pCreateInfo;
            modified.compositeAlpha = VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
            const VkResult res = real_fn(device, &modified, pAllocator, pSwapchain);
            if (res == VK_SUCCESS) return res;
        }
    }

    return real_fn(device, pCreateInfo, pAllocator, pSwapchain);
}

}  // namespace
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DawnNativeInstanceImpl* DawnNativeInstance;

DawnNativeInstance dniCreate(void) {
    return reinterpret_cast<DawnNativeInstance>(new dawn::native::Instance());
}

void dniDestroy(DawnNativeInstance dni) {
    assert(dni);
    delete reinterpret_cast<dawn::native::Instance*>(dni);
}

WGPUInstance dniGetWgpuInstance(DawnNativeInstance dni) {
    assert(dni);
    return reinterpret_cast<dawn::native::Instance*>(dni)->Get();
}

void dniDiscoverDefaultAdapters(DawnNativeInstance dni) {
    assert(dni);
    dawn::native::Instance* instance = reinterpret_cast<dawn::native::Instance*>(dni);
    instance->DiscoverDefaultAdapters();
}

const DawnProcTable* dnGetProcs(void) {
    return &dawn::native::GetProcs();
}

bool dnEnableVulkanPremultipliedSwapchainHook(WGPUDevice device) {
#if defined(__linux__) && defined(__x86_64__)
    if (device == nullptr) return false;
    auto get_device_proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        dawn::native::vulkan::GetInstanceProcAddr(device, "vkGetDeviceProcAddr"));
    if (get_device_proc == nullptr) return false;

    auto* base = reinterpret_cast<uint8_t*>(device);
    VkDevice vk_device = *reinterpret_cast<VkDevice*>(base + kDeviceVkDeviceOffset);
    if (vk_device == VK_NULL_HANDLE) return false;

    auto expected = reinterpret_cast<PFN_vkCreateSwapchainKHR>(
        get_device_proc(vk_device, "vkCreateSwapchainKHR"));
    if (expected == nullptr) return false;

    auto* slot = reinterpret_cast<PFN_vkCreateSwapchainKHR*>(
        base + kDeviceCreateSwapchainKhrOffset);

    std::lock_guard<std::mutex> lock(g_swapchain_hook_mutex);
    if (*slot == &hookedCreateSwapchainKHR) return true;
    if (*slot != expected) return false;
    g_real_create_swapchain = expected;
    *slot = &hookedCreateSwapchainKHR;
    return true;
#else
    (void)device;
    return false;
#endif
}

void dnSetNextSwapchainAlphaMode(int32_t mode) {
#if defined(__linux__) && defined(__x86_64__)
    t_next_swapchain_alpha_mode = mode;
#else
    (void)mode;
#endif
}

WGPUTexture dnWrapVulkanDmaBufImage(
    WGPUDevice device,
    int memory_fd,
    uint32_t width,
    uint32_t height,
    WGPUTextureFormat format,
    uint64_t drm_modifier,
    uint32_t plane_count,
    const uint64_t* offsets,
    const uint32_t* strides) {
#if defined(__linux__) && defined(__x86_64__)
    if (device == nullptr || memory_fd < 0 || width == 0 || height == 0) return nullptr;
    if (plane_count == 0 ||
        plane_count > dawn::native::vulkan::ExternalImageDescriptorDmaBuf::kMaxPlanes ||
        offsets == nullptr || strides == nullptr) {
        return nullptr;
    }

    WGPUTextureDescriptor tex_desc = {};
    tex_desc.usage = WGPUTextureUsage_TextureBinding;
    tex_desc.dimension = WGPUTextureDimension_2D;
    tex_desc.size = {width, height, 1};
    tex_desc.format = format;
    tex_desc.mipLevelCount = 1;
    tex_desc.sampleCount = 1;

    dawn::native::vulkan::ExternalImageDescriptorDmaBuf desc;
    desc.cTextureDescriptor = &tex_desc;
    desc.isInitialized = true;
    // External DMA-BUFs hold valid compositor content; UNDEFINED lets Vulkan discard it.
    desc.releasedOldLayout = VK_IMAGE_LAYOUT_GENERAL;
    desc.releasedNewLayout = VK_IMAGE_LAYOUT_GENERAL;
    desc.dedicatedAllocation = dawn::native::vulkan::NeedsDedicatedAllocation::Detect;
    desc.memoryFD = memory_fd;
    desc.drmModifier = drm_modifier;
    for (uint32_t i = 0; i < plane_count; ++i) {
        desc.planeLayouts[i].offset = offsets[i];
        desc.planeLayouts[i].stride = strides[i];
    }

    // Wait for compositor DMA-BUF writes to finish before Dawn samples the image.
    // mach-gpu-dawn expects OPAQUE_FD in waitFDs, so wait on the sync_file here.
    struct dma_buf_export_sync_file export_sync = {};
    export_sync.flags = DMA_BUF_SYNC_READ;
    export_sync.fd = -1;
    if (ioctl(memory_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &export_sync) == 0 &&
        export_sync.fd >= 0) {
        struct pollfd pfd = {};
        pfd.fd = export_sync.fd;
        pfd.events = POLLIN;
        (void)poll(&pfd, 1, 50);
        close(export_sync.fd);
    }

    return dawn::native::vulkan::WrapVulkanImage(device, &desc);
#else
    (void)device;
    (void)memory_fd;
    (void)width;
    (void)height;
    (void)format;
    (void)drm_modifier;
    (void)plane_count;
    (void)offsets;
    (void)strides;
    return nullptr;
#endif
}

bool dnExportVulkanDmaBufImage(WGPUDevice device, WGPUTexture texture) {
#if defined(__linux__) && defined(__x86_64__)
    if (texture == nullptr) return false;
    dawn::native::vulkan::ExternalImageExportInfoDmaBuf info;
    const bool ok = dawn::native::vulkan::ExportVulkanImage(texture, &info);
    for (int fd : info.semaphoreHandles) {
        if (fd >= 0) close(fd);
    }
    if (ok && device != nullptr) {
        WGPUQueue queue = wgpuDeviceGetQueue(device);
        if (queue != nullptr) {
            struct WaitState {
                bool done;
            } state = {false};
            wgpuQueueOnSubmittedWorkDone(
                queue,
                0,
                [](WGPUQueueWorkDoneStatus, void* userdata) {
                    static_cast<WaitState*>(userdata)->done = true;
                },
                &state);
            wgpuDeviceTick(device);
            for (int i = 0; i < 500 && !state.done; ++i) {
                usleep(100);
                wgpuDeviceTick(device);
            }
            wgpuQueueRelease(queue);
        }
    }
    return ok;
#else
    (void)device;
    (void)texture;
    return false;
#endif
}

uint32_t dnQueryVulkanDmaBufModifiers(
    WGPUDevice device,
    WGPUTextureFormat format,
    uint64_t* out_modifiers,
    uint32_t max_modifiers) {
#if defined(__linux__) && defined(__x86_64__)
    if (device == nullptr || out_modifiers == nullptr || max_modifiers == 0) return 0;

    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    if (format == WGPUTextureFormat_BGRA8Unorm) {
        vk_format = VK_FORMAT_B8G8R8A8_UNORM;
    } else if (format == WGPUTextureFormat_RGBA8Unorm) {
        vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    } else {
        return 0;
    }

    VkInstance instance = dawn::native::vulkan::GetInstance(device);
    if (instance == VK_NULL_HANDLE) return 0;

    auto enum_phys = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        dawn::native::vulkan::GetInstanceProcAddr(device, "vkEnumeratePhysicalDevices"));
    auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        dawn::native::vulkan::GetInstanceProcAddr(device, "vkGetPhysicalDeviceProperties"));
    auto get_fmt_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
        dawn::native::vulkan::GetInstanceProcAddr(device, "vkGetPhysicalDeviceFormatProperties2"));
    if (get_fmt_props2 == nullptr) {
        get_fmt_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
            dawn::native::vulkan::GetInstanceProcAddr(
                device, "vkGetPhysicalDeviceFormatProperties2KHR"));
    }
    auto get_img_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
        dawn::native::vulkan::GetInstanceProcAddr(
            device, "vkGetPhysicalDeviceImageFormatProperties2"));
    if (get_img_props2 == nullptr) {
        get_img_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
            dawn::native::vulkan::GetInstanceProcAddr(
                device, "vkGetPhysicalDeviceImageFormatProperties2KHR"));
    }
    if (enum_phys == nullptr || get_props == nullptr ||
        get_fmt_props2 == nullptr || get_img_props2 == nullptr) {
        return 0;
    }

    uint32_t dev_count = 0;
    if (enum_phys(instance, &dev_count, nullptr) != VK_SUCCESS || dev_count == 0) return 0;
    if (dev_count > 16) dev_count = 16;
    VkPhysicalDevice phys_devs[16] = {};
    if (enum_phys(instance, &dev_count, phys_devs) != VK_SUCCESS || dev_count == 0) return 0;

    VkPhysicalDevice chosen = phys_devs[0];
    for (uint32_t i = 0; i < dev_count; ++i) {
        VkPhysicalDeviceProperties props = {};
        get_props(phys_devs[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
            props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            chosen = phys_devs[i];
            break;
        }
    }

    VkDrmFormatModifierPropertiesListEXT mod_list = {};
    mod_list.sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT;
    VkFormatProperties2 fmt_props2 = {};
    fmt_props2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    fmt_props2.pNext = &mod_list;
    get_fmt_props2(chosen, vk_format, &fmt_props2);
    if (mod_list.drmFormatModifierCount == 0) return 0;

    std::vector<VkDrmFormatModifierPropertiesEXT> mod_props(mod_list.drmFormatModifierCount);
    mod_list.pDrmFormatModifierProperties = mod_props.data();
    get_fmt_props2(chosen, vk_format, &fmt_props2);

    uint32_t written = 0;
    for (const auto& prop : mod_props) {
        if (written >= max_modifiers) break;
        if ((prop.drmFormatModifierTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
            continue;
        }
        if (prop.drmFormatModifierPlaneCount == 0 ||
            prop.drmFormatModifierPlaneCount >
                dawn::native::vulkan::ExternalImageDescriptorDmaBuf::kMaxPlanes) {
            continue;
        }

        VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {};
        mod_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT;
        mod_info.drmFormatModifier = prop.drmFormatModifier;
        mod_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkPhysicalDeviceExternalImageFormatInfo ext_info = {};
        ext_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
        ext_info.pNext = &mod_info;
        ext_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

        VkPhysicalDeviceImageFormatInfo2 img_info = {};
        img_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
        img_info.pNext = &ext_info;
        img_info.format = vk_format;
        img_info.type = VK_IMAGE_TYPE_2D;
        img_info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
        img_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;

        VkExternalImageFormatProperties ext_props = {};
        ext_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
        VkImageFormatProperties2 img_props = {};
        img_props.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
        img_props.pNext = &ext_props;

        if (get_img_props2(chosen, &img_info, &img_props) != VK_SUCCESS) continue;
        if ((ext_props.externalMemoryProperties.externalMemoryFeatures &
             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0) {
            continue;
        }

        out_modifiers[written] = prop.drmFormatModifier;
        written += 1;
    }
    return written;
#else
    (void)device;
    (void)format;
    (void)out_modifiers;
    (void)max_modifiers;
    return 0;
#endif
}

#ifdef __cplusplus
}
#endif
