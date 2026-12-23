#include "dawn/webgpu.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include <dlfcn.h>
#include <linux/dma-buf.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define DMABUF_MAX_PLANES 3
#define DMABUF_MAX_MODIFIERS 256
#endif

WGPUSharedTextureMemory dnImportDmaBufSharedTextureMemory(
    WGPUDevice device,
    uint32_t width,
    uint32_t height,
    uint32_t drm_format,
    uint64_t drm_modifier,
    uint32_t plane_count,
    const int* fds,
    const uint32_t* offsets,
    const uint32_t* strides) {
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
    if (device == NULL || width == 0 || height == 0 ||
        plane_count == 0 || plane_count > DMABUF_MAX_PLANES ||
        fds == NULL || offsets == NULL || strides == NULL) {
        return NULL;
    }

    WGPUSharedTextureMemoryDmaBufPlane planes[DMABUF_MAX_PLANES];
    for (uint32_t i = 0; i < plane_count; ++i) {
        if (fds[i] < 0) return NULL;
        planes[i] = (WGPUSharedTextureMemoryDmaBufPlane)WGPU_SHARED_TEXTURE_MEMORY_DMA_BUF_PLANE_INIT;
        planes[i].fd = fds[i];
        planes[i].offset = offsets[i];
        planes[i].stride = strides[i];
    }

    WGPUSharedTextureMemoryDmaBufDescriptor dmabuf_desc =
        WGPU_SHARED_TEXTURE_MEMORY_DMA_BUF_DESCRIPTOR_INIT;
    dmabuf_desc.size.width = width;
    dmabuf_desc.size.height = height;
    dmabuf_desc.size.depthOrArrayLayers = 1;
    dmabuf_desc.drmFormat = drm_format;
    dmabuf_desc.drmModifier = drm_modifier;
    dmabuf_desc.planeCount = plane_count;
    dmabuf_desc.planes = planes;

    WGPUSharedTextureMemoryDescriptor desc = WGPU_SHARED_TEXTURE_MEMORY_DESCRIPTOR_INIT;
    desc.nextInChain = &dmabuf_desc.chain;
    return wgpuDeviceImportSharedTextureMemory(device, &desc);
#else
    (void)device; (void)width; (void)height; (void)drm_format; (void)drm_modifier;
    (void)plane_count; (void)fds; (void)offsets; (void)strides;
    return NULL;
#endif
}

WGPUTexture dnCreateSharedDmaBufTexture(
    WGPUSharedTextureMemory memory,
    uint32_t width,
    uint32_t height,
    WGPUTextureFormat format) {
    if (memory == NULL || width == 0 || height == 0) return NULL;
    WGPUTextureDescriptor tex_desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
    tex_desc.usage = WGPUTextureUsage_TextureBinding;
    tex_desc.dimension = WGPUTextureDimension_2D;
    tex_desc.size.width = width;
    tex_desc.size.height = height;
    tex_desc.size.depthOrArrayLayers = 1;
    tex_desc.format = format;
    tex_desc.mipLevelCount = 1;
    tex_desc.sampleCount = 1;
    return wgpuSharedTextureMemoryCreateTexture(memory, &tex_desc);
}

bool dnBeginDmaBufTextureAccess(
    WGPUDevice device,
    WGPUSharedTextureMemory memory,
    WGPUTexture texture,
    int dmabuf_fd) {
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
    if (device == NULL || memory == NULL || texture == NULL) return false;

    if (dmabuf_fd >= 0) {
        // Wait for the compositor's DMA-BUF write fence directly; NVIDIA's vkImportSemaphoreFdKHR
        // can reject sync_file FDs exported from EGL DMA-BUFs and trigger a Dawn abort on close.
        struct dma_buf_export_sync_file export_sync = {0};
        export_sync.flags = DMA_BUF_SYNC_READ;
        export_sync.fd = -1;
        if (ioctl(dmabuf_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &export_sync) == 0 &&
            export_sync.fd >= 0) {
            struct pollfd pfd = { .fd = export_sync.fd, .events = POLLIN };
            (void)poll(&pfd, 1, 100);
            close(export_sync.fd);
        }
    }

    WGPUSharedTextureMemoryVkImageLayoutBeginState vk_layout =
        WGPU_SHARED_TEXTURE_MEMORY_VK_IMAGE_LAYOUT_BEGIN_STATE_INIT;
    vk_layout.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    vk_layout.newLayout = VK_IMAGE_LAYOUT_GENERAL;

    WGPUSharedTextureMemoryBeginAccessDescriptor begin_desc =
        WGPU_SHARED_TEXTURE_MEMORY_BEGIN_ACCESS_DESCRIPTOR_INIT;
    begin_desc.nextInChain = &vk_layout.chain;
    begin_desc.concurrentRead = WGPU_FALSE;
    begin_desc.initialized = WGPU_TRUE;

    const WGPUStatus status = wgpuSharedTextureMemoryBeginAccess(memory, texture, &begin_desc);
    return status == WGPUStatus_Success;
#else
    (void)device; (void)memory; (void)texture; (void)dmabuf_fd;
    return false;
#endif
}

bool dnEndDmaBufTextureAccess(
    WGPUSharedTextureMemory memory,
    WGPUTexture texture) {
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
    if (memory == NULL || texture == NULL) return false;

    WGPUSharedTextureMemoryVkImageLayoutEndState vk_end_layout =
        WGPU_SHARED_TEXTURE_MEMORY_VK_IMAGE_LAYOUT_END_STATE_INIT;
    WGPUSharedTextureMemoryEndAccessState end_state =
        WGPU_SHARED_TEXTURE_MEMORY_END_ACCESS_STATE_INIT;
    end_state.nextInChain = &vk_end_layout.chain;
    const WGPUStatus status = wgpuSharedTextureMemoryEndAccess(memory, texture, &end_state);
    if (status != WGPUStatus_Success) {
        return false;
    }

    for (size_t i = 0; i < end_state.fenceCount; ++i) {
        WGPUSharedFenceSyncFDExportInfo sync_info = WGPU_SHARED_FENCE_SYNC_FD_EXPORT_INFO_INIT;
        WGPUSharedFenceExportInfo export_info = WGPU_SHARED_FENCE_EXPORT_INFO_INIT;
        export_info.nextInChain = &sync_info.chain;
        wgpuSharedFenceExportInfo(end_state.fences[i], &export_info);
        if (export_info.type == WGPUSharedFenceType_SyncFD && sync_info.handle >= 0) {
            // ExportInfo returns a borrowed FD owned by the SharedFence; FreeMembers closes it.
            struct pollfd pfd = { .fd = sync_info.handle, .events = POLLIN };
            (void)poll(&pfd, 1, 100);
        }
    }
    wgpuSharedTextureMemoryEndAccessStateFreeMembers(end_state);
    return true;
#else
    (void)memory; (void)texture;
    return false;
#endif
}

void dnReleaseSharedTextureMemory(WGPUSharedTextureMemory memory) {
    if (memory != NULL) {
        wgpuSharedTextureMemoryRelease(memory);
    }
}

uint32_t dnQueryVulkanDmaBufModifiers(
    WGPUDevice device,
    WGPUTextureFormat format,
    uint64_t* out_modifiers,
    uint32_t max_modifiers) {
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
    (void)device;
    if (out_modifiers == NULL || max_modifiers == 0) return 0;

    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    if (format == WGPUTextureFormat_BGRA8Unorm) {
        vk_format = VK_FORMAT_B8G8R8A8_UNORM;
    } else if (format == WGPUTextureFormat_RGBA8Unorm) {
        vk_format = VK_FORMAT_R8G8B8A8_UNORM;
    } else {
        return 0;
    }

    void* vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (vk_lib == NULL) return 0;

    PFN_vkGetInstanceProcAddr get_ipa =
        (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
    if (get_ipa == NULL) {
        dlclose(vk_lib);
        return 0;
    }

    PFN_vkCreateInstance create_inst =
        (PFN_vkCreateInstance)get_ipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (create_inst == NULL) {
        dlclose(vk_lib);
        return 0;
    }

    VkApplicationInfo app_info = {0};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo inst_info = {0};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.pApplicationInfo = &app_info;

    VkInstance instance = VK_NULL_HANDLE;
    if (create_inst(&inst_info, NULL, &instance) != VK_SUCCESS || instance == VK_NULL_HANDLE) {
        dlclose(vk_lib);
        return 0;
    }

    PFN_vkDestroyInstance destroy_inst =
        (PFN_vkDestroyInstance)get_ipa(instance, "vkDestroyInstance");
    PFN_vkEnumeratePhysicalDevices enum_phys =
        (PFN_vkEnumeratePhysicalDevices)get_ipa(instance, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties get_props =
        (PFN_vkGetPhysicalDeviceProperties)get_ipa(instance, "vkGetPhysicalDeviceProperties");
    PFN_vkGetPhysicalDeviceFormatProperties2 get_fmt_props2 =
        (PFN_vkGetPhysicalDeviceFormatProperties2)get_ipa(
            instance, "vkGetPhysicalDeviceFormatProperties2");
    PFN_vkGetPhysicalDeviceImageFormatProperties2 get_img_props2 =
        (PFN_vkGetPhysicalDeviceImageFormatProperties2)get_ipa(
            instance, "vkGetPhysicalDeviceImageFormatProperties2");

    uint32_t written = 0;
    if (enum_phys != NULL && get_props != NULL &&
        get_fmt_props2 != NULL && get_img_props2 != NULL) {
        uint32_t dev_count = 0;
        if (enum_phys(instance, &dev_count, NULL) == VK_SUCCESS && dev_count > 0) {
            if (dev_count > 16) dev_count = 16;
            VkPhysicalDevice phys_devs[16] = {0};
            if (enum_phys(instance, &dev_count, phys_devs) == VK_SUCCESS && dev_count > 0) {
                VkPhysicalDevice chosen = phys_devs[0];
                for (uint32_t i = 0; i < dev_count; ++i) {
                    VkPhysicalDeviceProperties props = {0};
                    get_props(phys_devs[i], &props);
                    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                        props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                        chosen = phys_devs[i];
                        break;
                    }
                }

                VkDrmFormatModifierPropertiesListEXT mod_list = {0};
                mod_list.sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT;
                VkFormatProperties2 fmt_props2 = {0};
                fmt_props2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
                fmt_props2.pNext = &mod_list;
                get_fmt_props2(chosen, vk_format, &fmt_props2);

                uint32_t count = mod_list.drmFormatModifierCount;
                if (count > DMABUF_MAX_MODIFIERS) count = DMABUF_MAX_MODIFIERS;
                if (count > 0) {
                    VkDrmFormatModifierPropertiesEXT mod_props[DMABUF_MAX_MODIFIERS] = {0};
                    mod_list.drmFormatModifierCount = count;
                    mod_list.pDrmFormatModifierProperties = mod_props;
                    get_fmt_props2(chosen, vk_format, &fmt_props2);

                    for (uint32_t i = 0; i < count && written < max_modifiers; ++i) {
                        const VkDrmFormatModifierPropertiesEXT* prop = &mod_props[i];
                        if ((prop->drmFormatModifierTilingFeatures &
                             VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
                            continue;
                        }
                        if (prop->drmFormatModifierPlaneCount == 0 ||
                            prop->drmFormatModifierPlaneCount > DMABUF_MAX_PLANES) {
                            continue;
                        }

                        VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {0};
                        mod_info.sType =
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT;
                        mod_info.drmFormatModifier = prop->drmFormatModifier;
                        mod_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

                        VkPhysicalDeviceExternalImageFormatInfo ext_info = {0};
                        ext_info.sType =
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
                        ext_info.pNext = &mod_info;
                        ext_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

                        VkPhysicalDeviceImageFormatInfo2 img_info = {0};
                        img_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
                        img_info.pNext = &ext_info;
                        img_info.format = vk_format;
                        img_info.type = VK_IMAGE_TYPE_2D;
                        img_info.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
                        img_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;

                        VkExternalImageFormatProperties ext_props = {0};
                        ext_props.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
                        VkImageFormatProperties2 img_props = {0};
                        img_props.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
                        img_props.pNext = &ext_props;

                        if (get_img_props2(chosen, &img_info, &img_props) != VK_SUCCESS) continue;
                        if ((ext_props.externalMemoryProperties.externalMemoryFeatures &
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0) {
                            continue;
                        }

                        out_modifiers[written] = prop->drmFormatModifier;
                        written += 1;
                    }
                }
            }
        }
    }

    if (destroy_inst != NULL) {
        destroy_inst(instance, NULL);
    }
    dlclose(vk_lib);
    return written;
#else
    (void)device; (void)format; (void)out_modifiers; (void)max_modifiers;
    return 0;
#endif
}
