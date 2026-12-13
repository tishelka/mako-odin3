
#include <fcntl.h>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <string>

extern char** environ;
#include <cmath>
#include <cstdlib>
#include <poll.h>
// SPDX-License-Identifier: GPL-3.0-or-later
// Odin 3 experimental native FG host.

#include "runtime.hpp"
#include "mako_fg_protocol.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <sys/socket.h>
#include <unistd.h>

using namespace mako::backend::fg_host;
using namespace Bloodframe::Mako;

namespace {

struct Vulkan {
    VkInstance instance{};
    std::vector<VkPhysicalDevice> devices;

    Vulkan() {
        check(volkInitialize(), "volkInitialize");

        VkApplicationInfo app{
            VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Odin FG Host";
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ci{
            VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;

        check(vkCreateInstance(&ci, nullptr, &instance),
              "vkCreateInstance");

        volkLoadInstance(instance);

        uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(
            instance, &count, nullptr), "GPU count");

        devices.resize(count);

        check(vkEnumeratePhysicalDevices(
            instance, &count, devices.data()), "GPU list");

        devices.resize(count);

        if (devices.empty())
            throw std::runtime_error("No Vulkan GPU");
    }

    ~Vulkan() {
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }
};

GpuInfo gpuInfo(VkPhysicalDevice gpu, int index) {
    VkPhysicalDeviceIDProperties id{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};

    VkPhysicalDeviceProperties2 props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};

    props.pNext = &id;
    vkGetPhysicalDeviceProperties2(gpu, &props);

    GpuInfo info{};
    info.index = index;
    info.vendor = props.properties.vendorID;
    info.id = props.properties.deviceID;

    std::snprintf(info.name, sizeof(info.name),
                  "%s", props.properties.deviceName);

    std::memcpy(info.driverUuid, id.driverUUID, 16);
    std::memcpy(info.deviceUuid, id.deviceUUID, 16);

    return info;
}

void probeImage(VkPhysicalDevice gpu,
                const char* name,
                VkImageUsageFlags usage) {
    VkPhysicalDeviceExternalImageFormatInfo external{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO};

    external.handleType =
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkPhysicalDeviceImageFormatInfo2 input{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};

    input.pNext = &external;
    input.format = VK_FORMAT_R8G8B8A8_UNORM;
    input.type = VK_IMAGE_TYPE_2D;
    input.tiling = VK_IMAGE_TILING_OPTIMAL;
    input.usage = usage;

    VkExternalImageFormatProperties shared{
        VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};

    VkImageFormatProperties2 output{
        VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};

    output.pNext = &shared;

    VkResult result = vkGetPhysicalDeviceImageFormatProperties2(
        gpu, &input, &output);

    auto flags = shared.externalMemoryProperties
                       .externalMemoryFeatures;

    std::cerr << "ODIN_EXTERNAL_IMAGE"
              << " type=" << name
              << " result=" << result
              << " importable="
              << bool(flags & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)
              << " exportable="
              << bool(flags & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT)
              << " dedicated_only="
              << bool(flags & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT)
              << '\n';
}

void probe(VkPhysicalDevice gpu) {
    VkPhysicalDeviceVulkan12Features v12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};

    VkPhysicalDeviceFeatures2 features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};

    features.pNext = &v12;
    vkGetPhysicalDeviceFeatures2(gpu, &features);

    uint32_t count = 0;
    check(vkEnumerateDeviceExtensionProperties(
        gpu, nullptr, &count, nullptr), "extension count");

    std::vector<VkExtensionProperties> extensions(count);

    check(vkEnumerateDeviceExtensionProperties(
        gpu, nullptr, &count, extensions.data()), "extension list");

    auto has = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(),
            [&](const auto& e) {
                return std::strcmp(e.extensionName, name) == 0;
            });
    };

    std::cerr << "ODIN_FEATURES"
              << " timeline=" << v12.timelineSemaphore
              << " fp16=" << v12.shaderFloat16
              << " memory_fd="
              << has("VK_KHR_external_memory_fd")
              << " semaphore_fd="
              << has("VK_KHR_external_semaphore_fd")
              << '\n';

    VkSemaphoreTypeCreateInfo type{
        VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};

    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;

    VkPhysicalDeviceExternalSemaphoreInfo semInfo{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};

    semInfo.pNext = &type;
    semInfo.handleType =
        VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;

    VkExternalSemaphoreProperties semProps{
        VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};

    vkGetPhysicalDeviceExternalSemaphoreProperties(
        gpu, &semInfo, &semProps);

    std::cerr << "ODIN_EXTERNAL_TIMELINE"
              << " importable="
              << bool(semProps.externalSemaphoreFeatures &
                      VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT)
              << " exportable="
              << bool(semProps.externalSemaphoreFeatures &
                      VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT)
              << '\n';

    probeImage(gpu, "renderer-source",
        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT);

    probeImage(gpu, "renderer-output",
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT);

    probeImage(gpu, "storage-output",
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT);
}

void sendReply(int socket, const Reply& reply) {
    if (send(socket, &reply, sizeof(reply), MSG_NOSIGNAL)
            != sizeof(reply))
        throw std::runtime_error("Protocol send failed");
}

void refuse(int socket, const char* message) {
    Reply reply{};
    reply.failed = 1;

    std::snprintf(reply.text, sizeof(reply.text),
                  "%s", message);

    sendReply(socket, reply);
}

struct Descriptors {
    std::vector<int> values;

    ~Descriptors() {
        for (int fd : values)
            if (fd >= 0) close(fd);
    }
};


// ODIN_EXTERNAL_IMPORT

struct LogicalDevice {
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t family{};

    LogicalDevice(VkPhysicalDevice gpu, bool half)
        : physical(gpu) {

        uint32_t count=0;

        vkGetPhysicalDeviceQueueFamilyProperties(
            gpu,&count,nullptr);

        std::vector<VkQueueFamilyProperties> queues(count);

        vkGetPhysicalDeviceQueueFamilyProperties(
            gpu,&count,queues.data());

        bool found=false;

        for(uint32_t i=0;i<count;++i) {
            if(queues[i].queueCount &&
               (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                family=i;
                found=true;
                break;
            }
        }

        if(!found)
            throw std::runtime_error("No compute queue");

        VkPhysicalDeviceVulkan12Features supported{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};

        VkPhysicalDeviceFeatures2 features{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};

        features.pNext=&supported;
        vkGetPhysicalDeviceFeatures2(gpu,&features);

        if(!supported.timelineSemaphore)
            throw std::runtime_error("Timeline unsupported");

        if(half && !supported.shaderFloat16)
            throw std::runtime_error("FP16 unsupported");

        VkPhysicalDeviceVulkan12Features enabled{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};

        enabled.timelineSemaphore=VK_TRUE;
        enabled.shaderFloat16=half?VK_TRUE:VK_FALSE;

        float priority=1.f;

        VkDeviceQueueCreateInfo qi{
            VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};

        qi.queueFamilyIndex=family;
        qi.queueCount=1;
        qi.pQueuePriorities=&priority;

        const char* extensions[]={
            VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
            VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME
        };

        VkDeviceCreateInfo ci{
            VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};

        ci.pNext=&enabled;
        ci.queueCreateInfoCount=1;
        ci.pQueueCreateInfos=&qi;
        ci.enabledExtensionCount=2;
        ci.ppEnabledExtensionNames=extensions;

        check(vkCreateDevice(gpu,&ci,nullptr,&device),
              "ODIN logical device");

        volkLoadDevice(device);

        vkGetDeviceQueue(device,family,0,&queue);

        std::cerr<<"ODIN_DEVICE_OK"
                 <<" queue_family="<<family
                 <<" fp16="<<half
                 <<'\n';
    }

    ~LogicalDevice() {
        if(device)
            vkDestroyDevice(device,nullptr);
    }

    LogicalDevice(const LogicalDevice&)=delete;
    LogicalDevice& operator=(const LogicalDevice&)=delete;
};

struct ImportedImage {
    VkDevice device{};
    VkImage image{};
    VkDeviceMemory memory{};
    VkImageView view{};

    explicit ImportedImage(VkDevice d):device(d) {}

    ~ImportedImage() {
        if(view) vkDestroyImageView(device,view,nullptr);
        if(image) vkDestroyImage(device,image,nullptr);
        if(memory) vkFreeMemory(device,memory,nullptr);
    }

    void load(LogicalDevice& gpu,
              uint32_t width,uint32_t height,
              VkImageUsageFlags usage,
              int& fd,const char* label) {

        VkExternalMemoryImageCreateInfo ext{
            VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};

        ext.handleTypes=
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

        VkImageCreateInfo ci{
            VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};

        ci.pNext=&ext;
        ci.imageType=VK_IMAGE_TYPE_2D;
        ci.format=VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent={width,height,1};
        ci.mipLevels=1;
        ci.arrayLayers=1;
        ci.samples=VK_SAMPLE_COUNT_1_BIT;
        ci.tiling=VK_IMAGE_TILING_OPTIMAL;
        ci.usage=usage;
        ci.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;

        check(vkCreateImage(device,&ci,nullptr,&image),
              "ODIN external image");

        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device,image,&req);

        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(
            gpu.physical,&props);

        uint32_t type=UINT32_MAX;

        // Same device-local memory selection as MAKO 5.5.
        for(uint32_t i=0;i<props.memoryTypeCount;++i) {
            if((req.memoryTypeBits & (1u<<i)) &&
               (props.memoryTypes[i].propertyFlags &
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                type=i;
                break;
            }
        }

        if(type==UINT32_MAX)
            throw std::runtime_error("No external memory type");

        VkMemoryDedicatedAllocateInfo dedicated{
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};

        dedicated.image=image;

        VkImportMemoryFdInfoKHR import{
            VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};

        import.pNext=&dedicated;
        import.handleType=
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        import.fd=fd;

        VkMemoryAllocateInfo allocation{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};

        allocation.pNext=&import;
        allocation.allocationSize=req.size;
        allocation.memoryTypeIndex=type;

        check(vkAllocateMemory(
            device,&allocation,nullptr,&memory),
            "ODIN import memory");

        // Vulkan owns the FD after successful import.
        fd=-1;

        check(vkBindImageMemory(device,image,memory,0),
              "ODIN bind external memory");

        VkImageViewCreateInfo vi{
            VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};

        vi.image=image;
        vi.viewType=VK_IMAGE_VIEW_TYPE_2D;
        vi.format=VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange={
            VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};

        check(vkCreateImageView(
            device,&vi,nullptr,&view),
            "ODIN external image view");

        std::cerr<<"ODIN_IMPORT_IMAGE_OK"
                 <<" name="<<label
                 <<" width="<<width
                 <<" height="<<height
                 <<" bytes="<<req.size
                 <<" memory_type="<<type
                 <<" usage="<<usage
                 <<'\n';
    }
};

struct ImportedTimeline {
    VkDevice device{};
    VkSemaphore semaphore{};

    explicit ImportedTimeline(VkDevice d):device(d) {}

    ~ImportedTimeline() {
        if(semaphore)
            vkDestroySemaphore(device,semaphore,nullptr);
    }

    void load(int& fd) {
        VkSemaphoreTypeCreateInfo type{
            VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};

        type.semaphoreType=VK_SEMAPHORE_TYPE_TIMELINE;
        type.initialValue=0;

        VkSemaphoreCreateInfo ci{
            VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};

        ci.pNext=&type;

        check(vkCreateSemaphore(
            device,&ci,nullptr,&semaphore),
            "ODIN timeline create");

        VkImportSemaphoreFdInfoKHR import{
            VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};

        import.semaphore=semaphore;
        import.handleType=
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        import.fd=fd;

        check(vkImportSemaphoreFdKHR(device,&import),
              "ODIN timeline import");

        fd=-1;

        uint64_t value=0;

        check(vkGetSemaphoreCounterValue(
            device,semaphore,&value),
            "ODIN timeline counter");

        std::cerr<<"ODIN_IMPORT_TIMELINE_OK"
                 <<" initial_value="<<value
                 <<'\n';
    }
};

void importResources(Vulkan& vk,
                     const Request& req,
                     Descriptors& fds,
                     const Model& model) {

    const bool layerMode =
        std::getenv("ODIN_LAYER_EXPERIMENT") != nullptr;

    if (layerMode && !std::getenv("ODIN_ASYNC_SCHEDULE"))
        throw std::runtime_error("Odin Layer requires early Schedule ACK");

    if (!layerMode && !std::getenv("ODIN_BENCHMARK_ONLY"))
        throw std::runtime_error(
            "Stage 3 is restricted to the CLI benchmark");

    if (req.count != 1)
        throw std::runtime_error(
            "Stage 3 supports only 2x generation");


    if(req.device<0 ||
       size_t(req.device)>=vk.devices.size())
        throw std::runtime_error("Invalid GPU index");

    if(req.encoding!=0)
        throw std::runtime_error("Odin FG supports SDR8 only");

    if(!req.width || !req.height ||
       req.width>8192 || req.height>8192 ||
       uint64_t(req.width)*req.height>8294400)
        throw std::runtime_error("Unsupported image geometry");

    LogicalDevice gpu(
        vk.devices[req.device],req.half!=0);

    ImportedImage a(gpu.device),b(gpu.device);

    constexpr VkImageUsageFlags inputUsage=
        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT;

    constexpr VkImageUsageFlags outputUsage=
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT;

    a.load(gpu,req.width,req.height,
           inputUsage,fds.values[1],"source-a");

    b.load(gpu,req.width,req.height,
           inputUsage,fds.values[2],"source-b");

    ImportedTimeline timeline(gpu.device);
    timeline.load(fds.values[3]);

    std::vector<std::unique_ptr<ImportedImage>> outputs;

    for(uint32_t i=0;i<req.count;++i) {
        auto image=std::make_unique<ImportedImage>(
            gpu.device);

        image->load(gpu,req.width,req.height,
                    outputUsage,fds.values[i+4],"output");

        outputs.push_back(std::move(image));
    }


    Options options;
    options.flow=req.flow;
    options.half=req.half!=0;
    options.performance=false;
    options.overlayMask=true;
    options.syncFd=false;

    std::array<Frame,2> inputs{{
        {a.image,a.view},
        {b.image,b.view}
    }};

    std::array<Frame,1> frames{{
        {outputs[0]->image,outputs[0]->view}
    }};

    Runtime runtime(
        gpu.physical,gpu.device,gpu.queue,gpu.family,
        model,req.width,req.height,inputs,frames,options);

    if(runtime.halfPrecision()!=options.half)
        throw std::runtime_error("Unexpected FP16 fallback");

    const int socket=fds.values[0];

    Reply opened{};
    opened.first=std::max(2u,uint32_t(
        std::ceil(double(req.width)*req.flow/8)));

    opened.second=std::max(2u,uint32_t(
        std::ceil(double(req.height)*req.flow/8)));

    uint64_t value=1;
    uint64_t batches=0;
    uint32_t current=0;
    bool generating=false;

    // Wait for the producer's timeline with a bounded timeout.
    auto waitTimeline=[&](uint64_t target) {
        VkSemaphoreWaitInfo wi{
            VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};

        wi.semaphoreCount=1;
        wi.pSemaphores=&timeline.semaphore;
        wi.pValues=&target;

        check(vkWaitSemaphores(
            gpu.device,&wi,1500000000ULL),
            "ODIN timeline wait");
    };

    // Establish GPU-side semaphore dependencies.
    auto submitTimeline=[&](uint64_t target,bool signal) {
        VkTimelineSemaphoreSubmitInfo ti{
            VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};

        VkSubmitInfo submit{
            VK_STRUCTURE_TYPE_SUBMIT_INFO};

        submit.pNext=&ti;

        VkPipelineStageFlags stage=
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

        if(signal) {
            ti.signalSemaphoreValueCount=1;
            ti.pSignalSemaphoreValues=&target;

            submit.signalSemaphoreCount=1;
            submit.pSignalSemaphores=&timeline.semaphore;
        } else {
            ti.waitSemaphoreValueCount=1;
            ti.pWaitSemaphoreValues=&target;

            submit.waitSemaphoreCount=1;
            submit.pWaitSemaphores=&timeline.semaphore;
            submit.pWaitDstStageMask=&stage;
        }

        check(vkQueueSubmit(
            gpu.queue,1,&submit,VK_NULL_HANDLE),
            "ODIN timeline queue submit");
    };

    // GENERAL layout at the external ownership boundary.
    auto transferOwnership=[&](VkCommandBuffer cmd,
                               bool acquire) {
        std::array<VkImageMemoryBarrier,3> barriers{};
        uint32_t barrierCount=0;

        std::array<VkImage,3> images{
            a.image,b.image,outputs[0]->image};

        for(size_t i=0;i<images.size();++i) {
            if(!generating && i!=current) continue;
            auto& barrier=barriers[barrierCount++];

            barrier.sType=
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;

            barrier.oldLayout=VK_IMAGE_LAYOUT_GENERAL;
            barrier.newLayout=VK_IMAGE_LAYOUT_GENERAL;

            VkAccessFlags access=i<2
                ? VK_ACCESS_SHADER_READ_BIT
                : VK_ACCESS_SHADER_WRITE_BIT;

            barrier.srcAccessMask=acquire?0:access;
            barrier.dstAccessMask=acquire?access:0;

            barrier.srcQueueFamilyIndex=acquire
                ? VK_QUEUE_FAMILY_EXTERNAL:gpu.family;

            barrier.dstQueueFamilyIndex=acquire
                ? gpu.family:VK_QUEUE_FAMILY_EXTERNAL;

            barrier.image=images[i];
            barrier.subresourceRange={
                VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
        }

        vkCmdPipelineBarrier(cmd,
            acquire?VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                   :VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,

            acquire?VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                   :VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,

            0,0,nullptr,0,nullptr,
            barrierCount,barriers.data());
    };

    auto acquire=[&](VkCommandBuffer cmd) {
        transferOwnership(cmd,true);
    };

    auto release=[&](VkCommandBuffer cmd) {
        transferOwnership(cmd,false);
    };

    std::cerr<<"ODIN_STAGE3_READY"
             <<" grid="<<opened.first<<"x"<<opened.second
             <<" fp16="<<runtime.halfPrecision()
             <<" outputs=1"
             <<'\n';

    if(layerMode)
        std::cerr<<"ODIN_LAYER_MODE: READY"<<'\n';

    sendReply(socket,opened);

    try {
        for(;;) {
            pollfd sockets[2]{
                {socket,POLLIN,0},
                {layerMode ? -1 : hostDescriptor,POLLIN,0}
            };

            int status;

            do {
                status=poll(sockets,2,-1);
            } while(status<0 && errno==EINTR);

            if(status<0)
                throw std::runtime_error("Context poll failed");

            if(sockets[1].revents)
                _exit(0);

            Request request{};
            ssize_t n=recv(socket,&request,sizeof(request),0);

            if(n==0) break;

            if(n!=sizeof(request))
                throw std::runtime_error("Invalid context request");

            if(request.op==Ready) {
                Reply ready{};
                ready.first=1;
                sendReply(socket,ready);
                continue;
            }


            if(request.op!=Schedule || request.count>1)
                throw std::runtime_error(
                    "Unsupported Schedule request");

            generating=request.count==1;



            if(generating) {
                float time=request.times[0];

                if(!std::isfinite(time) || time<=0 || time>=1)
                    throw std::runtime_error(
                        "Invalid interpolation time");
            }


            // ODIN_EARLY_ACK
            const bool earlyAck =
                std::getenv("ODIN_ASYNC_SCHEDULE") != nullptr;

            if(earlyAck) {
                sendReply(socket,Reply{});

                if(batches<3)
                    std::cerr<<"ODIN_EARLY_ACK"
                             <<" timeline="<<value
                             <<'\n';
            }

            waitTimeline(value);
            submitTimeline(value,false);

            std::span<const float> times{
                request.times,request.count};

            if(batches==0 && generating && !layerMode) {
                // Legacy CLI benchmark has both inputs ready.
                runtime.run(0,false,{},-1,acquire,{});
                runtime.run(1,true,times,-1,{},release);
                current=1;
            } else {
                // Game-style sequence starts in slot A.
                runtime.run(current,batches!=0,
                            times,-1,acquire,release);
            }

            if(generating) {
                submitTimeline(value+1,true);
                waitTimeline(value+1);
            } else {
                std::cerr<<"ODIN_HISTORY_OK"
                         <<" slot="<<current
                         <<" timeline="<<value
                         <<'\n';
            }

            value+=1+request.count;
            current=1-current;
            ++batches;


            if(batches<=3 || batches%500==0)
                std::cerr<<"ODIN_BATCH_OK"
                         <<" count="<<batches
                         <<" timeline="<<value-1
                         <<'\n';

            if(!earlyAck)
                sendReply(socket,Reply{});
        }

    } catch(const std::exception& e) {
        std::cerr<<"ODIN_SCHEDULE_FAILED: "
                 <<e.what()<<std::endl;

        // A broken timeline must not be reused.
        _exit(1);
    }

    std::cerr<<"ODIN_CONTEXT_CLOSED"
             <<" batches="<<batches
             <<'\n';


}


// ODIN_CONTEXT_WORKER

constexpr int workerFdBase=10;

std::string encodeRequest(const Request& req) {
    const char* hex="0123456789abcdef";

    const auto* data=
        reinterpret_cast<const unsigned char*>(&req);

    std::string result;
    result.reserve(sizeof(req)*2);

    for(size_t i=0;i<sizeof(req);++i) {
        result+=hex[data[i]>>4];
        result+=hex[data[i]&15];
    }

    return result;
}

Request decodeRequest(std::string_view input) {
    Request req{};

    if(input.size()!=sizeof(req)*2)
        throw std::runtime_error("Bad worker request size");

    auto digit=[](char c)->unsigned {
        if(c>='0' && c<='9') return c-'0';
        if(c>='a' && c<='f') return c-'a'+10;
        throw std::runtime_error("Bad worker request");
    };

    auto* data=
        reinterpret_cast<unsigned char*>(&req);

    for(size_t i=0;i<sizeof(req);++i)
        data[i]=static_cast<unsigned char>(
            (digit(input[2*i])<<4) |
             digit(input[2*i+1]));

    return req;
}

// Reap workers. Abnormal worker termination invalidates
// the control connection rather than silently losing
// an outstanding timeline signal.
void reapWorkers(int) {
    int saved=errno;
    int status=0;
    pid_t pid;

    while((pid=waitpid(-1,&status,WNOHANG))>0) {
        if(!WIFEXITED(status) || WEXITSTATUS(status)!=0)
            _exit(1);
    }

    errno=saved;
}

void spawnWorker(const Request& req,
                 Descriptors& fds,
                 const char* package) {

    if(req.count!=1 || fds.values.size()!=5)
        throw std::runtime_error("Worker requires 2x SDR context");

    Descriptors copies;

    for(int fd:fds.values) {
        int copy=fcntl(fd,F_DUPFD_CLOEXEC,64);

        if(copy<0)
            throw std::runtime_error("Worker FD duplication failed");

        copies.values.push_back(copy);
    }

    posix_spawn_file_actions_t actions;

    if(posix_spawn_file_actions_init(&actions)!=0)
        throw std::runtime_error("Worker spawn init failed");

    int rc=posix_spawn_file_actions_addclose(
        &actions,hostDescriptor);

    for(size_t i=0;i<copies.values.size() && rc==0;++i)
        rc=posix_spawn_file_actions_adddup2(
            &actions,copies.values[i],
            workerFdBase+int(i));

    std::string executable="/proc/self/exe";
    std::string mode="--context-worker";
    std::string modelPath=package;
    std::string encoded=encodeRequest(req);

    char* args[]={
        executable.data(),
        mode.data(),
        modelPath.data(),
        encoded.data(),
        nullptr
    };

    pid_t worker{};

    if(rc==0)
        rc=posix_spawn(
            &worker,executable.c_str(),
            &actions,nullptr,args,environ);

    posix_spawn_file_actions_destroy(&actions);

    if(rc!=0)
        throw std::runtime_error(
            std::string("Worker spawn failed: ")+
            std::strerror(rc));

    std::cerr<<"ODIN_CONTEXT_WORKER_SPAWN"
             <<" pid="<<worker
             <<" width="<<req.width
             <<" height="<<req.height
             <<'\n';
}

int workerMain(const char* package,
               std::string_view encoded) {

    const Request req=decodeRequest(encoded);

    if(req.count!=1)
        throw std::runtime_error("Invalid worker output count");

    Descriptors fds;

    for(size_t i=0;i<size_t(req.count)+4;++i)
        fds.values.push_back(workerFdBase+int(i));

    try {
        const auto model=readModel(package);

        Vulkan vk;

        std::cerr<<"ODIN_CONTEXT_WORKER_START"
                 <<" pid="<<getpid()
                 <<'\n';

        importResources(vk,req,fds,model);

        std::cerr<<"ODIN_CONTEXT_WORKER_EXIT"
                 <<" pid="<<getpid()
                 <<'\n';

        return 0;

    } catch(const std::exception& e) {
        std::cerr<<"ODIN_WORKER_OPEN_FAILED: "
                 <<e.what()<<'\n';

        refuse(fds.values[0],e.what());

        return 0;
    }
}

void serve(Vulkan& vk,const Model& model,const char* package) {
    for (;;) {
        Request req{};
        Descriptors fds;

        alignas(cmsghdr)
        char space[CMSG_SPACE(sizeof(int) *
                              (maxOutputs + 4))]{};

        iovec part{&req, sizeof(req)};
        msghdr msg{};
        msg.msg_iov = &part;
        msg.msg_iovlen = 1;
        msg.msg_control = space;
        msg.msg_controllen = sizeof(space);

        ssize_t received;

        do {
            received = recvmsg(hostDescriptor, &msg,
                               MSG_CMSG_CLOEXEC);
        } while (received < 0 && errno == EINTR);

        if (received <= 0) break;

        for (auto* c = CMSG_FIRSTHDR(&msg);
             c; c = CMSG_NXTHDR(&msg, c)) {

            if (c->cmsg_level == SOL_SOCKET &&
                c->cmsg_type == SCM_RIGHTS &&
                c->cmsg_len >= CMSG_LEN(0)) {

                size_t n =
                    (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);

                for (size_t i = 0; i < n; ++i) {
                    int fd;
                    std::memcpy(&fd,
                        CMSG_DATA(c) + i*sizeof(int),
                        sizeof(fd));
                    fds.values.push_back(fd);
                }
            }
        }

        if (received != sizeof(req) ||
            (msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)))
            throw std::runtime_error("Invalid protocol packet");

        Reply reply{};

        switch (req.op) {
        case Hello:
            reply.first = hostProtocol;
            reply.second = sizeof(Request);

            std::snprintf(reply.text, sizeof(reply.text),
                "Odin FG / Bloodframe 1.24 (benchmark)");

            std::cerr << "ODIN_HOST HELLO protocol="
                      << hostProtocol
                      << " request_size=" << sizeof(Request)
                      << '\n';

            sendReply(hostDescriptor, reply);
            break;

        case Devices: {
            size_t count = std::min<size_t>(
                vk.devices.size(), 8);

            reply.first = uint32_t(count);

            for (size_t i = 0; i < count; ++i) {
                auto info = gpuInfo(vk.devices[i], int(i));

                std::memcpy(reply.text + i*sizeof(info),
                            &info, sizeof(info));

                std::cerr << "ODIN_HOST GPU index="
                          << i << " name=" << info.name << '\n';
            }

            sendReply(hostDescriptor, reply);
            break;
        }

        case Supports:
            // First prototype supports SDR8 only.
            reply.first = req.encoding == 0;
            sendReply(hostDescriptor, reply);
            break;

        case Open:
            std::cerr << "ODIN_HOST OPEN"
                      << " width=" << req.width
                      << " height=" << req.height
                      << " encoding=" << req.encoding
                      << " flow=" << req.flow
                      << " half=" << req.half
                      << " period=" << req.period
                      << " outputs=" << req.count
                      << " received_fds=" << fds.values.size()
                      << " expected_fds=" << req.count + 4
                      << '\n';

            if (fds.values.empty())
                throw std::runtime_error("Missing context socket");

            if (req.count == 0 ||
                req.count > maxOutputs ||
                fds.values.size() != size_t(req.count) + 4) {
                refuse(fds.values[0],
                       "Invalid descriptor count");
                break;
            }


            try {
                if(std::getenv("ODIN_LAYER_EXPERIMENT"))
                    spawnWorker(req,fds,package);
                else
                    importResources(vk,req,fds,model);



            } catch(const std::exception& e) {
                std::cerr<<"ODIN_IMPORT_FAILED: "
                         <<e.what()<<'\n';

                refuse(fds.values[0],e.what());
            }

            break;

        default:
            refuse(hostDescriptor,
                   "Unsupported control operation");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if(argc==4 &&
           std::string_view(argv[1])=="--context-worker")
            return workerMain(argv[2],argv[3]);

        if (argc == 2 &&
            std::string_view(argv[1]) == "--probe") {

            Vulkan vk;

            for (size_t i = 0; i < vk.devices.size(); ++i) {
                auto info = gpuInfo(vk.devices[i], int(i));
                std::cerr << "ODIN_GPU " << info.name << '\n';
                probe(vk.devices[i]);
            }
            return 0;
        }

        if (argc != 2)
            throw std::runtime_error(
                "Expected MAKO FG 1.24 model directory");

        // The Renderer waits for the first process to exit.
        // Fork before loading Vulkan or creating driver threads.
        pid_t child = fork();

        if (child < 0)
            throw std::runtime_error("fork failed");

        if (child > 0) _exit(0);

        const auto model = readModel(argv[1]);

        std::cerr << "ODIN_HOST MODEL_OK weights="
                  << model.weights.size() << '\n';

        Vulkan vk;
        if(std::getenv("ODIN_LAYER_EXPERIMENT")) {
            struct sigaction action{};
            action.sa_handler=reapWorkers;
            sigemptyset(&action.sa_mask);
            action.sa_flags=SA_RESTART | SA_NOCLDSTOP;

            if(sigaction(SIGCHLD,&action,nullptr)!=0)
                throw std::runtime_error("Worker reaper failed");
        }

        serve(vk,model,argv[1]);

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "ODIN_HOST ERROR: "
                  << e.what() << '\n';
        return 1;
    }
}
