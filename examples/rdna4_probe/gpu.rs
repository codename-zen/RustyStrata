//! The little Vulkan the probes need. Buffers and pipelines live until the program ends.
use anyhow::Context;
use ash::vk;
use std::time::{Duration, Instant};

pub const STORAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw());
/// Memory property flags: 1 device-local, 2 host-visible, 4 host-coherent, 8 host-cached, 0xc0 not cached by an AMD GPU.
pub const VRAM: u32 = 1;
pub const HOST: u32 = 0xe;
pub const BAR: u32 = 7;
pub const BAR_COHERENT: u32 = 0xc7;
pub const HOST_COHERENT: u32 = 0xce;

pub struct Mem { pub buf: vk::Buffer, pub addr: u64, pub ptr: *mut u8 }

/// One submission: when it was handed over, seen as done, and its timestamps in seconds on the same clock (without
/// calibrated timestamps, seconds from the first one).
pub struct Run { pub submit: f64, pub seen: f64, pub stamps: Vec<f64> }
impl Run { pub fn gpu(&self) -> f64 { self.stamps.last().unwrap() - self.stamps[0] } }

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    pub dev: ash::Device,
    pub amd: bool,
    pub family: u32,
    pub transfer: Option<(u32, vk::Queue)>,
    queue: vk::Queue,
    mem: vk::PhysicalDeviceMemoryProperties,
    tick_ns: f64,
    pub calibrated: Option<ash::khr::calibrated_timestamps::Device>,
    pub cond: Option<ash::ext::conditional_rendering::Device>,
    pub import: Option<ash::ext::external_memory_host::Device>,
    sg: (u32, u32),
    pub layout: vk::PipelineLayout,
    pools: [vk::CommandPool; 2],
    queries: vk::QueryPool,
    fence: vk::Fence,
    t0: Instant,
}

impl Gpu {
    pub fn new(graphics: bool, low: bool) -> anyhow::Result<Gpu> {
        let entry = unsafe { ash::Entry::load() }?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }?;
        let mut pds = unsafe { instance.enumerate_physical_devices() }?;
        let kind = |pd: &vk::PhysicalDevice| unsafe { instance.get_physical_device_properties(*pd) }.device_type;
        pds.sort_by_key(|pd| kind(pd) != vk::PhysicalDeviceType::DISCRETE_GPU);
        let pd = *pds.first().context("no Vulkan device")?;
        let p = unsafe { instance.get_physical_device_properties(pd) };
        let name = p.device_name_as_c_str()?.to_string_lossy().into_owned();
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut drv)) };
        let qfs = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let has_q = |f: vk::QueueFlags| move |q: &vk::QueueFamilyProperties| q.queue_flags.contains(f);
        let g = vk::QueueFlags::GRAPHICS;
        let family = qfs.iter().position(|q| has_q(vk::QueueFlags::COMPUTE)(q) && q.queue_flags.contains(g) == graphics)
            .or_else(|| qfs.iter().position(has_q(vk::QueueFlags::COMPUTE))).context("no compute queue")? as u32;
        let tf = qfs.iter().position(|q| has_q(vk::QueueFlags::TRANSFER)(q) && !q.queue_flags.intersects(g | vk::QueueFlags::COMPUTE)).map(|i| i as u32);
        let found = unsafe { instance.enumerate_device_extension_properties(pd) }?;
        let has = |n: &std::ffi::CStr| found.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let (cal, cond, import, coherent, prio) = (has(ash::khr::calibrated_timestamps::NAME), has(ash::ext::conditional_rendering::NAME),
            has(ash::ext::external_memory_host::NAME), has(ash::amd::device_coherent_memory::NAME), low && has(ash::khr::global_priority::NAME));
        let info = vk::PhysicalDeviceExternalBufferInfo::default().usage(vk::BufferUsageFlags::TRANSFER_SRC).handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut ext = vk::ExternalBufferProperties::default();
        unsafe { instance.get_physical_device_external_buffer_properties(pd, &info, &mut ext) };
        let import = import && ext.external_memory_properties.external_memory_features.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE);
        let exts: Vec<_> = [(cal, ash::khr::calibrated_timestamps::NAME), (cond, ash::ext::conditional_rendering::NAME), (import, ash::ext::external_memory_host::NAME),
            (coherent, ash::amd::device_coherent_memory::NAME), (prio, ash::khr::global_priority::NAME)].iter().filter(|e| e.0).map(|e| e.1.as_ptr()).collect();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true).host_query_reset(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true).maintenance4(true).subgroup_size_control(true).compute_full_subgroups(true);
        let mut fcond = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        let mut fcoh = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default().device_coherent_memory(true);
        let one = [1.0];
        let mut lowest = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(vk::QueueGlobalPriorityKHR::LOW);
        let mut qi: Vec<_> = [Some(family), tf].into_iter().flatten().map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&one)).collect();
        if prio { qi[0] = qi[0].push_next(&mut lowest); }
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_extension_names(&exts).push_next(&mut f12).push_next(&mut f13);
        if cond { info = info.push_next(&mut fcond); }
        if coherent { info = info.push_next(&mut fcoh); }
        let dev = match unsafe { instance.create_device(pd, &info, None) } {
            Err(e) if prio => { println!("no low priority ({e}): normal instead"); return Gpu::new(graphics, false); }
            r => r?,
        };
        let queue = unsafe { dev.get_device_queue(family, 0) };
        let transfer = tf.map(|f| (f, unsafe { dev.get_device_queue(f, 0) }));
        let pool = |f| unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(f), None) };
        let pools = [pool(family)?, pool(tf.unwrap_or(family))?];
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None) }?;
        let queries = unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(64), None) }?;
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        println!("{name}, driver {}, {} queue{}", drv.driver_info_as_c_str()?.to_string_lossy(), if graphics { "graphics" } else { "compute" }, if prio { " at low priority" } else { "" });
        Ok(Gpu {
            mem: unsafe { instance.get_physical_device_memory_properties(pd) }, tick_ns: p.limits.timestamp_period.into(), amd: p.vendor_id == 0x1002,
            calibrated: cal.then(|| ash::khr::calibrated_timestamps::Device::new(&instance, &dev)),
            cond: cond.then(|| ash::ext::conditional_rendering::Device::new(&instance, &dev)),
            import: import.then(|| ash::ext::external_memory_host::Device::new(&instance, &dev)),
            sg: (sg.min_subgroup_size, sg.max_subgroup_size), _entry: entry, instance, pd, dev, family, transfer, queue, layout, pools, queries, fence, t0: Instant::now(),
        })
    }

    /// The first memory type of `bits` with exactly the property flags `want`; for `VRAM` and `HOST` any that has
    /// them, on a driver without the exact one (a CPU one).
    pub fn memory_type(&self, want: u32, bits: u32) -> Option<u32> {
        let flags = |i: u32| self.mem.memory_types[i as usize].property_flags.as_raw();
        let mut types = (0..self.mem.memory_type_count).filter(|&i| bits & 1 << i != 0);
        types.clone().find(|&i| flags(i) == want).or_else(|| types.find(|&i| flags(i) & want == want))
    }

    /// This program's use and budget of each heap (`VK_EXT_memory_budget`).
    pub fn budgets(&self) -> String {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pd, &mut p) };
        (0..self.mem.memory_heap_count as usize).map(|h| {
            let card = self.mem.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            format!("{} heap {h} uses {} of a budget of {} MB, ", if card { "card" } else { "RAM" }, b.heap_usage[h] >> 20, b.heap_budget[h] >> 20)
        }).collect()
    }

    pub fn now(&self) -> f64 { self.t0.elapsed().as_secs_f64() }

    /// A buffer in the first memory type with exactly the property flags `want`; `None` when there is no such type.
    pub fn mem(&self, bytes: usize, usage: vk::BufferUsageFlags, want: u32) -> anyhow::Result<Option<Mem>> {
        let Some(ty) = (0..self.mem.memory_type_count).find(|&i| self.mem.memory_types[i as usize].property_flags.as_raw() == want) else { return Ok(None) };
        let fams = [self.family, self.transfer.map_or(self.family, |t| t.0)];
        let mut bi = vk::BufferCreateInfo::default().size(bytes as u64).usage(usage);
        if fams[0] != fams[1] { bi = bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&fams); }
        let buf = unsafe { self.dev.create_buffer(&bi, None) }?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        if req.memory_type_bits & 1 << ty == 0 { return Ok(None); }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let m = unsafe { self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags), None) }?;
        unsafe { self.dev.bind_buffer_memory(buf, m, 0) }?;
        let ptr = if want & 2 != 0 { unsafe { self.dev.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?.cast() } else { std::ptr::null_mut() };
        let addr = if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) { unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) } } else { 0 };
        Ok(Some(Mem { buf, addr, ptr }))
    }

    /// Device memory, or on a driver with no plain device-local type (a CPU one) the first type there is.
    pub fn vram(&self, bytes: usize, usage: vk::BufferUsageFlags) -> anyhow::Result<Mem> {
        if let Some(m) = self.mem(bytes, usage, VRAM)? { return Ok(m); }
        self.mem(bytes, usage, self.mem.memory_types[0].property_flags.as_raw())?.context("no memory type for a buffer")
    }

    /// Memory the CPU reads fast.
    pub fn host(&self, bytes: usize, usage: vk::BufferUsageFlags) -> anyhow::Result<Mem> {
        match self.mem(bytes, usage, HOST)? { Some(m) => Ok(m), None => self.vram(bytes, usage) }
    }

    /// `lanes`: the subgroup size to ask for, where the device has it.
    pub fn pipeline(&self, spv: &[u8], spec: &[u32], lanes: u32) -> anyhow::Result<vk::Pipeline> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
        let map: Vec<_> = (0..spec.len() as u32).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4)).collect();
        let data: Vec<u8> = spec.iter().flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&map).data(&data);
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(lanes);
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&si);
        if (self.sg.0..=self.sg.1).contains(&lanes) { stage = stage.push_next(&mut size); }
        let r = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)], None) };
        unsafe { self.dev.destroy_shader_module(m, None) };
        Ok(r.map_err(|e| e.1)?[0])
    }

    /// Bind, push and dispatch `groups` workgroups.
    pub fn dispatch(&self, cb: vk::CommandBuffer, p: vk::Pipeline, ptrs: &[u64], vals: &[u32], groups: u32) {
        let pc: Vec<u8> = ptrs.iter().flat_map(|v| v.to_le_bytes()).chain(vals.iter().flat_map(|v| v.to_le_bytes())).collect();
        unsafe {
            self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            self.dev.cmd_dispatch(cb, groups, 1, 1);
        }
    }

    pub fn stamp(&self, cb: vk::CommandBuffer, i: u32) { unsafe { self.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.queries, i) } }

    /// Everything before, for everything after: what separates two probes, not what is measured.
    pub fn full(&self, cb: vk::CommandBuffer) {
        let all = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let m = [vk::MemoryBarrier::default().src_access_mask(all).dst_access_mask(all)];
        unsafe { self.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &m, &[], &[]) }
    }

    /// Records `f`, which writes timestamps 0 and 1, runs it and waits: polling the fence, or `sleep`ing in the driver.
    pub fn run(&self, on_transfer: bool, sleep: bool, f: impl FnOnce(vk::CommandBuffer)) -> anyhow::Result<Run> { self.run_with(on_transfer, sleep, f, || Ok(())) }

    /// `run` with `host` running on this thread right after the submission.
    pub fn run_with(&self, on_transfer: bool, sleep: bool, f: impl FnOnce(vk::CommandBuffer), host: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<Run> {
        let i = on_transfer as usize;
        let queue = if on_transfer { self.transfer.context("no transfer queue")?.1 } else { self.queue };
        unsafe {
            self.dev.reset_command_pool(self.pools[i], vk::CommandPoolResetFlags::empty())?;
            self.dev.reset_query_pool(self.queries, 0, 64);
            let cb = self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pools[i]).command_buffer_count(1))?[0];
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            f(cb);
            self.dev.end_command_buffer(cb)?;
            let submit = self.now();
            self.dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], self.fence)?;
            let answered = host();
            let t = Instant::now();
            while !self.dev.get_fence_status(self.fence)? {
                if t.elapsed() > Duration::from_secs(8) {
                    // Nothing that follows could be trusted, and the work may still run: the driver ends it with the process.
                    println!("the GPU did not finish in 8 s: stopped");
                    std::process::exit(3);
                }
                if sleep { let _ = self.dev.wait_for_fences(&[self.fence], true, 1_000_000_000); } else { std::hint::spin_loop(); }
            }
            let seen = self.now();
            self.dev.reset_fences(&[self.fence])?;
            answered?;
            let mut t = [0u64; 2];
            self.dev.get_query_pool_results(self.queries, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
            let base = self.calibrated.as_ref().and_then(|c| {
                let info = [vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE)];
                let (a, r, b) = (self.now(), c.get_calibrated_timestamps(&info), self.now());
                r.ok().map(|(v, _)| (v[0], (a + b) / 2.0))
            }).unwrap_or((t[0], 0.0));
            let stamps = t.iter().map(|&v| base.1 + (v as f64 - base.0 as f64) * self.tick_ns * 1e-9).collect();
            Ok(Run { submit, seen, stamps })
        }
    }
}
