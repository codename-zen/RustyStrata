//! Temperature and power of an AMD card, from the driver's ADL library. Calls, structs and sensor numbers from
//! AMD's display-library repository (adl_structures.h, adl_defines.h and Sample/Overdrive8, SDK 18.1).
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};

const OK: c_int = 0;
const MAX_PATH: usize = 256;
const MAX_SENSORS: usize = 256;
const SAMPLE_MS: c_int = 1000;

const TEMPERATURE_EDGE: usize = 8;
const ASIC_POWER: usize = 23;
const BOARD_POWER: usize = 73;

#[repr(C)]
struct AdapterInfo {
    size: c_int,
    index: c_int,
    udid: [c_char; MAX_PATH],
    bus: c_int,
    device: c_int,
    function: c_int,
    vendor: c_int,
    name: [c_char; MAX_PATH],
    display: [c_char; MAX_PATH],
    present: c_int,
    exist: c_int,
    driver_path: [c_char; MAX_PATH],
    driver_path_ext: [c_char; MAX_PATH],
    pnp: [c_char; MAX_PATH],
    os_display_index: c_int,
}

#[repr(C)]
struct Output {
    size: c_int,
    sensors: [[c_int; 2]; MAX_SENSORS],
}

type Context = *mut c_void;
type Alloc = extern "system" fn(c_int) -> *mut c_void;
type Read = unsafe extern "C" fn(Context, c_int, c_int, *mut c_int, *mut *mut c_void, *mut Output) -> c_int;

unsafe extern "C" {
    fn malloc(n: usize) -> *mut c_void;
    fn free(p: *mut c_void);
}
extern "system" fn alloc(n: c_int) -> *mut c_void {
    unsafe { malloc(n.max(0) as usize) }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Sensors {
    pub temperature: Option<f64>,
    pub power: Option<f64>,
}

pub struct Adl {
    lib: Library,
    context: Context,
    adapter: c_int,
    device: c_uint,
    memory: *mut c_void,
    /// Every sensor of the card: the driver fills in only the first one of a shorter list (RX 9070 XT).
    sensors: Vec<c_int>,
    read: Read,
}

impl Adl {
    /// The card called `name`, or `None` when the driver has no sensors to read for it.
    pub fn open(name: &str) -> Option<Adl> {
        unsafe {
            let lib = Library::new("atiadlxx.dll").ok()?;
            macro_rules! call {
                ($lib:expr, $name:literal, ($($t:ty),*), $($v:expr),*) => {
                    $lib.get::<unsafe extern "C" fn($($t),*) -> c_int>($name).ok()?($($v),*) == OK
                };
            }
            let read = *lib.get::<Read>(b"ADL2_Overdrive8_PMLog_ShareMemory_Read\0").ok()?;
            let mut context: Context = std::ptr::null_mut();
            if !call!(lib, b"ADL2_Main_Control_Create\0", (Alloc, c_int, *mut Context), alloc, 1, &mut context) { return None; }
            let mut adl = Adl { read, context, adapter: 0, device: 0, memory: std::ptr::null_mut(), sensors: Vec::new(), lib };

            let mut n = 0;
            if !call!(adl.lib, b"ADL2_Adapter_NumberOfAdapters_Get\0", (Context, *mut c_int), context, &mut n) || n <= 0 { return None; }
            let mut list: Vec<AdapterInfo> = (0..n).map(|_| std::mem::zeroed()).collect();
            let bytes = size_of_val(&list[..]) as c_int;
            if !call!(adl.lib, b"ADL2_Adapter_AdapterInfo_Get\0", (Context, *mut AdapterInfo, c_int), context, list.as_mut_ptr(), bytes) { return None; }
            adl.adapter = list.iter().find(|a| a.present != 0 && CStr::from_ptr(a.name.as_ptr()).to_string_lossy().trim() == name)?.index;

            let mut supported = 0;
            if !call!(adl.lib, b"ADL2_Overdrive8_PMLog_ShareMemory_Support\0", (Context, c_int, *mut c_int, c_int), context, adl.adapter, &mut supported, 0)
                || supported == 0
                || !call!(adl.lib, b"ADL2_Device_PMLog_Device_Create\0", (Context, c_int, *mut c_uint), context, adl.adapter, &mut adl.device) { return None; }
            let (mut count, mut list) = (0, std::ptr::null_mut::<c_int>());
            if !call!(adl.lib, b"ADL2_Overdrive8_PMLogSenorType_Support_Get\0", (Context, c_int, *mut c_int, *mut *mut c_int),
                context, adl.adapter, &mut count, &mut list) || list.is_null() { return None; }
            adl.sensors = std::slice::from_raw_parts(list, count.max(0) as usize).to_vec();
            free(list.cast());
            let started = call!(adl.lib, b"ADL2_Overdrive8_PMLog_ShareMemory_Start\0",
                (Context, c_int, c_int, c_int, *mut c_int, *mut c_uint, *mut *mut c_void, c_int),
                context, adl.adapter, SAMPLE_MS, -1, std::ptr::null_mut(), &mut adl.device, &mut adl.memory, 0);
            (started && !adl.memory.is_null()).then_some(adl)
        }
    }

    pub fn read(&mut self) -> Sensors {
        let mut out = Output { size: size_of::<Output>() as c_int, sensors: [[0; 2]; MAX_SENSORS] };
        let r = unsafe { (self.read)(self.context, self.adapter, self.sensors.len() as c_int, self.sensors.as_mut_ptr(), &mut self.memory, &mut out) };
        if r != OK { return Sensors::default(); }
        let get = |s: usize| { let [supported, value] = out.sensors[s]; (supported != 0).then_some(value as f64) };
        Sensors { temperature: get(TEMPERATURE_EDGE), power: get(BOARD_POWER).or(get(ASIC_POWER)) }
    }
}

impl Drop for Adl {
    fn drop(&mut self) {
        type Stop = unsafe extern "C" fn(Context, c_int, *mut c_uint) -> c_int;
        type DestroyDevice = unsafe extern "C" fn(Context, c_uint) -> c_int;
        type Destroy = unsafe extern "C" fn(Context) -> c_int;
        unsafe {
            if !self.memory.is_null() && let Ok(f) = self.lib.get::<Stop>(b"ADL2_Overdrive8_PMLog_ShareMemory_Stop\0") {
                f(self.context, self.adapter, &mut self.device);
            }
            if self.device != 0 && let Ok(f) = self.lib.get::<DestroyDevice>(b"ADL2_Device_PMLog_Device_Destroy\0") {
                f(self.context, self.device);
            }
            if let Ok(f) = self.lib.get::<Destroy>(b"ADL2_Main_Control_Destroy\0") { f(self.context); }
        }
    }
}
