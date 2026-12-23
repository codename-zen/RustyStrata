//! The graphics cards Windows knows, with the LUID its performance counters use for them. Layouts from dxgi.h.
use std::ffi::c_void;

pub struct Card {
    pub name: String,
    pub memory: u64,
    /// As in a counter's instance name: `luid_0x00000000_0x0001521A`.
    pub luid: String,
}

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);
const IID_FACTORY1: Guid = Guid(0x770aae78, 0xf26f, 0x4dba, [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87]);

#[repr(C)]
struct Desc1 {
    description: [u16; 128],
    ids: [u32; 4],
    video_memory: usize,
    system_memory: [usize; 2],
    luid_low: u32,
    luid_high: i32,
    flags: u32,
}
const FLAG_SOFTWARE: u32 = 2;

const RELEASE: usize = 2;
const FACTORY_ENUM_ADAPTERS1: usize = 12;
const ADAPTER_GET_DESC1: usize = 10;

/// A COM pointer that is released on drop.
struct Com(*mut c_void);
impl Com {
    /// # Safety
    /// `F` must be the type of the interface's method number `slot`.
    unsafe fn method<F: Copy>(&self, slot: usize) -> F {
        unsafe { std::mem::transmute_copy(&*(*(self.0 as *const *const *const c_void)).add(slot)) }
    }
}
impl Drop for Com {
    fn drop(&mut self) {
        unsafe { self.method::<unsafe extern "system" fn(*mut c_void) -> u32>(RELEASE)(self.0) };
    }
}

pub fn cards() -> Vec<Card> {
    let mut out = Vec::new();
    unsafe {
        let Ok(lib) = libloading::Library::new("dxgi.dll") else { return out };
        type Create = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
        let Ok(create) = lib.get::<Create>(b"CreateDXGIFactory1\0") else { return out };
        let mut p = std::ptr::null_mut();
        if create(&IID_FACTORY1, &mut p) < 0 || p.is_null() { return out; }
        let factory = Com(p);
        type Enum = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type GetDesc = unsafe extern "system" fn(*mut c_void, *mut Desc1) -> i32;
        for i in 0.. {
            let mut p = std::ptr::null_mut();
            if factory.method::<Enum>(FACTORY_ENUM_ADAPTERS1)(factory.0, i, &mut p) < 0 || p.is_null() { break; }
            let adapter = Com(p);
            let mut d: Desc1 = std::mem::zeroed();
            if adapter.method::<GetDesc>(ADAPTER_GET_DESC1)(adapter.0, &mut d) < 0 || d.flags & FLAG_SOFTWARE != 0 { continue; }
            let end = d.description.iter().position(|&c| c == 0).unwrap_or(d.description.len());
            out.push(Card {
                name: String::from_utf16_lossy(&d.description[..end]).trim().to_string(),
                memory: d.video_memory as u64,
                luid: format!("luid_0x{:08X}_0x{:08X}", d.luid_high, d.luid_low),
            });
        }
    }
    out
}
