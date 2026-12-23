//! One Windows performance counter with a wildcard instance. Layouts from pdh.h.
use std::ffi::c_void;

const FMT_DOUBLE_NOCAP100: u32 = 0x200 | 0x8000;
const MORE_DATA: u32 = 0x800007D2;
const VALID_DATA: u32 = 0;
const NEW_DATA: u32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct Item {
    name: *const u16,
    status: u32,
    value: f64,
}

#[link(name = "pdh")]
unsafe extern "system" {
    fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut *mut c_void) -> u32;
    fn PdhAddEnglishCounterW(query: *mut c_void, path: *const u16, user: usize, counter: *mut *mut c_void) -> u32;
    fn PdhCollectQueryData(query: *mut c_void) -> u32;
    fn PdhGetFormattedCounterArrayW(counter: *mut c_void, format: u32, bytes: *mut u32, items: *mut u32, buffer: *mut Item) -> u32;
    fn PdhCloseQuery(query: *mut c_void) -> u32;
}

pub struct Counter {
    query: *mut c_void,
    counter: *mut c_void,
    buffer: Vec<Item>,
}

impl Counter {
    /// The first reading of a rate has no value yet: it needs two collections.
    pub fn open(path: &str) -> Option<Counter> {
        let path: Vec<u16> = path.encode_utf16().chain([0]).collect();
        let mut c = Counter { query: std::ptr::null_mut(), counter: std::ptr::null_mut(), buffer: Vec::new() };
        unsafe {
            if PdhOpenQueryW(std::ptr::null(), 0, &mut c.query) != 0 { return None; }
            (PdhAddEnglishCounterW(c.query, path.as_ptr(), 0, &mut c.counter) == 0 && PdhCollectQueryData(c.query) == 0).then_some(c)
        }
    }

    /// The value of every instance now, or `None` when Windows has none.
    pub fn read(&mut self, mut each: impl FnMut(&str, f64)) -> Option<()> {
        unsafe {
            if PdhCollectQueryData(self.query) != 0 { return None; }
            let (mut bytes, mut count) = ((self.buffer.len() * size_of::<Item>()) as u32, 0);
            let mut get = |b: &mut Vec<Item>, bytes: &mut u32| PdhGetFormattedCounterArrayW(self.counter, FMT_DOUBLE_NOCAP100, bytes, &mut count, b.as_mut_ptr());
            let mut r = get(&mut self.buffer, &mut bytes);
            if r == MORE_DATA {
                // The names follow the items in the same buffer, so its size is not a multiple of an item.
                let n = (bytes as usize).div_ceil(size_of::<Item>()) + 64;
                self.buffer = vec![Item { name: std::ptr::null(), status: 0, value: 0.0 }; n];
                bytes = (n * size_of::<Item>()) as u32;
                r = get(&mut self.buffer, &mut bytes);
            }
            if r != 0 || count == 0 { return None; }
            let mut name = String::new();
            for i in &self.buffer[..count as usize] {
                if !matches!(i.status, VALID_DATA | NEW_DATA) || i.name.is_null() { continue; }
                let len = (0..).take_while(|&n| *i.name.add(n) != 0).count();
                name.clear();
                name.extend(char::decode_utf16(std::slice::from_raw_parts(i.name, len).iter().copied()).map(|c| c.unwrap_or('?')));
                each(&name, i.value);
            }
            Some(())
        }
    }
}

impl Drop for Counter {
    fn drop(&mut self) {
        unsafe { PdhCloseQuery(self.query) };
    }
}
