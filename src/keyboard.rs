use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FootSide {
    Left,
    Right,
}

impl FootSide {
    pub const BOTH: [FootSide; 2] = [FootSide::Left, FootSide::Right];

    pub fn short_label(self) -> &'static str {
        match self {
            FootSide::Left => "L",
            FootSide::Right => "R",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            FootSide::Left => "Left",
            FootSide::Right => "Right",
        }
    }
}

/// Normalizes a user-provided key name into a canonical supported scan-code key.
pub fn normalize_key(text: &str) -> Option<String> {
    if text == " " {
        return Some("space".to_string());
    }
    let trimmed = text.trim().to_ascii_lowercase();
    let canonical = match trimmed.as_str() {
        "return" => "enter",
        "shift_l" => "shift",
        "control_l" | "control" => "ctrl",
        other => other,
    };
    if scan_code_of(canonical).is_some() {
        Some(canonical.to_string())
    } else {
        None
    }
}

/// Returns `(set_1_scan_code, is_extended_key)` for a canonical key name.
pub fn scan_code_of(name: &str) -> Option<(u16, bool)> {
    let pair = match name {
        "a" => (0x1E, false),
        "b" => (0x30, false),
        "c" => (0x2E, false),
        "d" => (0x20, false),
        "e" => (0x12, false),
        "f" => (0x21, false),
        "g" => (0x22, false),
        "h" => (0x23, false),
        "i" => (0x17, false),
        "j" => (0x24, false),
        "k" => (0x25, false),
        "l" => (0x26, false),
        "m" => (0x32, false),
        "n" => (0x31, false),
        "o" => (0x18, false),
        "p" => (0x19, false),
        "q" => (0x10, false),
        "r" => (0x13, false),
        "s" => (0x1F, false),
        "t" => (0x14, false),
        "u" => (0x16, false),
        "v" => (0x2F, false),
        "w" => (0x11, false),
        "x" => (0x2D, false),
        "y" => (0x15, false),
        "z" => (0x2C, false),
        "1" => (0x02, false),
        "2" => (0x03, false),
        "3" => (0x04, false),
        "4" => (0x05, false),
        "5" => (0x06, false),
        "6" => (0x07, false),
        "7" => (0x08, false),
        "8" => (0x09, false),
        "9" => (0x0A, false),
        "0" => (0x0B, false),
        "space" => (0x39, false),
        "enter" => (0x1C, false),
        "tab" => (0x0F, false),
        "shift" => (0x2A, false),
        "ctrl" => (0x1D, false),
        "up" => (0x48, true),
        "down" => (0x50, true),
        "left" => (0x4B, true),
        "right" => (0x4D, true),
        _ => return None,
    };
    Some(pair)
}

#[derive(Clone, Debug)]
pub struct KeyMapping {
    pub left: String,
    pub right: String,
}

impl Default for KeyMapping {
    fn default() -> Self {
        Self {
            left: "f".to_string(),
            right: "j".to_string(),
        }
    }
}

impl KeyMapping {
    pub fn key_for(&self, foot: FootSide) -> &str {
        match foot {
            FootSide::Left => &self.left,
            FootSide::Right => &self.right,
        }
    }

    pub fn load(path: &Path) -> Self {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        let mut out = Self::default();
        for line in raw.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let key_name = k.trim().trim_matches(|c| c == '"' || c == '{' || c == ',');
                let val_str = v.trim().trim_matches(|c| c == '"' || c == '}' || c == ',');
                if key_name == "left" {
                    if let Some(norm) = normalize_key(val_str) {
                        out.left = norm;
                    }
                } else if key_name == "right" {
                    if let Some(norm) = normalize_key(val_str) {
                        out.right = norm;
                    }
                }
            }
        }
        out
    }

    pub fn save(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let json = format!(
            "{{\n  \"left\": \"{}\",\n  \"right\": \"{}\"\n}}\n",
            self.left, self.right
        );
        let _ = std::fs::write(path, json);
    }
}

pub trait KeySender: Send {
    fn send_key(&mut self, key: &str, down: bool);
}

#[cfg(target_os = "windows")]
pub struct SystemKeySender;

#[cfg(target_os = "windows")]
impl KeySender for SystemKeySender {
    fn send_key(&mut self, key: &str, down: bool) {
        let Some((scan, extended)) = scan_code_of(key) else {
            return;
        };
        win32_send_scancode(scan, extended, down);
    }
}

#[cfg(not(target_os = "windows"))]
pub struct SystemKeySender;

#[cfg(not(target_os = "windows"))]
impl KeySender for SystemKeySender {
    fn send_key(&mut self, _key: &str, _down: bool) {}
}

#[cfg(target_os = "windows")]
fn win32_send_scancode(scan: u16, extended: bool, down: bool) {
    const INPUT_KEYBOARD: u32 = 1;
    const KEYEVENTF_EXTENDEDKEY: u32 = 0x0001;
    const KEYEVENTF_KEYUP: u32 = 0x0002;
    const KEYEVENTF_SCANCODE: u32 = 0x0008;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KeybdInput {
        w_vk: u16,
        w_scan: u16,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MouseInput {
        dx: i32,
        dy: i32,
        mouse_data: u32,
        dw_flags: u32,
        time: u32,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HardwareInput {
        u_msg: u32,
        w_param_l: u16,
        w_param_h: u16,
    }

    #[repr(C)]
    union InputUnion {
        ki: KeybdInput,
        mi: MouseInput,
        hi: HardwareInput,
    }

    #[repr(C)]
    struct Input {
        r#type: u32,
        u: InputUnion,
    }

    extern "system" {
        fn SendInput(c_inputs: u32, p_inputs: *const Input, cb_size: i32) -> u32;
    }

    let mut flags = KEYEVENTF_SCANCODE;
    if extended {
        flags |= KEYEVENTF_EXTENDEDKEY;
    }
    if !down {
        flags |= KEYEVENTF_KEYUP;
    }

    let input = Input {
        r#type: INPUT_KEYBOARD,
        u: InputUnion {
            ki: KeybdInput {
                w_vk: 0,
                w_scan: scan,
                dw_flags: flags,
                time: 0,
                dw_extra_info: 0,
            },
        },
    };

    unsafe {
        SendInput(1, &input, std::mem::size_of::<Input>() as i32);
    }
}

/// Tracks held keys and emits only state transitions so keys are never spammed or stuck.
pub struct KeySimulator<S: KeySender = SystemKeySender> {
    sender: S,
    mapping: KeyMapping,
    enabled: bool,
    held: HashSet<String>,
}

impl KeySimulator<SystemKeySender> {
    pub fn new(mapping: KeyMapping) -> Self {
        Self::with_sender(SystemKeySender, mapping)
    }
}

impl<S: KeySender> KeySimulator<S> {
    pub fn with_sender(sender: S, mapping: KeyMapping) -> Self {
        Self {
            sender,
            mapping,
            enabled: false,
            held: HashSet::new(),
        }
    }

    pub fn set_mapping(&mut self, mapping: KeyMapping) {
        if self.mapping.left != mapping.left || self.mapping.right != mapping.right {
            self.release_all();
            self.mapping = mapping;
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled != enabled {
            self.enabled = enabled;
            if !self.enabled {
                self.release_all();
            }
        }
    }

    pub fn release_all(&mut self) {
        for key in self.held.drain() {
            self.sender.send_key(&key, false);
        }
    }

    /// Updates pressed keys according to the current curled state per foot.
    /// Automatically releases all held keys whenever disabled or blocked (e.g. calibrating/stopped).
    pub fn update(&mut self, curled: &HashMap<FootSide, bool>, blocked: bool) {
        if !self.enabled || blocked {
            self.release_all();
            return;
        }

        let mut desired = HashSet::new();
        for foot in FootSide::BOTH {
            if *curled.get(&foot).unwrap_or(&false) {
                desired.insert(self.mapping.key_for(foot).to_string());
            }
        }

        let to_release: Vec<String> = self.held.difference(&desired).cloned().collect();
        for key in to_release {
            self.sender.send_key(&key, false);
            self.held.remove(&key);
        }

        let to_press: Vec<String> = desired.difference(&self.held).cloned().collect();
        for key in to_press {
            self.sender.send_key(&key, true);
            self.held.insert(key);
        }
    }
}

impl<S: KeySender> Drop for KeySimulator<S> {
    fn drop(&mut self) {
        self.release_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockSender(Vec<(String, bool)>);
    impl KeySender for MockSender {
        fn send_key(&mut self, key: &str, down: bool) {
            self.0.push((key.to_string(), down));
        }
    }

    #[test]
    fn emits_only_key_transitions_and_releases_when_blocked() {
        let mut sim = KeySimulator::with_sender(MockSender(Vec::new()), KeyMapping::default());
        sim.set_enabled(true);

        let mut state = HashMap::from([(FootSide::Left, true), (FootSide::Right, false)]);
        sim.update(&state, false);
        sim.update(&state, false); // duplicate frame must not re-send
        assert_eq!(sim.sender.0, vec![("f".to_string(), true)]);

        state.insert(FootSide::Left, false);
        state.insert(FootSide::Right, true);
        sim.update(&state, false);
        assert_eq!(
            sim.sender.0,
            vec![
                ("f".to_string(), true),
                ("f".to_string(), false),
                ("j".to_string(), true)
            ]
        );

        sim.update(&state, true); // blocked during calibration releases all
        assert_eq!(
            sim.sender.0.last(),
            Some(&("j".to_string(), false))
        );
    }

    #[test]
    fn normalizes_supported_keys() {
        assert_eq!(normalize_key(" F "), Some("f".to_string()));
        assert_eq!(normalize_key("return"), Some("enter".to_string()));
        assert_eq!(normalize_key(" "), Some("space".to_string()));
        assert_eq!(normalize_key("unsupported_key"), None);
    }
}
