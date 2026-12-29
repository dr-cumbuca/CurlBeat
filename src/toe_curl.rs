use std::{
    collections::HashMap,
    fs::OpenOptions,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use chrono::Local;

use crate::keyboard::FootSide;

pub const MIN_CALIBRATION_SAMPLES: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CalibrationPose {
    Open,
    Curled,
}

impl CalibrationPose {
    pub fn label(self) -> &'static str {
        match self {
            CalibrationPose::Open => "OPEN",
            CalibrationPose::Curled => "CURLED",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FootBox {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ToeTuning {
    pub high_threshold: f32,
    pub low_threshold: f32,
    pub debounce_frames: u32,
}

impl Default for ToeTuning {
    fn default() -> Self {
        Self {
            high_threshold: 0.65,
            low_threshold: 0.35,
            debounce_frames: 2,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ToeReadout {
    pub left_score: Option<f32>,
    pub right_score: Option<f32>,
    pub left_curled: bool,
    pub right_curled: bool,
    pub left_box: Option<FootBox>,
    pub right_box: Option<FootBox>,
    pub recording: Option<CalibrationPose>,
    pub open_samples: usize,
    pub curled_samples: usize,
    pub open_ready: bool,
    pub curled_ready: bool,
    pub calibrated: bool,
}

#[derive(Clone, Debug)]
struct CentroidPair {
    open: Vec<f32>,
    curled: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
struct StoredCalibration {
    open: HashMap<FootSide, Vec<f32>>,
    curled: HashMap<FootSide, Vec<f32>>,
    model_size: Option<usize>,
}

pub struct FootCrop {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub bbox: Option<FootBox>,
}

/// Crops a padded square around the segmented foot region within `[x_start, x_end)`.
/// Falls back to the full horizontal half when fewer than 30 mask pixels are present.
pub fn crop_foot_region(
    frame_rgb: &[u8],
    mask: &[u8],
    frame_w: usize,
    frame_h: usize,
    x_start: usize,
    x_end: usize,
    pad: f32,
) -> FootCrop {
    let region_w = x_end.saturating_sub(x_start).max(1);
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    let mut count = 0usize;

    for y in 0..frame_h {
        let row = y * frame_w;
        for x in x_start..x_end {
            if mask[row + x] != 0 {
                count += 1;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }

    let (xa, ya, xb, yb, bbox) = if count >= 30 {
        let cx = (min_x + max_x) as f32 * 0.5;
        let cy = (min_y + max_y) as f32 * 0.5;
        let side = ((max_x - min_x + 1).max(max_y - min_y + 1) as f32) * (1.0 + 2.0 * pad);
        let xa = (cx - side * 0.5).round().max(x_start as f32) as usize;
        let ya = (cy - side * 0.5).round().max(0.0) as usize;
        let xb = (cx + side * 0.5).round().min(x_end as f32) as usize;
        let yb = (cy + side * 0.5).round().min(frame_h as f32) as usize;
        if xb.saturating_sub(xa) >= 8 && yb.saturating_sub(ya) >= 8 {
            (xa, ya, xb, yb, Some(FootBox { x0: xa, y0: ya, x1: xb, y1: yb }))
        } else {
            (x_start, 0, x_start + region_w, frame_h, None)
        }
    } else {
        (x_start, 0, x_start + region_w, frame_h, None)
    };

    let cw = xb.saturating_sub(xa).max(1);
    let ch = yb.saturating_sub(ya).max(1);
    let mut crop = vec![0u8; cw * ch * 3];

    for y in 0..ch {
        let src_offset = ((ya + y) * frame_w + xa) * 3;
        let dst_offset = y * cw * 3;
        crop[dst_offset..dst_offset + cw * 3]
            .copy_from_slice(&frame_rgb[src_offset..src_offset + cw * 3]);
    }

    FootCrop {
        rgb: crop,
        width: cw,
        height: ch,
        bbox,
    }
}

pub struct ToeCurlDetector {
    calib_path: PathBuf,
    events_path: PathBuf,
    start_instant: Instant,

    stored: StoredCalibration,
    centroids: HashMap<FootSide, CentroidPair>,

    recording: Option<CalibrationPose>,
    samples_open: HashMap<FootSide, Vec<Vec<f32>>>,
    samples_curled: HashMap<FootSide, Vec<Vec<f32>>>,
    open_frames: usize,
    curled_frames: usize,

    curled_state: HashMap<FootSide, bool>,
    pending_frames: HashMap<FootSide, u32>,
    scores: HashMap<FootSide, Option<f32>>,
    boxes: HashMap<FootSide, Option<FootBox>>,
}

impl ToeCurlDetector {
    pub fn new(calib_path: PathBuf, events_path: PathBuf) -> Self {
        let mut detector = Self {
            calib_path,
            events_path,
            start_instant: Instant::now(),
            stored: StoredCalibration::default(),
            centroids: HashMap::new(),
            recording: None,
            samples_open: HashMap::new(),
            samples_curled: HashMap::new(),
            open_frames: 0,
            curled_frames: 0,
            curled_state: HashMap::from([(FootSide::Left, false), (FootSide::Right, false)]),
            pending_frames: HashMap::from([(FootSide::Left, 0), (FootSide::Right, 0)]),
            scores: HashMap::from([(FootSide::Left, None), (FootSide::Right, None)]),
            boxes: HashMap::from([(FootSide::Left, None), (FootSide::Right, None)]),
        };
        detector.load();
        detector
    }

    pub fn is_recording(&self) -> bool {
        self.recording.is_some()
    }

    pub fn recording_pose(&self) -> Option<CalibrationPose> {
        self.recording
    }

    pub fn is_calibrated(&self) -> bool {
        !self.centroids.is_empty()
    }

    pub fn start_recording(&mut self, pose: CalibrationPose) -> String {
        if let Some(active) = self.recording {
            if active != pose {
                return format!("Finish recording {} first.", active.label());
            }
        }
        self.recording = Some(pose);
        match pose {
            CalibrationPose::Open => {
                self.samples_open.clear();
                self.open_frames = 0;
            }
            CalibrationPose::Curled => {
                self.samples_curled.clear();
                self.curled_frames = 0;
            }
        }
        format!(
            "Recording {} pose: hold your toes {} and click Finish Recording.",
            pose.label(),
            pose.label().to_ascii_lowercase()
        )
    }

    pub fn finish_recording(&mut self) -> String {
        let Some(pose) = self.recording.take() else {
            return "No calibration recording in progress.".to_string();
        };

        let (samples_map, frame_count) = match pose {
            CalibrationPose::Open => (&self.samples_open, self.open_frames),
            CalibrationPose::Curled => (&self.samples_curled, self.curled_frames),
        };

        let mut problems = Vec::new();
        let mut computed = HashMap::new();

        for foot in FootSide::BOTH {
            let list = samples_map.get(&foot);
            let len = list.map_or(0, Vec::len);
            if len < MIN_CALIBRATION_SAMPLES {
                problems.push(format!(
                    "{}: too few samples ({len}/{MIN_CALIBRATION_SAMPLES})",
                    foot.short_label()
                ));
                continue;
            }
            if let Some(mean) = normalized_mean(list.unwrap()) {
                computed.insert(foot, mean);
            }
        }

        if computed.is_empty() {
            return format!("{} not saved: {}", pose.label(), problems.join("; "));
        }

        match pose {
            CalibrationPose::Open => self.stored.open = computed,
            CalibrationPose::Curled => self.stored.curled = computed,
        }

        let mut msg = format!("{} saved ({frame_count} frames)", pose.label());
        if !problems.is_empty() {
            msg.push_str(" | ");
            msg.push_str(&problems.join("; "));
        }

        let rebuild_msg = self.rebuild_centroids();
        self.save();
        format!("{msg} | {rebuild_msg}")
    }

    pub fn clear_calibration(&mut self) -> String {
        self.recording = None;
        self.samples_open.clear();
        self.samples_curled.clear();
        self.open_frames = 0;
        self.curled_frames = 0;
        self.stored = StoredCalibration::default();
        self.centroids.clear();
        for foot in FootSide::BOTH {
            self.curled_state.insert(foot, false);
            self.pending_frames.insert(foot, 0);
            self.scores.insert(foot, None);
        }
        let _ = std::fs::remove_file(&self.calib_path);
        "Calibration cleared.".to_string()
    }

    fn rebuild_centroids(&mut self) -> String {
        let mut rebuilt = HashMap::new();
        let mut problems = Vec::new();

        for foot in FootSide::BOTH {
            let Some(open) = self.stored.open.get(&foot) else {
                continue;
            };
            let Some(curled) = self.stored.curled.get(&foot) else {
                continue;
            };
            if open.len() != curled.len() || open.is_empty() {
                problems.push(format!("{}: embedding dimension mismatch", foot.short_label()));
                continue;
            }
            if l2_distance(open, curled) < 0.02 {
                problems.push(format!(
                    "{}: open and curled poses look too similar",
                    foot.short_label()
                ));
                continue;
            }
            rebuilt.insert(
                foot,
                CentroidPair {
                    open: open.clone(),
                    curled: curled.clone(),
                },
            );
        }

        self.centroids = rebuilt;
        for foot in FootSide::BOTH {
            self.curled_state.insert(foot, false);
            self.pending_frames.insert(foot, 0);
        }

        let mut msg = if !self.centroids.is_empty() {
            let mut names: Vec<&str> = self.centroids.keys().map(|f| f.display_name()).collect();
            names.sort_unstable();
            format!("Calibration active ({})", names.join(", "))
        } else {
            let mut missing = Vec::new();
            if self.stored.open.is_empty() {
                missing.push("OPEN");
            }
            if self.stored.curled.is_empty() {
                missing.push("CURLED");
            }
            if missing.is_empty() {
                "Calibration inactive".to_string()
            } else {
                format!("Record {} pose to activate", missing.join(" & "))
            }
        };

        if !problems.is_empty() {
            msg.push_str(" | ");
            msg.push_str(&problems.join("; "));
        }
        msg
    }

    pub fn update_embeddings(
        &mut self,
        left_embed: &[f32],
        right_embed: &[f32],
        left_box: Option<FootBox>,
        right_box: Option<FootBox>,
        model_size: usize,
        tuning: ToeTuning,
    ) {
        self.boxes.insert(FootSide::Left, left_box);
        self.boxes.insert(FootSide::Right, right_box);

        if let Some(pose) = self.recording {
            self.stored.model_size = Some(model_size);
            match pose {
                CalibrationPose::Open => {
                    self.samples_open
                        .entry(FootSide::Left)
                        .or_default()
                        .push(left_embed.to_vec());
                    self.samples_open
                        .entry(FootSide::Right)
                        .or_default()
                        .push(right_embed.to_vec());
                    self.open_frames += 1;
                }
                CalibrationPose::Curled => {
                    self.samples_curled
                        .entry(FootSide::Left)
                        .or_default()
                        .push(left_embed.to_vec());
                    self.samples_curled
                        .entry(FootSide::Right)
                        .or_default()
                        .push(right_embed.to_vec());
                    self.curled_frames += 1;
                }
            }
            return;
        }

        if !self.is_calibrated() {
            self.scores.insert(FootSide::Left, None);
            self.scores.insert(FootSide::Right, None);
            return;
        }

        for (foot, embed) in [(FootSide::Left, left_embed), (FootSide::Right, right_embed)] {
            let score = self.compute_score(foot, embed);
            self.scores.insert(foot, score);
            if let Some(s) = score {
                if let Some(event) = self.apply_hysteresis(foot, s, tuning) {
                    self.log_event(foot, event, s);
                }
            }
        }
    }

    fn compute_score(&self, foot: FootSide, embed: &[f32]) -> Option<f32> {
        let pair = self.centroids.get(&foot)?;
        if pair.open.len() != embed.len() || pair.curled.len() != embed.len() {
            return None;
        }
        let mut dot_num = 0.0f32;
        let mut dot_den = 0.0f32;
        for i in 0..embed.len() {
            let d = pair.curled[i] - pair.open[i];
            dot_num += (embed[i] - pair.open[i]) * d;
            dot_den += d * d;
        }
        Some((dot_num / (dot_den + 1e-8)).clamp(0.0, 1.0))
    }

    fn apply_hysteresis(
        &mut self,
        foot: FootSide,
        score: f32,
        tuning: ToeTuning,
    ) -> Option<&'static str> {
        let is_curled = *self.curled_state.get(&foot).unwrap_or(&false);
        let pending = self.pending_frames.entry(foot).or_insert(0);
        let debounce = tuning.debounce_frames.max(1);

        if !is_curled {
            if score >= tuning.high_threshold {
                *pending += 1;
                if *pending >= debounce {
                    self.curled_state.insert(foot, true);
                    *pending = 0;
                    return Some("press");
                }
            } else {
                *pending = 0;
            }
        } else if score <= tuning.low_threshold {
            *pending += 1;
            if *pending >= debounce {
                self.curled_state.insert(foot, false);
                *pending = 0;
                return Some("release");
            }
        } else {
            *pending = 0;
        }
        None
    }

    fn log_event(&self, foot: FootSide, event: &str, score: f32) {
        if let Some(parent) = self.events_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let is_new = !self.events_path.exists();
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.events_path)
        {
            if is_new {
                let _ = writeln!(file, "timestamp,elapsed_s,foot,event,score");
            }
            let ts = Local::now().format("%Y-%m-%dT%H:%M:%S%.3f");
            let elapsed = self.start_instant.elapsed().as_secs_f64();
            let _ = writeln!(
                file,
                "{ts},{elapsed:.4},{},{event},{score:.3}",
                foot.short_label()
            );
        }
    }

    pub fn curled_map(&self) -> &HashMap<FootSide, bool> {
        &self.curled_state
    }

    pub fn readout(&self) -> ToeReadout {
        ToeReadout {
            left_score: *self.scores.get(&FootSide::Left).unwrap_or(&None),
            right_score: *self.scores.get(&FootSide::Right).unwrap_or(&None),
            left_curled: *self.curled_state.get(&FootSide::Left).unwrap_or(&false),
            right_curled: *self.curled_state.get(&FootSide::Right).unwrap_or(&false),
            left_box: *self.boxes.get(&FootSide::Left).unwrap_or(&None),
            right_box: *self.boxes.get(&FootSide::Right).unwrap_or(&None),
            recording: self.recording,
            open_samples: self.open_frames,
            curled_samples: self.curled_frames,
            open_ready: !self.stored.open.is_empty(),
            curled_ready: !self.stored.curled.is_empty(),
            calibrated: self.is_calibrated(),
        }
    }

    fn save(&self) {
        save_calibration_json(&self.calib_path, &self.stored);
    }

    fn load(&mut self) {
        let Ok(raw) = std::fs::read_to_string(&self.calib_path) else {
            return;
        };
        if let Some(stored) = parse_calibration_json(&raw) {
            self.stored = stored;
            let _ = self.rebuild_centroids();
        }
    }
}

fn format_f32_array(vals: &[f32]) -> String {
    let mut out = String::with_capacity(vals.len() * 10 + 2);
    out.push('[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{v:.6}"));
    }
    out.push(']');
    out
}

fn save_calibration_json(path: &Path, data: &StoredCalibration) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut lines = Vec::new();
    lines.push("{".to_string());
    if let Some(sz) = data.model_size {
        lines.push(format!("  \"model_size\": {sz},"));
    }
    let mut entries = Vec::new();
    for (pose_key, map) in [("open", &data.open), ("curled", &data.curled)] {
        for (foot_key, foot) in [("left", FootSide::Left), ("right", FootSide::Right)] {
            if let Some(vec) = map.get(&foot) {
                entries.push(format!(
                    "  \"{pose_key}_{foot_key}\": {}",
                    format_f32_array(vec)
                ));
            }
        }
    }
    for (idx, entry) in entries.iter().enumerate() {
        if idx + 1 < entries.len() {
            lines.push(format!("{entry},"));
        } else {
            lines.push(entry.clone());
        }
    }
    lines.push("}".to_string());
    let _ = std::fs::write(path, lines.join("\n"));
}

fn parse_calibration_json(raw: &str) -> Option<StoredCalibration> {
    let mut stored = StoredCalibration::default();
    for line in raw.lines() {
        let trimmed = line.trim().trim_end_matches(',');
        let Some((k, v)) = trimmed.split_once(':') else {
            continue;
        };
        let key = k.trim().trim_matches('"');
        let val = v.trim();
        if key == "model_size" {
            stored.model_size = val.parse::<usize>().ok();
            continue;
        }
        if let Some(inner) = val.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            let nums: Vec<f32> = inner
                .split(',')
                .filter_map(|t| t.trim().parse::<f32>().ok())
                .collect();
            if nums.is_empty() {
                continue;
            }
            match key {
                "open_left" => {
                    stored.open.insert(FootSide::Left, nums);
                }
                "open_right" => {
                    stored.open.insert(FootSide::Right, nums);
                }
                "curled_left" => {
                    stored.curled.insert(FootSide::Left, nums);
                }
                "curled_right" => {
                    stored.curled.insert(FootSide::Right, nums);
                }
                _ => {}
            }
        }
    }
    if stored.open.is_empty() && stored.curled.is_empty() {
        None
    } else {
        Some(stored)
    }
}

fn normalized_mean(samples: &[Vec<f32>]) -> Option<Vec<f32>> {
    let dim = samples.first()?.len();
    if dim == 0 {
        return None;
    }
    let mut sum = vec![0.0f32; dim];
    for s in samples {
        if s.len() != dim {
            continue;
        }
        for (dst, &val) in sum.iter_mut().zip(s.iter()) {
            *dst += val;
        }
    }
    let norm = sum.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm <= 1e-8 {
        return None;
    }
    for v in &mut sum {
        *v /= norm;
    }
    Some(sum)
}

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f32>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrates_and_triggers_hysteresis_press_and_release() {
        let tmp = std::env::temp_dir();
        let calib_path = tmp.join("curlbeat_test_calib.json");
        let events_path = tmp.join("curlbeat_test_events.csv");
        let _ = std::fs::remove_file(&calib_path);
        let _ = std::fs::remove_file(&events_path);

        let mut det = ToeCurlDetector::new(calib_path.clone(), events_path.clone());
        let tuning = ToeTuning::default();

        det.start_recording(CalibrationPose::Open);
        for _ in 0..MIN_CALIBRATION_SAMPLES {
            det.update_embeddings(&[1.0, 0.0], &[1.0, 0.0], None, None, 256, tuning);
        }
        det.finish_recording();

        det.start_recording(CalibrationPose::Curled);
        for _ in 0..MIN_CALIBRATION_SAMPLES {
            det.update_embeddings(&[0.0, 1.0], &[0.0, 1.0], None, None, 256, tuning);
        }
        det.finish_recording();
        assert!(det.is_calibrated());

        // Hold curled for debounce=2 frames -> should press Left, keep Right open
        det.update_embeddings(&[0.0, 1.0], &[1.0, 0.0], None, None, 256, tuning);
        assert!(!det.readout().left_curled);
        det.update_embeddings(&[0.0, 1.0], &[1.0, 0.0], None, None, 256, tuning);
        assert!(det.readout().left_curled);
        assert!(!det.readout().right_curled);

        // Return open for 2 frames -> should release Left
        det.update_embeddings(&[1.0, 0.0], &[1.0, 0.0], None, None, 256, tuning);
        det.update_embeddings(&[1.0, 0.0], &[1.0, 0.0], None, None, 256, tuning);
        assert!(!det.readout().left_curled);

        let _ = std::fs::remove_file(&calib_path);
        let _ = std::fs::remove_file(&events_path);
    }
}
