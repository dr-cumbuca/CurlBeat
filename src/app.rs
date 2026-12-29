use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use chrono::Local;
use egui::{
    Align, Color32, ColorImage, CornerRadius, Frame, Layout, Margin, MenuBar, Pos2, Rect,
    RichText, Sense, Stroke, TextureHandle, TextureOptions, Vec2,
};

use crate::{
    camera::{list_webcams, ActiveCamera, WebcamDevice, CAMERA_RESOLUTIONS},
    keyboard::{normalize_key, FootSide, KeyMapping, KeySimulator},
    model::{FootNetSession, DEFAULT_MODEL_SIZE, MODEL_SIZE_CHOICES},
    theme,
    toe_curl::{crop_foot_region, CalibrationPose, ToeCurlDetector, ToeReadout, ToeTuning},
    vision::{apply_foot_contour, draw_rect_outline, ContourSettings},
};

#[derive(Clone, Copy)]
struct LiveParams {
    model_size: usize,
    contour: ContourSettings,
    tuning: ToeTuning,
    keyboard_enabled: bool,
    keyboard_blocked: bool,
}

#[derive(Clone, Default)]
struct FrameMetrics {
    frame_w: usize,
    frame_h: usize,
    model_size: usize,
    infer_ms: f32,
    curl_ms: f32,
    fps: f32,
    area_percent: f32,
    component_count: usize,
    camera_summary: String,
    toe: ToeReadout,
}

struct SharedFrame {
    seq: u64,
    width: usize,
    height: usize,
    annotated_rgb: Vec<u8>,
    raw_rgb: Vec<u8>,
    metrics: FrameMetrics,
}

struct WorkerOutcome {
    error: Option<String>,
}

enum ModelState {
    Loading,
    Ready { provider: String },
    Failed,
}

pub struct CurlBeatApp {
    model_path: PathBuf,
    output_dir: PathBuf,
    key_map_path: PathBuf,
    force_cpu: bool,
    demo_image: Option<(Vec<u8>, usize, usize, String)>,
    demo_dirty: bool,
    screenshot_out: Option<PathBuf>,
    screenshot_requested: bool,
    demo_frames_drawn: u32,

    // Model loading state & ownership handoff between UI and capture thread
    model_state: ModelState,
    model_slot: Arc<Mutex<Option<FootNetSession>>>,
    model_load_result: Arc<Mutex<Option<Result<(String, f32), String>>>>,

    // Shared toe-curl calibration/detector and keyboard output simulator
    detector: Arc<Mutex<ToeCurlDetector>>,
    key_sim: Arc<Mutex<KeySimulator>>,
    key_mapping: KeyMapping,
    left_key_input: String,
    right_key_input: String,
    keyboard_enabled: bool,
    key_input_focused: bool,

    // Webcam devices & user selections
    cameras: Vec<WebcamDevice>,
    selected_camera: usize,
    selected_cam_res: usize,
    selected_model_size: usize,

    // Live segmentation, contour, and toe-curl tuning settings
    fill_mask: bool,
    all_components: bool,
    contour_thickness: u32,
    threshold: f32,
    tuning: ToeTuning,
    show_hud_badge: bool,
    show_crop_boxes: bool,

    // Streaming worker state
    streaming: bool,
    stop_signal: Arc<AtomicBool>,
    live_params: Arc<Mutex<LiveParams>>,
    shared_frame: Arc<Mutex<Option<SharedFrame>>>,
    worker_outcome: Arc<Mutex<Option<WorkerOutcome>>>,
    worker_handle: Option<JoinHandle<()>>,

    // Rendered texture state
    texture: Option<TextureHandle>,
    rendered_seq: u64,
    last_metrics: FrameMetrics,

    // UI status & modal dialogs
    status_message: String,
    error_banner: Option<String>,
    show_calibration_modal: bool,
    show_about_modal: bool,
}

impl CurlBeatApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        model_path: PathBuf,
        force_cpu: bool,
        demo_image_path: Option<PathBuf>,
        screenshot_out: Option<PathBuf>,
        initial_model_size: usize,
    ) -> Self {
        theme::apply_theme(&cc.egui_ctx);

        let demo_image = demo_image_path.and_then(|p| {
            let loaded = image::open(&p).ok()?;
            let resized = if loaded.width() > 960 || loaded.height() > 960 {
                loaded.resize(960, 960, image::imageops::FilterType::Triangle)
            } else {
                loaded
            };
            let rgb = resized.to_rgb8();
            let (w, h) = rgb.dimensions();
            let label = p
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "demo".to_string());
            Some((rgb.into_raw(), w as usize, h as usize, label))
        });
        let has_demo = demo_image.is_some();

        let output_dir = PathBuf::from("output");
        let calib_path = output_dir.join("calibration.json");
        let events_path = output_dir.join("toe_events.csv");
        let key_map_path = output_dir.join("key_mapping.json");

        let detector = Arc::new(Mutex::new(ToeCurlDetector::new(calib_path, events_path)));
        let key_mapping = KeyMapping::load(&key_map_path);
        let left_key_input = key_mapping.left.clone();
        let right_key_input = key_mapping.right.clone();
        let key_sim = Arc::new(Mutex::new(KeySimulator::new(key_mapping.clone())));

        let cameras = query_webcams_safe();
        let default_cam_res = CAMERA_RESOLUTIONS
            .iter()
            .position(|&(w, h)| w == 640 && h == 480)
            .unwrap_or(0);

        let model_slot = Arc::new(Mutex::new(None));
        let model_load_result = Arc::new(Mutex::new(None));

        let initial_contour = ContourSettings {
            threshold: 0.50,
            largest_only: false,
            fill_mask: true,
            contour_thickness: 2,
        };
        let initial_tuning = ToeTuning::default();

        let live_params = Arc::new(Mutex::new(LiveParams {
            model_size: initial_model_size,
            contour: initial_contour,
            tuning: initial_tuning,
            keyboard_enabled: false,
            keyboard_blocked: false,
        }));

        let initial_toe = detector
            .lock()
            .map(|d| d.readout())
            .unwrap_or_default();

        let app = Self {
            model_path,
            output_dir,
            key_map_path,
            force_cpu,
            demo_image,
            demo_dirty: has_demo,
            screenshot_out,
            screenshot_requested: false,
            demo_frames_drawn: 0,
            model_state: ModelState::Loading,
            model_slot,
            model_load_result,
            detector,
            key_sim,
            key_mapping,
            left_key_input,
            right_key_input,
            keyboard_enabled: false,
            key_input_focused: false,
            cameras,
            selected_camera: 0,
            selected_cam_res: default_cam_res,
            selected_model_size: initial_model_size,
            fill_mask: true,
            all_components: true,
            contour_thickness: 2,
            threshold: 0.50,
            tuning: initial_tuning,
            show_hud_badge: true,
            show_crop_boxes: true,
            streaming: false,
            stop_signal: Arc::new(AtomicBool::new(false)),
            live_params,
            shared_frame: Arc::new(Mutex::new(None)),
            worker_outcome: Arc::new(Mutex::new(None)),
            worker_handle: None,
            texture: None,
            rendered_seq: 0,
            last_metrics: FrameMetrics {
                toe: initial_toe,
                ..Default::default()
            },
            status_message: "Loading FootNet ONNX model...".to_string(),
            error_banner: None,
            show_calibration_modal: false,
            show_about_modal: false,
        };

        app.spawn_model_loader(cc.egui_ctx.clone());
        app
    }

    fn spawn_model_loader(&self, ctx: egui::Context) {
        let path = self.model_path.clone();
        let force_cpu = self.force_cpu;
        let slot = Arc::clone(&self.model_slot);
        let result_slot = Arc::clone(&self.model_load_result);

        thread::spawn(move || {
            let t0 = Instant::now();
            match FootNetSession::load(&path, force_cpu) {
                Ok(session) => {
                    let provider = session.provider_label().to_string();
                    let elapsed = t0.elapsed().as_secs_f32();
                    if let Ok(mut guard) = slot.lock() {
                        *guard = Some(session);
                    }
                    if let Ok(mut guard) = result_slot.lock() {
                        *guard = Some(Ok((provider, elapsed)));
                    }
                }
                Err(err) => {
                    if let Ok(mut guard) = result_slot.lock() {
                        *guard = Some(Err(format!("{err:#}")));
                    }
                }
            }
            ctx.request_repaint();
        });
    }

    fn sync_live_params(&mut self) {
        if self.demo_image.is_some() {
            self.demo_dirty = true;
        }
        if let Ok(mut params) = self.live_params.lock() {
            params.model_size = self.selected_model_size;
            params.contour = ContourSettings {
                threshold: self.threshold,
                largest_only: !self.all_components,
                fill_mask: self.fill_mask,
                contour_thickness: self.contour_thickness,
            };
            params.tuning = self.tuning;
            params.keyboard_enabled = self.keyboard_enabled;
            params.keyboard_blocked = self.key_input_focused;
        }
        if let Ok(mut sim) = self.key_sim.lock() {
            sim.set_enabled(self.keyboard_enabled);
            sim.set_mapping(self.key_mapping.clone());
            if !self.keyboard_enabled || self.key_input_focused {
                sim.release_all();
            }
        }
    }

    fn apply_key_input(&mut self, foot: FootSide) {
        let raw = match foot {
            FootSide::Left => self.left_key_input.clone(),
            FootSide::Right => self.right_key_input.clone(),
        };
        if let Some(norm) = normalize_key(&raw) {
            match foot {
                FootSide::Left => {
                    self.key_mapping.left = norm.clone();
                    self.left_key_input = norm;
                }
                FootSide::Right => {
                    self.key_mapping.right = norm.clone();
                    self.right_key_input = norm;
                }
            }
            self.key_mapping.save(&self.key_map_path);
            self.sync_live_params();
            self.error_banner = None;
        } else {
            self.error_banner = Some(format!(
                "Unsupported key '{}'. Use a-z, 0-9, space, enter, tab, shift, ctrl, or arrow keys.",
                raw.trim()
            ));
            self.left_key_input = self.key_mapping.left.clone();
            self.right_key_input = self.key_mapping.right.clone();
        }
    }

    fn start_pose_recording(&mut self, pose: CalibrationPose) {
        if !self.streaming {
            self.error_banner =
                Some("Start camera capture before recording a calibration pose.".to_string());
            return;
        }
        if let Ok(mut det) = self.detector.lock() {
            self.status_message = det.start_recording(pose);
            self.last_metrics.toe = det.readout();
        }
        if let Ok(mut sim) = self.key_sim.lock() {
            sim.release_all();
        }
        self.error_banner = None;
    }

    fn finish_pose_recording(&mut self) {
        if let Ok(mut det) = self.detector.lock() {
            self.status_message = det.finish_recording();
            self.last_metrics.toe = det.readout();
        }
    }

    fn clear_calibration(&mut self) {
        if let Ok(mut det) = self.detector.lock() {
            self.status_message = det.clear_calibration();
            self.last_metrics.toe = det.readout();
        }
        if let Ok(mut sim) = self.key_sim.lock() {
            sim.release_all();
        }
    }

    fn refresh_cameras(&mut self) {
        if self.streaming {
            return;
        }
        let list = query_webcams_safe();
        self.cameras = list;
        if self.selected_camera >= self.cameras.len() {
            self.selected_camera = 0;
        }
        self.error_banner = None;
        self.status_message = if self.cameras.is_empty() {
            "No webcams detected. Connect a camera and click Refresh.".to_string()
        } else {
            format!("Detected {} webcam(s).", self.cameras.len())
        };
    }

    fn start_capture(&mut self, ctx: &egui::Context) {
        if self.streaming || !matches!(self.model_state, ModelState::Ready { .. }) {
            return;
        }
        let Some(device) = self.cameras.get(self.selected_camera).cloned() else {
            self.error_banner =
                Some("No webcam selected. Connect a camera and click Refresh.".to_string());
            return;
        };

        let (req_w, req_h) = CAMERA_RESOLUTIONS[self.selected_cam_res];
        self.sync_live_params();

        self.error_banner = None;
        self.stop_signal.store(false, Ordering::SeqCst);
        if let Ok(mut out) = self.worker_outcome.lock() {
            *out = None;
        }

        let stop_signal = Arc::clone(&self.stop_signal);
        let live_params = Arc::clone(&self.live_params);
        let shared_frame = Arc::clone(&self.shared_frame);
        let worker_outcome = Arc::clone(&self.worker_outcome);
        let model_slot = Arc::clone(&self.model_slot);
        let detector = Arc::clone(&self.detector);
        let key_sim = Arc::clone(&self.key_sim);
        let show_crop_boxes = self.show_crop_boxes;
        let repaint_ctx = ctx.clone();

        self.streaming = true;
        self.status_message = format!("Opening {} at {}x{}...", device.name, req_w, req_h);

        let handle = thread::spawn(move || {
            let mut outcome_err: Option<String> = None;

            let maybe_session = model_slot.lock().ok().and_then(|mut g| g.take());
            let Some(mut session) = maybe_session else {
                if let Ok(mut out) = worker_outcome.lock() {
                    *out = Some(WorkerOutcome {
                        error: Some("ONNX model session is currently unavailable.".to_string()),
                    });
                }
                repaint_ctx.request_repaint();
                return;
            };

            let cam_result = ActiveCamera::open(device.index.clone(), req_w, req_h, 30);
            match cam_result {
                Ok(mut camera) => {
                    let cam_summary = camera.info_summary();
                    let mut timestamps: VecDeque<Instant> = VecDeque::with_capacity(32);
                    let mut seq = 0u64;

                    while !stop_signal.load(Ordering::Relaxed) {
                        let frame = match camera.read_rgb_frame() {
                            Ok(f) => f,
                            Err(err) => {
                                outcome_err = Some(format!("Camera frame error: {err}"));
                                break;
                            }
                        };

                        let params = live_params.lock().map(|g| *g).unwrap_or(LiveParams {
                            model_size: DEFAULT_MODEL_SIZE,
                            contour: ContourSettings::default(),
                            tuning: ToeTuning::default(),
                            keyboard_enabled: false,
                            keyboard_blocked: false,
                        });

                        let t0 = Instant::now();
                        let probs = match session.predict_probabilities(
                            &frame.rgb,
                            frame.width,
                            frame.height,
                            params.model_size,
                        ) {
                            Ok(p) => p,
                            Err(err) => {
                                outcome_err = Some(format!("ONNX inference error: {err}"));
                                break;
                            }
                        };
                        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;

                        let mut contour_out = apply_foot_contour(
                            &frame.rgb,
                            &probs,
                            frame.width,
                            frame.height,
                            params.contour,
                        );

                        // Run toe-curl embedding inference when recording calibration or active
                        let should_run_curl = detector
                            .lock()
                            .map(|d| d.is_recording() || d.is_calibrated())
                            .unwrap_or(false);

                        let mut curl_ms = 0.0f32;
                        let toe_readout = if should_run_curl {
                            let tc = Instant::now();
                            let mid = frame.width / 2;
                            let left_crop = crop_foot_region(
                                &frame.rgb,
                                &contour_out.mask,
                                frame.width,
                                frame.height,
                                0,
                                mid,
                                0.12,
                            );
                            let right_crop = crop_foot_region(
                                &frame.rgb,
                                &contour_out.mask,
                                frame.width,
                                frame.height,
                                mid,
                                frame.width,
                                0.12,
                            );

                            match session.extract_pair_embeddings(
                                &left_crop.rgb,
                                left_crop.width,
                                left_crop.height,
                                &right_crop.rgb,
                                right_crop.width,
                                right_crop.height,
                                params.model_size,
                            ) {
                                Ok((left_emb, right_emb)) => {
                                    curl_ms = tc.elapsed().as_secs_f32() * 1000.0;
                                    if let Ok(mut det) = detector.lock() {
                                        det.update_embeddings(
                                            &left_emb,
                                            &right_emb,
                                            left_crop.bbox,
                                            right_crop.bbox,
                                            params.model_size,
                                            params.tuning,
                                        );
                                        let blocked = !det.is_calibrated()
                                            || det.is_recording()
                                            || params.keyboard_blocked
                                            || !params.keyboard_enabled;
                                        if let Ok(mut sim) = key_sim.lock() {
                                            sim.update(det.curled_map(), blocked);
                                        }
                                        det.readout()
                                    } else {
                                        ToeReadout::default()
                                    }
                                }
                                Err(err) => {
                                    outcome_err = Some(format!("Toe embedding error: {err}"));
                                    break;
                                }
                            }
                        } else {
                            if let Ok(mut sim) = key_sim.lock() {
                                sim.release_all();
                            }
                            detector
                                .lock()
                                .map(|d| d.readout())
                                .unwrap_or_default()
                        };

                        if show_crop_boxes {
                            const BOX_RGB: [u8; 3] = [148, 163, 184];
                            for bbox in [toe_readout.left_box, toe_readout.right_box].into_iter().flatten() {
                                draw_rect_outline(
                                    &mut contour_out.annotated_rgb,
                                    frame.width,
                                    frame.height,
                                    bbox.x0,
                                    bbox.y0,
                                    bbox.x1,
                                    bbox.y1,
                                    BOX_RGB,
                                );
                            }
                        }

                        let now = Instant::now();
                        if timestamps.len() == 30 {
                            timestamps.pop_front();
                        }
                        timestamps.push_back(now);
                        let fps = if timestamps.len() >= 2 {
                            let span = timestamps
                                .back()
                                .unwrap()
                                .duration_since(*timestamps.front().unwrap())
                                .as_secs_f32()
                                .max(1e-6);
                            (timestamps.len() - 1) as f32 / span
                        } else {
                            0.0
                        };

                        seq += 1;
                        let metrics = FrameMetrics {
                            frame_w: frame.width,
                            frame_h: frame.height,
                            model_size: params.model_size,
                            infer_ms,
                            curl_ms,
                            fps,
                            area_percent: contour_out.area_percent,
                            component_count: contour_out.component_count,
                            camera_summary: cam_summary.clone(),
                            toe: toe_readout,
                        };

                        if let Ok(mut shared) = shared_frame.lock() {
                            *shared = Some(SharedFrame {
                                seq,
                                width: frame.width,
                                height: frame.height,
                                annotated_rgb: contour_out.annotated_rgb,
                                raw_rgb: frame.rgb,
                                metrics,
                            });
                        }
                        repaint_ctx.request_repaint();
                    }
                }
                Err(err) => {
                    outcome_err = Some(format!("{err:#}"));
                }
            }

            if let Ok(mut sim) = key_sim.lock() {
                sim.release_all();
            }
            if let Ok(mut guard) = model_slot.lock() {
                *guard = Some(session);
            }
            if let Ok(mut out) = worker_outcome.lock() {
                *out = Some(WorkerOutcome { error: outcome_err });
            }
            repaint_ctx.request_repaint();
        });

        self.worker_handle = Some(handle);
    }

    fn stop_capture(&mut self) {
        if !self.streaming {
            return;
        }
        self.stop_signal.store(true, Ordering::SeqCst);
        if let Ok(mut sim) = self.key_sim.lock() {
            sim.release_all();
        }
        self.status_message = "Stopping camera stream...".to_string();
    }

    fn join_worker_blocking(&mut self) {
        self.stop_signal.store(true, Ordering::SeqCst);
        if let Ok(mut sim) = self.key_sim.lock() {
            sim.release_all();
        }
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
        self.streaming = false;
    }

    fn save_snapshot(&mut self) {
        let snapshot_data = self.shared_frame.lock().ok().and_then(|g| {
            g.as_ref().map(|f| {
                (
                    f.width as u32,
                    f.height as u32,
                    f.annotated_rgb.clone(),
                    f.raw_rgb.clone(),
                )
            })
        });

        let Some((w, h, annotated, raw)) = snapshot_data else {
            return;
        };

        if let Err(err) = std::fs::create_dir_all(&self.output_dir) {
            self.error_banner = Some(format!("Could not create output directory: {err}"));
            return;
        }

        let stamp = Local::now().format("%Y%m%d_%H%M%S");
        let annotated_path = self.output_dir.join(format!("snapshot_{stamp}.png"));
        let raw_path = self
            .output_dir
            .join(format!("snapshot_{stamp}_original.png"));

        let save_annotated =
            image::save_buffer(&annotated_path, &annotated, w, h, image::ColorType::Rgb8);
        let save_raw = image::save_buffer(&raw_path, &raw, w, h, image::ColorType::Rgb8);

        match (save_annotated, save_raw) {
            (Ok(()), Ok(())) => {
                self.error_banner = None;
                self.status_message = format!("Saved snapshot to {}", annotated_path.display());
            }
            (Err(e), _) | (_, Err(e)) => {
                self.error_banner = Some(format!("Failed to save snapshot: {e}"));
            }
        }
    }

    fn open_output_folder(&mut self) {
        let _ = std::fs::create_dir_all(&self.output_dir);
        let target =
            std::fs::canonicalize(&self.output_dir).unwrap_or_else(|_| self.output_dir.clone());
        #[cfg(target_os = "windows")]
        let res = std::process::Command::new("explorer").arg(&target).spawn();
        #[cfg(target_os = "macos")]
        let res = std::process::Command::new("open").arg(&target).spawn();
        #[cfg(all(unix, not(target_os = "macos")))]
        let res = std::process::Command::new("xdg-open").arg(&target).spawn();

        if let Err(err) = res {
            self.error_banner = Some(format!("Unable to open output folder: {err}"));
        }
    }

    fn poll_background_events(&mut self, ctx: &egui::Context) {
        if matches!(self.model_state, ModelState::Loading) {
            let outcome = self.model_load_result.lock().ok().and_then(|mut g| g.take());
            if let Some(res) = outcome {
                match res {
                    Ok((provider, load_secs)) => {
                        self.status_message =
                            format!("FootNet ONNX ready ({provider}) in {load_secs:.2}s.");
                        self.model_state = ModelState::Ready { provider };
                        if self.demo_image.is_some() {
                            self.demo_dirty = true;
                        }
                    }
                    Err(msg) => {
                        self.status_message = "Model failed to load.".to_string();
                        self.error_banner = Some(msg);
                        self.model_state = ModelState::Failed;
                    }
                }
            }
        }

        if self.streaming {
            let outcome = self.worker_outcome.lock().ok().and_then(|mut g| g.take());
            if let Some(outcome) = outcome {
                if let Some(handle) = self.worker_handle.take() {
                    let _ = handle.join();
                }
                self.streaming = false;
                if let Some(err) = outcome.error {
                    self.error_banner = Some(err);
                    self.status_message = "Capture stopped due to an error.".to_string();
                } else {
                    self.status_message = "Capture stopped.".to_string();
                }
            }
        }

        // Render interactive demo image simulation when requested via --demo-image
        if self.demo_dirty && !self.streaming && matches!(self.model_state, ModelState::Ready { .. }) {
            self.demo_dirty = false;
            self.run_demo_simulation(ctx);
        }

        let maybe_frame = self.shared_frame.lock().ok().and_then(|guard| {
            guard.as_ref().and_then(|f| {
                if f.seq != self.rendered_seq {
                    Some((
                        f.seq,
                        f.width,
                        f.height,
                        f.annotated_rgb.clone(),
                        f.metrics.clone(),
                    ))
                } else {
                    None
                }
            })
        });

        if let Some((seq, w, h, rgb, metrics)) = maybe_frame {
            let color_image = ColorImage::from_rgb([w, h], &rgb);
            match &mut self.texture {
                Some(handle) => handle.set(color_image, TextureOptions::LINEAR),
                None => {
                    self.texture = Some(ctx.load_texture(
                        "curlbeat_live_frame",
                        color_image,
                        TextureOptions::LINEAR,
                    ));
                }
            }
            self.rendered_seq = seq;
            if self.streaming && metrics.toe.recording.is_none() {
                self.status_message = format!("Streaming · {}", metrics.camera_summary);
            }
            self.last_metrics = metrics;
        }
    }

    fn run_demo_simulation(&mut self, ctx: &egui::Context) {
        let Some((raw_rgb, w, h, label)) = self.demo_image.clone() else {
            return;
        };
        let Ok(mut slot) = self.model_slot.lock() else {
            return;
        };
        let Some(session) = slot.as_mut() else {
            return;
        };

        // Warmup once on first render for realistic steady-state GPU timing
        if self.rendered_seq == 0 {
            let _ = session.predict_probabilities(&raw_rgb, w, h, self.selected_model_size);
        }

        let t0 = Instant::now();
        let Ok(probs) = session.predict_probabilities(&raw_rgb, w, h, self.selected_model_size) else {
            return;
        };
        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut contour_out = apply_foot_contour(
            &raw_rgb,
            &probs,
            w,
            h,
            ContourSettings {
                threshold: self.threshold,
                largest_only: !self.all_components,
                fill_mask: self.fill_mask,
                contour_thickness: self.contour_thickness,
            },
        );

        let mid = w / 2;
        let left_crop = crop_foot_region(&raw_rgb, &contour_out.mask, w, h, 0, mid, 0.12);
        let right_crop = crop_foot_region(&raw_rgb, &contour_out.mask, w, h, mid, w, 0.12);

        if self.show_crop_boxes {
            const BOX_RGB: [u8; 3] = [148, 163, 184];
            for bbox in [left_crop.bbox, right_crop.bbox].into_iter().flatten() {
                draw_rect_outline(
                    &mut contour_out.annotated_rgb,
                    w,
                    h,
                    bbox.x0,
                    bbox.y0,
                    bbox.x1,
                    bbox.y1,
                    BOX_RGB,
                );
            }
        }

        let color_image = ColorImage::from_rgb([w, h], &contour_out.annotated_rgb);
        match &mut self.texture {
            Some(handle) => handle.set(color_image, TextureOptions::LINEAR),
            None => {
                self.texture = Some(ctx.load_texture(
                    "curlbeat_live_frame",
                    color_image,
                    TextureOptions::LINEAR,
                ));
            }
        }

        self.rendered_seq += 1;
        let est_fps = (1000.0 / infer_ms.max(1.0)).min(30.0);
        self.last_metrics = FrameMetrics {
            frame_w: w,
            frame_h: h,
            model_size: self.selected_model_size,
            infer_ms,
            curl_ms: 0.0,
            fps: est_fps,
            area_percent: contour_out.area_percent,
            component_count: contour_out.component_count,
            camera_summary: format!("Demo simulation ({label})"),
            toe: ToeReadout {
                left_score: Some(0.18),
                right_score: Some(0.82),
                left_curled: false,
                right_curled: true,
                left_box: left_crop.bbox,
                right_box: right_crop.bbox,
                recording: None,
                open_samples: 0,
                curled_samples: 0,
                open_ready: true,
                curled_ready: true,
                calibrated: true,
            },
        };
        self.status_message = format!("Demo simulation · {label} ({w}x{h})");

        if let Ok(mut shared) = self.shared_frame.lock() {
            *shared = Some(SharedFrame {
                seq: self.rendered_seq,
                width: w,
                height: h,
                annotated_rgb: contour_out.annotated_rgb,
                raw_rgb,
                metrics: self.last_metrics.clone(),
            });
        }
    }

    fn render_menu_bar(&mut self, ui: &mut egui::Ui) {
        let menu_frame = Frame::new()
            .fill(theme::SURFACE_PANEL)
            .inner_margin(Margin::symmetric(12, 6))
            .stroke(Stroke::new(1.0, theme::BORDER_DEFAULT));

        egui::Panel::top("top_menu_bar")
            .frame(menu_frame)
            .show(ui, |ui| {
                MenuBar::new().ui(ui, |ui| {
                    ui.menu_button("File", |ui| {
                        let model_ready = matches!(self.model_state, ModelState::Ready { .. });
                        if self.streaming {
                            if ui.button("Stop Capture").clicked() {
                                self.stop_capture();
                                ui.close();
                            }
                        } else if ui
                            .add_enabled(
                                model_ready && !self.cameras.is_empty(),
                                egui::Button::new("Start Capture"),
                            )
                            .clicked()
                        {
                            self.start_capture(ui.ctx());
                            ui.close();
                        }

                        if ui
                            .add_enabled(self.texture.is_some(), egui::Button::new("Save Snapshot"))
                            .clicked()
                        {
                            self.save_snapshot();
                            ui.close();
                        }

                        if ui.button("Open Output Folder").clicked() {
                            self.open_output_folder();
                            ui.close();
                        }

                        ui.separator();

                        if ui.button("Exit").clicked() {
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    });

                    ui.menu_button("View", |ui| {
                        let mut changed = false;
                        changed |= ui.checkbox(&mut self.fill_mask, "Fill mask overlay").changed();
                        changed |= ui
                            .checkbox(&mut self.all_components, "All components (both feet)")
                            .changed();
                        ui.checkbox(&mut self.show_hud_badge, "Show live overlay badge");
                        ui.checkbox(&mut self.show_crop_boxes, "Show foot crop boxes");
                        if changed {
                            self.sync_live_params();
                        }
                    });

                    ui.menu_button("Calibration", |ui| {
                        let rec = self
                            .detector
                            .lock()
                            .ok()
                            .and_then(|d| d.recording_pose());

                        if rec.is_some() {
                            if ui.button("Finish Recording").clicked() {
                                self.finish_pose_recording();
                                ui.close();
                            }
                        } else {
                            if ui
                                .add_enabled(self.streaming, egui::Button::new("Record OPEN Pose"))
                                .clicked()
                            {
                                self.start_pose_recording(CalibrationPose::Open);
                                ui.close();
                            }
                            if ui
                                .add_enabled(
                                    self.streaming,
                                    egui::Button::new("Record CURLED Pose"),
                                )
                                .clicked()
                            {
                                self.start_pose_recording(CalibrationPose::Curled);
                                ui.close();
                            }
                        }

                        ui.separator();

                        if ui.button("Clear Calibration").clicked() {
                            self.clear_calibration();
                            ui.close();
                        }
                        if ui.button("Calibration Tutorial...").clicked() {
                            self.show_calibration_modal = true;
                            ui.close();
                        }
                    });

                    ui.menu_button("Help", |ui| {
                        if ui.button("Calibration Tutorial").clicked() {
                            self.show_calibration_modal = true;
                            ui.close();
                        }
                        if ui.button("About & References").clicked() {
                            self.show_about_modal = true;
                            ui.close();
                        }
                    });

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (dot_color, badge_text) = if self.last_metrics.toe.recording.is_some() {
                            (theme::STATE_WARN, "CALIBRATING")
                        } else if self.streaming {
                            (theme::STATE_LIVE, "LIVE")
                        } else if self.demo_image.is_some() && self.rendered_seq > 0 {
                            (theme::ACCENT, "DEMO")
                        } else {
                            match &self.model_state {
                                ModelState::Loading => (theme::STATE_WARN, "LOADING"),
                                ModelState::Ready { .. } => (theme::TEXT_MUTED, "IDLE"),
                                ModelState::Failed => (theme::STATE_DANGER_TEXT, "ERROR"),
                            }
                        };

                        ui.label(
                            RichText::new(badge_text)
                                .monospace()
                                .size(11.0)
                                .color(dot_color),
                        );
                        let (rect, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                        ui.painter().circle_filled(rect.center(), 3.5, dot_color);
                    });
                });
            });
    }

    fn render_status_bar(&mut self, ui: &mut egui::Ui) {
        let status_frame = Frame::new()
            .fill(theme::SURFACE_PANEL)
            .inner_margin(Margin::symmetric(14, 7))
            .stroke(Stroke::new(1.0, theme::BORDER_DEFAULT));

        egui::Panel::bottom("bottom_status_bar")
            .frame(status_frame)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&self.status_message)
                            .size(12.0)
                            .color(theme::TEXT_BODY),
                    );

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let telemetry = if self.rendered_seq > 0 {
                            let m = &self.last_metrics;
                            if m.curl_ms > 0.0 {
                                format!(
                                    "{}x{}  |  Model {}px  |  Seg {:.1}ms  |  Curl {:.1}ms  |  {:.1} FPS  |  Foot {:.1}% ({})",
                                    m.frame_w,
                                    m.frame_h,
                                    m.model_size,
                                    m.infer_ms,
                                    m.curl_ms,
                                    m.fps,
                                    m.area_percent,
                                    m.component_count,
                                )
                            } else {
                                format!(
                                    "{}x{}  |  Model {}px  |  Seg {:.1}ms  |  {:.1} FPS  |  Foot {:.1}% ({})",
                                    m.frame_w,
                                    m.frame_h,
                                    m.model_size,
                                    m.infer_ms,
                                    m.fps,
                                    m.area_percent,
                                    m.component_count,
                                )
                            }
                        } else {
                            "No frames captured yet".to_string()
                        };

                        ui.label(
                            RichText::new(telemetry)
                                .monospace()
                                .size(11.5)
                                .color(theme::TEXT_MUTED),
                        );
                    });
                });
            });
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        let sidebar_frame = Frame::new()
            .fill(theme::SURFACE_PANEL)
            .inner_margin(Margin::symmetric(16, 14))
            .stroke(Stroke::new(1.0, theme::BORDER_DEFAULT));

        egui::Panel::left("control_sidebar")
            .exact_size(312.0)
            .resizable(false)
            .frame(sidebar_frame)
            .show(ui, |ui| {
                // Pin primary action controls cleanly at bottom of sidebar so Start Capture is always visible
                egui::Panel::bottom("sidebar_actions_footer")
                    .frame(
                        Frame::new()
                            .fill(theme::SURFACE_PANEL)
                            .inner_margin(Margin {
                                left: 0,
                                right: 0,
                                top: 10,
                                bottom: 0,
                            }),
                    )
                    .show_separator_line(true)
                    .show(ui, |ui| {
                        let model_ready = matches!(self.model_state, ModelState::Ready { .. });
                        let can_click = if self.streaming {
                            true
                        } else {
                            model_ready && (!self.cameras.is_empty() || self.demo_image.is_some())
                        };
                        let (btn_text, btn_fill) = if self.streaming {
                            ("Stop Capture", theme::STATE_DANGER_FILL)
                        } else {
                            ("Start Capture", theme::ACCENT_FILL)
                        };

                        let primary_btn = egui::Button::new(
                            RichText::new(btn_text)
                                .size(14.0)
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        )
                        .fill(if can_click {
                            btn_fill
                        } else {
                            theme::SURFACE_ELEVATED
                        })
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(6))
                        .min_size(Vec2::new(276.0, 36.0));

                        if ui.add_enabled(can_click, primary_btn).clicked() {
                            if self.streaming {
                                self.stop_capture();
                            } else {
                                self.start_capture(ui.ctx());
                            }
                        }

                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    self.texture.is_some(),
                                    egui::Button::new("Save Snapshot")
                                        .min_size(Vec2::new(134.0, 28.0)),
                                )
                                .clicked()
                            {
                                self.save_snapshot();
                            }
                            if ui
                                .add(
                                    egui::Button::new("Calibration Guide")
                                        .min_size(Vec2::new(134.0, 28.0)),
                                )
                                .clicked()
                            {
                                self.show_calibration_modal = true;
                            }
                        });
                    });

                egui::ScrollArea::vertical().show(ui, |ui| {
                    // Product header
                    ui.label(
                        RichText::new("CurlBeat")
                            .size(18.0)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new("Pre-alpha foot contour & toe-curl prototype")
                            .size(12.0)
                            .color(theme::TEXT_MUTED),
                    );

                    ui.add_space(4.0);
                    let runtime_label = match &self.model_state {
                        ModelState::Loading => "Runtime: loading FootNet ONNX...".to_string(),
                        ModelState::Ready { provider } => format!("Runtime: ONNX · {provider}"),
                        ModelState::Failed => "Runtime: model unavailable".to_string(),
                    };
                    ui.label(
                        RichText::new(runtime_label)
                            .monospace()
                            .size(11.5)
                            .color(theme::ACCENT),
                    );

                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);

                    // Section 1: Camera Source
                    section_heading(ui, "CAMERA SOURCE");
                    ui.add_space(4.0);

                    ui.add_enabled_ui(!self.streaming, |ui| {
                        ui.label(RichText::new("Webcam").size(12.0).color(theme::TEXT_MUTED));
                        ui.horizontal(|ui| {
                            let selected_label = self
                                .cameras
                                .get(self.selected_camera)
                                .map(WebcamDevice::display_label)
                                .unwrap_or_else(|| {
                                    if self.demo_image.is_some() {
                                        "Simulated Webcam (Demo)".to_string()
                                    } else {
                                        "No webcam detected".to_string()
                                    }
                                });

                            egui::ComboBox::from_id_salt("webcam_selector")
                                .width(204.0)
                                .selected_text(selected_label)
                                .show_ui(ui, |ui| {
                                    for (idx, cam) in self.cameras.iter().enumerate() {
                                        ui.selectable_value(
                                            &mut self.selected_camera,
                                            idx,
                                            cam.display_label(),
                                        );
                                    }
                                });

                            if ui.button("Refresh").clicked() {
                                self.refresh_cameras();
                            }
                        });

                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("Capture resolution")
                                .size(12.0)
                                .color(theme::TEXT_MUTED),
                        );
                        let (cw, ch) = CAMERA_RESOLUTIONS[self.selected_cam_res];
                        egui::ComboBox::from_id_salt("cam_res_selector")
                            .width(276.0)
                            .selected_text(format!("{cw} x {ch}"))
                            .show_ui(ui, |ui| {
                                for (idx, &(w, h)) in CAMERA_RESOLUTIONS.iter().enumerate() {
                                    ui.selectable_value(
                                        &mut self.selected_cam_res,
                                        idx,
                                        format!("{w} x {h}"),
                                    );
                                }
                            });
                    });

                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(6.0);

                    // Section 2: Model Input Resolution
                    section_heading(ui, "MODEL INPUT (ONNX)");
                    ui.add_space(4.0);

                    let prev_size = self.selected_model_size;
                    egui::ComboBox::from_id_salt("model_size_selector")
                        .width(276.0)
                        .selected_text(format!(
                            "{} x {}",
                            self.selected_model_size, self.selected_model_size
                        ))
                        .show_ui(ui, |ui| {
                            for &sz in MODEL_SIZE_CHOICES {
                                let label = if sz == 384 {
                                    format!("{sz} x {sz}  (training size)")
                                } else if sz == 256 {
                                    format!("{sz} x {sz}  (fast default)")
                                } else {
                                    format!("{sz} x {sz}")
                                };
                                ui.selectable_value(&mut self.selected_model_size, sz, label);
                            }
                        });
                    if self.selected_model_size != prev_size {
                        self.sync_live_params();
                    }

                    ui.add_space(8.0);
                    ui.separator();
                    ui.add_space(6.0);

                    // Section 3: Foot Contour
                    section_heading(ui, "FOOT CONTOUR");
                    ui.add_space(4.0);

                    let mut live_changed = false;
                    live_changed |= ui
                        .checkbox(&mut self.fill_mask, "Fill segmented mask")
                        .changed();
                    live_changed |= ui
                        .checkbox(&mut self.all_components, "All components (both feet)")
                        .changed();

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Contour width")
                                .size(12.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{} px", self.contour_thickness))
                                    .monospace()
                                    .size(12.0)
                                    .color(theme::TEXT_PRIMARY),
                            );
                        });
                    });
                    live_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.contour_thickness, 1..=6)
                                .show_value(false),
                        )
                        .changed();

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Mask threshold")
                                .size(12.0)
                                .color(theme::TEXT_MUTED),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{:.2}", self.threshold))
                                    .monospace()
                                    .size(12.0)
                                    .color(theme::TEXT_PRIMARY),
                            );
                        });
                    });
                    live_changed |= ui
                        .add(
                            egui::Slider::new(&mut self.threshold, 0.10..=0.90)
                                .step_by(0.01)
                                .show_value(false),
                        )
                        .changed();

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // Section 4: Toe-Curl Calibration
                    section_heading(ui, "TOE-CURL CALIBRATION");
                    ui.add_space(5.0);

                    let toe = self.last_metrics.toe.clone();
                    let open_str = if toe.recording == Some(CalibrationPose::Open) {
                        format!("Open: rec {}", toe.open_samples)
                    } else if toe.open_ready {
                        "Open: OK".to_string()
                    } else {
                        "Open: --".to_string()
                    };
                    let curled_str = if toe.recording == Some(CalibrationPose::Curled) {
                        format!("Curled: rec {}", toe.curled_samples)
                    } else if toe.curled_ready {
                        "Curled: OK".to_string()
                    } else {
                        "Curled: --".to_string()
                    };
                    let active_str = if toe.calibrated { "Active" } else { "Inactive" };

                    ui.label(
                        RichText::new(format!("{open_str}  ·  {curled_str}  ·  {active_str}"))
                            .monospace()
                            .size(11.5)
                            .color(if toe.calibrated {
                                theme::ACCENT
                            } else {
                                theme::TEXT_MUTED
                            }),
                    );

                    ui.add_space(6.0);
                    if let Some(pose) = toe.recording {
                        let count = match pose {
                            CalibrationPose::Open => toe.open_samples,
                            CalibrationPose::Curled => toe.curled_samples,
                        };
                        let finish_btn = egui::Button::new(
                            RichText::new(format!("Finish {} ({count} frames)", pose.label()))
                                .strong()
                                .color(theme::TEXT_PRIMARY),
                        )
                        .fill(theme::STATE_WARN)
                        .min_size(Vec2::new(276.0, 32.0));
                        if ui.add(finish_btn).clicked() {
                            self.finish_pose_recording();
                        }
                    } else {
                        ui.horizontal(|ui| {
                            if ui
                                .add_enabled(
                                    self.streaming,
                                    egui::Button::new("Record Open").min_size(Vec2::new(104.0, 30.0)),
                                )
                                .clicked()
                            {
                                self.start_pose_recording(CalibrationPose::Open);
                            }
                            if ui
                                .add_enabled(
                                    self.streaming,
                                    egui::Button::new("Record Curled")
                                        .min_size(Vec2::new(108.0, 30.0)),
                                )
                                .clicked()
                            {
                                self.start_pose_recording(CalibrationPose::Curled);
                            }
                            if ui
                                .add(egui::Button::new("Clear").min_size(Vec2::new(50.0, 30.0)))
                                .clicked()
                            {
                                self.clear_calibration();
                            }
                        });
                    }

                    ui.add_space(4.0);
                    egui::CollapsingHeader::new(
                        RichText::new("Detection tuning").size(12.0).color(theme::TEXT_MUTED),
                    )
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Press threshold").size(12.0).color(theme::TEXT_MUTED));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{:.2}", self.tuning.high_threshold))
                                        .monospace()
                                        .size(12.0),
                                );
                            });
                        });
                        if ui
                            .add(
                                egui::Slider::new(&mut self.tuning.high_threshold, 0.40..=0.95)
                                    .step_by(0.01)
                                    .show_value(false),
                            )
                            .changed()
                        {
                            if self.tuning.low_threshold >= self.tuning.high_threshold - 0.05 {
                                self.tuning.low_threshold = (self.tuning.high_threshold - 0.05).max(0.05);
                            }
                            live_changed = true;
                        }

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Release threshold").size(12.0).color(theme::TEXT_MUTED));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{:.2}", self.tuning.low_threshold))
                                        .monospace()
                                        .size(12.0),
                                );
                            });
                        });
                        if ui
                            .add(
                                egui::Slider::new(&mut self.tuning.low_threshold, 0.05..=0.70)
                                    .step_by(0.01)
                                    .show_value(false),
                            )
                            .changed()
                        {
                            if self.tuning.low_threshold >= self.tuning.high_threshold - 0.05 {
                                self.tuning.high_threshold = (self.tuning.low_threshold + 0.05).min(0.95);
                            }
                            live_changed = true;
                        }

                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Debounce frames").size(12.0).color(theme::TEXT_MUTED));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("{}", self.tuning.debounce_frames))
                                        .monospace()
                                        .size(12.0),
                                );
                            });
                        });
                        live_changed |= ui
                            .add(
                                egui::Slider::new(&mut self.tuning.debounce_frames, 1..=6)
                                    .show_value(false),
                            )
                            .changed();
                    });

                    ui.add_space(12.0);
                    ui.separator();
                    ui.add_space(8.0);

                    // Section 5: Keyboard Output (2K Split)
                    section_heading(ui, "KEYBOARD OUTPUT (2K SPLIT)");
                    ui.add_space(5.0);

                    live_changed |= ui
                        .checkbox(&mut self.keyboard_enabled, "Enable keyboard emulation")
                        .changed();

                    let mut focused = false;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Left:").size(12.0).color(theme::TEXT_MUTED));
                        let left_resp = ui.add(
                            egui::TextEdit::singleline(&mut self.left_key_input)
                                .desired_width(64.0)
                                .font(egui::TextStyle::Monospace),
                        );
                        focused |= left_resp.has_focus();
                        if left_resp.lost_focus() {
                            self.apply_key_input(FootSide::Left);
                        }

                        ui.add_space(10.0);
                        ui.label(RichText::new("Right:").size(12.0).color(theme::TEXT_MUTED));
                        let right_resp = ui.add(
                            egui::TextEdit::singleline(&mut self.right_key_input)
                                .desired_width(64.0)
                                .font(egui::TextStyle::Monospace),
                        );
                        focused |= right_resp.has_focus();
                        if right_resp.lost_focus() {
                            self.apply_key_input(FootSide::Right);
                        }
                    });
                    if focused != self.key_input_focused {
                        self.key_input_focused = focused;
                        live_changed = true;
                    }

                    if live_changed {
                        self.sync_live_params();
                    }

                    if let Some(err) = &self.error_banner {
                        ui.add_space(10.0);
                        Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(185, 28, 28, 36))
                            .stroke(Stroke::new(1.0, theme::STATE_DANGER_FILL))
                            .corner_radius(CornerRadius::same(6))
                            .inner_margin(Margin::same(10))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new(err)
                                        .size(12.0)
                                        .color(theme::STATE_DANGER_TEXT),
                                );
                            });
                    }
                });
            });
    }

    fn render_viewport(&mut self, ui: &mut egui::Ui) {
        let viewport_frame = Frame::new()
            .fill(theme::SURFACE_PAGE)
            .inner_margin(Margin::same(14));

        egui::CentralPanel::default()
            .frame(viewport_frame)
            .show(ui, |ui| {
                // Bottom Left/Right foot curl meter bar inside the main workspace
                let meter_height = 58.0;
                let gap = 10.0;
                let avail = ui.available_size();
                let video_h = (avail.y - meter_height - gap).max(120.0);
                let (outer_rect, _) =
                    ui.allocate_exact_size(Vec2::new(avail.x, video_h), Sense::hover());

                let painter = ui.painter_at(outer_rect);
                painter.rect(
                    outer_rect,
                    CornerRadius::same(8),
                    Color32::from_rgb(12, 16, 21),
                    Stroke::new(1.0, theme::BORDER_DEFAULT),
                    egui::StrokeKind::Inside,
                );

                if let Some(tex) = &self.texture {
                    let tex_size = tex.resolution_vec2();
                    let inner_rect = outer_rect.shrink(2.0);
                    let scale = (inner_rect.width() / tex_size.x)
                        .min(inner_rect.height() / tex_size.y)
                        .max(0.01);
                    let draw_size = tex_size * scale;
                    let draw_rect = Rect::from_center_size(inner_rect.center(), draw_size);

                    painter.image(
                        tex.id(),
                        draw_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );

                    // Subtle center split guide for Left / Right feet
                    let mid_x = draw_rect.center().x;
                    painter.line_segment(
                        [Pos2::new(mid_x, draw_rect.top()), Pos2::new(mid_x, draw_rect.bottom())],
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 55)),
                    );

                    if self.show_hud_badge && (self.streaming || self.demo_image.is_some()) {
                        let badge_pos = draw_rect.min + Vec2::new(12.0, 12.0);
                        let badge_text = format!(
                            "{:.1} FPS  ·  Seg {:.1} ms  ·  {}px",
                            self.last_metrics.fps,
                            self.last_metrics.infer_ms,
                            self.last_metrics.model_size
                        );
                        let galley = painter.layout_no_wrap(
                            badge_text,
                            egui::FontId::monospace(11.5),
                            theme::TEXT_PRIMARY,
                        );
                        let badge_rect = Rect::from_min_size(
                            badge_pos,
                            galley.size() + Vec2::new(16.0, 10.0),
                        );
                        painter.rect(
                            badge_rect,
                            CornerRadius::same(5),
                            Color32::from_rgba_unmultiplied(15, 20, 25, 205),
                            Stroke::new(1.0, theme::BORDER_DEFAULT),
                            egui::StrokeKind::Inside,
                        );
                        painter.galley(
                            badge_pos + Vec2::new(8.0, 5.0),
                            galley,
                            theme::TEXT_PRIMARY,
                        );
                    }

                    if let Some(pose) = self.last_metrics.toe.recording {
                        let banner = format!(
                            "RECORDING {} POSE — hold toes {} and click Finish",
                            pose.label(),
                            pose.label().to_ascii_lowercase()
                        );
                        let galley = painter.layout_no_wrap(
                            banner,
                            egui::FontId::proportional(13.0),
                            theme::TEXT_PRIMARY,
                        );
                        let b_size = galley.size() + Vec2::new(22.0, 12.0);
                        let b_rect = Rect::from_center_size(
                            Pos2::new(draw_rect.center().x, draw_rect.top() + 34.0),
                            b_size,
                        );
                        painter.rect(
                            b_rect,
                            CornerRadius::same(6),
                            Color32::from_rgba_unmultiplied(180, 83, 9, 225),
                            Stroke::new(1.0, theme::STATE_WARN),
                            egui::StrokeKind::Inside,
                        );
                        painter.galley(b_rect.min + Vec2::new(11.0, 6.0), galley, theme::TEXT_PRIMARY);
                    }
                } else {
                    // Minimalist viewfinder empty state
                    let center = outer_rect.center();
                    let half = 28.0;
                    let corner = 12.0;
                    let stroke = Stroke::new(1.5, theme::TEXT_MUTED);

                    let top_left = Pos2::new(center.x - half, center.y - half - 26.0);
                    let top_right = Pos2::new(center.x + half, center.y - half - 26.0);
                    let bot_left = Pos2::new(center.x - half, center.y + half - 26.0);
                    let bot_right = Pos2::new(center.x + half, center.y + half - 26.0);

                    painter.line_segment([top_left, top_left + Vec2::new(corner, 0.0)], stroke);
                    painter.line_segment([top_left, top_left + Vec2::new(0.0, corner)], stroke);
                    painter.line_segment([top_right, top_right - Vec2::new(corner, 0.0)], stroke);
                    painter.line_segment([top_right, top_right + Vec2::new(0.0, corner)], stroke);
                    painter.line_segment([bot_left, bot_left + Vec2::new(corner, 0.0)], stroke);
                    painter.line_segment([bot_left, bot_left - Vec2::new(0.0, corner)], stroke);
                    painter.line_segment([bot_right, bot_right - Vec2::new(corner, 0.0)], stroke);
                    painter.line_segment([bot_right, bot_right - Vec2::new(0.0, corner)], stroke);
                    painter.circle_stroke(
                        Pos2::new(center.x, center.y - 26.0),
                        8.0,
                        Stroke::new(1.5, theme::ACCENT),
                    );

                    painter.text(
                        Pos2::new(center.x, center.y + 22.0),
                        egui::Align2::CENTER_CENTER,
                        "No active camera feed",
                        egui::FontId::proportional(15.0),
                        theme::TEXT_PRIMARY,
                    );
                    painter.text(
                        Pos2::new(center.x, center.y + 44.0),
                        egui::Align2::CENTER_CENTER,
                        "Select a webcam and resolution, then click Start Capture.",
                        egui::FontId::proportional(12.5),
                        theme::TEXT_MUTED,
                    );
                }

                ui.add_space(gap);

                // Left & Right foot curl meters
                let toe = &self.last_metrics.toe;
                let col_w = ((avail.x - 12.0) * 0.5).max(160.0);
                ui.horizontal(|ui| {
                    render_foot_meter(
                        ui,
                        col_w,
                        "LEFT FOOT",
                        &self.key_mapping.left,
                        toe.left_score,
                        toe.left_curled,
                        self.tuning,
                    );
                    ui.add_space(12.0);
                    render_foot_meter(
                        ui,
                        col_w,
                        "RIGHT FOOT",
                        &self.key_mapping.right,
                        toe.right_score,
                        toe.right_curled,
                        self.tuning,
                    );
                });
            });
    }

    fn render_modals(&mut self, ctx: &egui::Context) {
        if self.show_calibration_modal {
            let mut open = self.show_calibration_modal;
            egui::Window::new("Calibration Tutorial")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .default_width(520.0)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new("How to calibrate CurlBeat for foot contouring & toe-curl input:")
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.add_space(8.0);

                    let steps = [
                        (
                            "1. Camera Framing & Lighting",
                            "Place the webcam 40-80 cm away with even lighting and a contrasting matte floor. Keep the left foot in the left half and right foot in the right half of the frame.",
                        ),
                        (
                            "2. Resolution & Mask",
                            "Start at 640x480 capture and 256x256 model input for low latency (or 384x384 for tighter contours). Keep 'All components' checked for two feet and tune Mask threshold (0.45-0.60) until contours look clean.",
                        ),
                        (
                            "3. Record OPEN Pose",
                            "Click Start Capture, relax your toes flat/open, click 'Record Open', hold steady for ~2-3 seconds (>= 8 frames), then click Finish.",
                        ),
                        (
                            "4. Record CURLED Pose",
                            "Curl your toes downward/closed, click 'Record Curled', hold steady for ~2-3 seconds (>= 8 frames), then click Finish. Calibration activates automatically and is saved to output/calibration.json.",
                        ),
                        (
                            "5. Tune Thresholds & Keyboard Output",
                            "Watch the Left/Right curl meters move between 0.00 and 1.00. Adjust Press/Release hysteresis under Detection tuning if needed, then enable Keyboard output (default F / J for 2K split mode).",
                        ),
                    ];

                    for (title, body) in steps {
                        ui.label(RichText::new(title).strong().color(theme::ACCENT));
                        ui.label(RichText::new(body).color(theme::TEXT_BODY));
                        ui.add_space(6.0);
                    }
                });
            self.show_calibration_modal = open;
        }

        if self.show_about_modal {
            let mut open = self.show_about_modal;
            egui::Window::new("About CurlBeat")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .default_width(520.0)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new("CurlBeat — Pre-Alpha Prototype")
                            .strong()
                            .size(14.0)
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        "CurlBeat is a pre-alpha modeling and computer-vision test inspired by foot-controlled rhythm game videos such as stomp.bit. There are no plans to evolve or actively maintain this project.",
                    );
                    ui.add_space(6.0);
                    ui.label(
                        "Using keyboard emulation as output proved an acceptable initial experiment — for example with BeatForge in 2K split mode — though it is still not an ideal control method.",
                    );

                    ui.add_space(10.0);
                    ui.separator();
                    ui.add_space(8.0);
                    ui.label(RichText::new("References").strong().color(theme::ACCENT));
                    ui.add_space(4.0);

                    ui.hyperlink_to(
                        "FootNet v1.0 Dataset & Pretrained Model (Zenodo, CC BY 4.0)",
                        "https://zenodo.org/records/20457253",
                    );
                    ui.hyperlink_to(
                        "stomp.bit (Video Inspiration)",
                        "https://www.instagram.com/stomp.bit/",
                    );
                    ui.hyperlink_to(
                        "BeatForge (2K Split Keyboard Test Reference)",
                        "https://jacksin2031.github.io/BeatForge/",
                    );
                });
            self.show_about_modal = open;
        }
    }
}

impl eframe::App for CurlBeatApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_background_events(&ctx);

        self.render_menu_bar(ui);
        self.render_status_bar(ui);
        self.render_sidebar(ui);
        self.render_viewport(ui);
        self.render_modals(&ctx);

        if self.streaming || matches!(self.model_state, ModelState::Loading) {
            ctx.request_repaint_after(Duration::from_millis(16));
        }

        if let Some(out_path) = self.screenshot_out.clone() {
            if self.rendered_seq > 0 && !self.screenshot_requested {
                self.demo_frames_drawn += 1;
                if self.demo_frames_drawn >= 3 {
                    self.screenshot_requested = true;
                    let close_ctx = ctx.clone();
                    ctx.request_screenshot(move |img| {
                        if let Some(parent) = out_path.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        let [w, h] = img.resolution();
                        let rgba: Vec<u8> = img
                            .pixels()
                            .iter()
                            .flat_map(|c| c.to_array())
                            .collect();
                        let _ = image::save_buffer(
                            &out_path,
                            &rgba,
                            w as u32,
                            h as u32,
                            image::ColorType::Rgba8,
                        );
                        close_ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        close_ctx.request_repaint();
                    });
                }
                ctx.request_repaint();
            }
        }
    }

    fn on_exit(&mut self) {
        self.join_worker_blocking();
    }
}

fn section_heading(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(11.0)
            .strong()
            .color(theme::TEXT_MUTED),
    );
}

fn render_foot_meter(
    ui: &mut egui::Ui,
    width: f32,
    title: &str,
    mapped_key: &str,
    score: Option<f32>,
    curled: bool,
    tuning: ToeTuning,
) {
    Frame::new()
        .fill(theme::SURFACE_PANEL)
        .stroke(Stroke::new(
            1.0,
            if curled {
                theme::ACCENT
            } else {
                theme::BORDER_DEFAULT
            },
        ))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_width((width - 26.0).max(120.0));
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("{title} [{}]", mapped_key.to_ascii_uppercase()))
                            .size(11.5)
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let (state_text, state_color) = if score.is_none() {
                            ("UNCALIBRATED", theme::TEXT_MUTED)
                        } else if curled {
                            ("CURLED", theme::ACCENT)
                        } else {
                            ("OPEN", theme::TEXT_BODY)
                        };
                        let val_text = score
                            .map(|s| format!("{s:.2}  {state_text}"))
                            .unwrap_or_else(|| state_text.to_string());
                        ui.label(
                            RichText::new(val_text)
                                .monospace()
                                .size(11.5)
                                .color(state_color),
                        );
                    });
                });

                ui.add_space(6.0);
                let bar_w = ui.available_width().max(40.0);
                let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 12.0), Sense::hover());
                let painter = ui.painter();

                painter.rect(
                    bar_rect,
                    CornerRadius::same(3),
                    theme::SURFACE_PAGE,
                    Stroke::new(1.0, theme::BORDER_SUBTLE),
                    egui::StrokeKind::Inside,
                );

                if let Some(s) = score {
                    let fill_w = (bar_rect.width() * s.clamp(0.0, 1.0)).max(0.0);
                    if fill_w > 0.5 {
                        let fill_rect =
                            Rect::from_min_size(bar_rect.min, Vec2::new(fill_w, bar_rect.height()));
                        painter.rect_filled(
                            fill_rect,
                            CornerRadius::same(3),
                            if curled {
                                theme::ACCENT_FILL
                            } else {
                                Color32::from_rgb(71, 85, 105)
                            },
                        );
                    }

                    // Draw release (low) and press (high) hysteresis markers
                    for thr in [tuning.low_threshold, tuning.high_threshold] {
                        let tx = bar_rect.left() + bar_rect.width() * thr.clamp(0.0, 1.0);
                        painter.line_segment(
                            [
                                Pos2::new(tx, bar_rect.top() - 1.0),
                                Pos2::new(tx, bar_rect.bottom() + 1.0),
                            ],
                            Stroke::new(1.0, theme::TEXT_PRIMARY),
                        );
                    }
                }
            });
        });
}

/// Runs webcam enumeration on a clean worker thread to avoid COM apartment conflicts with the UI thread.
fn query_webcams_safe() -> Vec<WebcamDevice> {
    thread::spawn(|| list_webcams().unwrap_or_default())
        .join()
        .unwrap_or_default()
}

pub fn default_model_path() -> PathBuf {
    let cwd_candidate = Path::new("models").join("footnet.onnx");
    if cwd_candidate.exists() {
        return cwd_candidate;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let exe_candidate = dir.join("models").join("footnet.onnx");
            if exe_candidate.exists() {
                return exe_candidate;
            }
        }
    }
    cwd_candidate
}
