use anyhow::{Context, Result};
use nokhwa::{
    pixel_format::RgbFormat,
    query,
    utils::{
        ApiBackend, CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType,
    },
    Camera,
};

pub const CAMERA_RESOLUTIONS: &[(u32, u32)] = &[
    (320, 240),
    (640, 480),
    (800, 600),
    (960, 540),
    (1280, 720),
    (1920, 1080),
];

#[derive(Clone, Debug)]
pub struct WebcamDevice {
    pub index: CameraIndex,
    pub name: String,
}

impl WebcamDevice {
    pub fn display_label(&self) -> String {
        match &self.index {
            CameraIndex::Index(i) => format!("{i}: {}", self.name),
            CameraIndex::String(s) => format!("{s}: {}", self.name),
        }
    }
}

pub struct CapturedFrame {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

pub fn list_webcams() -> Result<Vec<WebcamDevice>> {
    let devices = query(ApiBackend::Auto).context("Failed to enumerate system webcams")?;
    Ok(devices
        .into_iter()
        .map(|info| WebcamDevice {
            index: info.index().clone(),
            name: info.human_name(),
        })
        .collect())
}

pub struct ActiveCamera {
    camera: Camera,
    actual_width: u32,
    actual_height: u32,
    format_label: String,
}

impl ActiveCamera {
    pub fn open(index: CameraIndex, width: u32, height: u32, fps: u32) -> Result<Self> {
        let initial =
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
        let mut camera =
            Camera::new(index.clone(), initial).context("Unable to open selected webcam")?;

        if let Ok(formats) = camera.compatible_camera_formats() {
            if let Some(best) = select_best_format(&formats, width, height, fps) {
                let exact = RequestedFormat::new::<RgbFormat>(RequestedFormatType::Exact(best));
                let _ = camera.set_camera_requset(exact);
            }
        }

        camera
            .open_stream()
            .context("Failed to start webcam video stream")?;

        let actual = camera.camera_format();
        let res = actual.resolution();
        Ok(Self {
            actual_width: res.width_x,
            actual_height: res.height_y,
            format_label: format!("{:?}", actual.format()),
            camera,
        })
    }

    pub fn info_summary(&self) -> String {
        format!(
            "{}x{} {}",
            self.actual_width, self.actual_height, self.format_label
        )
    }

    pub fn read_rgb_frame(&mut self) -> Result<CapturedFrame> {
        let buffer = self
            .camera
            .frame()
            .context("Failed to capture frame from webcam")?;

        let res = buffer.resolution();
        let w = res.width_x as usize;
        let h = res.height_y as usize;
        let raw = buffer.buffer();

        let rgb = match buffer.source_frame_format() {
            FrameFormat::MJPEG => {
                let decoded = image::load_from_memory_with_format(raw, image::ImageFormat::Jpeg)
                    .context("Failed to decode MJPEG webcam frame")?
                    .to_rgb8();
                let (dw, dh) = decoded.dimensions();
                return Ok(CapturedFrame {
                    rgb: decoded.into_raw(),
                    width: dw as usize,
                    height: dh as usize,
                });
            }
            FrameFormat::YUYV => nokhwa::utils::yuyv422_to_rgb(raw, false)
                .map_err(|e| anyhow::anyhow!("Failed to decode YUYV frame: {e}"))?,
            FrameFormat::NV12 => nokhwa::utils::nv12_to_rgb(res, raw, false)
                .map_err(|e| anyhow::anyhow!("Failed to decode NV12 frame: {e}"))?,
            FrameFormat::RAWRGB => raw.to_vec(),
            FrameFormat::RAWBGR => {
                let mut out = vec![0u8; raw.len()];
                for (dst, src) in out.chunks_exact_mut(3).zip(raw.chunks_exact(3)) {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                }
                out
            }
            FrameFormat::GRAY => raw.iter().flat_map(|&v| [v, v, v]).collect(),
        };

        Ok(CapturedFrame {
            rgb,
            width: w,
            height: h,
        })
    }
}

impl Drop for ActiveCamera {
    fn drop(&mut self) {
        let _ = self.camera.stop_stream();
    }
}

fn select_best_format(
    formats: &[CameraFormat],
    req_w: u32,
    req_h: u32,
    target_fps: u32,
) -> Option<CameraFormat> {
    formats
        .iter()
        .copied()
        .min_by_key(|fmt| {
            let res = fmt.resolution();
            let dw = (res.width_x as i64 - req_w as i64).abs();
            let dh = (res.height_y as i64 - req_h as i64).abs();
            let res_distance = dw + dh;

            // Prefer formats that reach at least target_fps, then highest FPS
            let fps = fmt.frame_rate();
            let fps_penalty = if fps >= target_fps {
                0
            } else {
                (target_fps - fps) as i64
            };
            let neg_fps = -(fps as i64);

            // Prefer MJPEG or YUYV over exotic formats
            let fmt_rank = match fmt.format() {
                FrameFormat::MJPEG => 0,
                FrameFormat::YUYV => 1,
                FrameFormat::NV12 => 2,
                FrameFormat::RAWRGB | FrameFormat::RAWBGR => 3,
                FrameFormat::GRAY => 4,
            };

            (res_distance, fps_penalty, neg_fps, fmt_rank)
        })
}
