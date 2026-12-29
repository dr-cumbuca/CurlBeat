use std::path::Path;

use anyhow::{Context, Result};
use ort::{
    ep,
    session::{builder::GraphOptimizationLevel, Session},
    value::Tensor,
};

pub const DEFAULT_MODEL_SIZE: usize = 256;
pub const MODEL_SIZE_CHOICES: &[usize] = &[128, 160, 192, 224, 256, 288, 320, 352, 384, 448, 512];

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

pub struct FootNetSession {
    session: Session,
    provider_label: String,
    input_buffer: Vec<f32>,
    batch_buffer: Vec<f32>,
}

impl FootNetSession {
    pub fn load(model_path: &Path, force_cpu: bool) -> Result<Self> {
        if !model_path.exists() {
            anyhow::bail!("ONNX model not found at {}", model_path.display());
        }

        let env = ort::init()
            .with_name("curlbeat")
            .build()
            .context("Failed to initialize ONNX Runtime environment")?;

        let (session, provider_label) = if !force_cpu {
            match Self::build_directml_session(&env, model_path) {
                Ok(s) => (s, "DirectML (GPU)".to_string()),
                Err(_) => (Self::build_cpu_session(&env, model_path)?, "CPU".to_string()),
            }
        } else {
            (Self::build_cpu_session(&env, model_path)?, "CPU".to_string())
        };

        Ok(Self {
            session,
            provider_label,
            input_buffer: Vec::new(),
            batch_buffer: Vec::new(),
        })
    }

    fn build_directml_session(env: &ort::environment::Environment, path: &Path) -> Result<Session> {
        let dml = ep::DirectML::default()
            .with_device_filter(ep::directml::DeviceFilter::Gpu)
            .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
            .build();
        let mut builder = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_execution_providers([dml])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let session = builder
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to create DirectML ONNX Runtime session: {e}"))?;
        Ok(session)
    }

    fn build_cpu_session(env: &ort::environment::Environment, path: &Path) -> Result<Session> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4);
        let mut builder = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let session = builder
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to create CPU ONNX Runtime session: {e}"))?;
        Ok(session)
    }

    pub fn provider_label(&self) -> &str {
        &self.provider_label
    }

    /// Runs FootNet segmentation on an RGB24 frame and returns a probability map
    /// resized back to `(frame_width, frame_height)` with values in `[0.0, 1.0]`.
    pub fn predict_probabilities(
        &mut self,
        rgb: &[u8],
        frame_w: usize,
        frame_h: usize,
        model_size: usize,
    ) -> Result<Vec<f32>> {
        let size = sanitize_model_size(model_size);
        let total = 3 * size * size;
        if self.input_buffer.len() != total {
            self.input_buffer.resize(total, 0.0);
        }

        preprocess_rgb_to_nchw(rgb, frame_w, frame_h, size, &mut self.input_buffer);

        let tensor = Tensor::from_array(([1usize, 3, size, size], self.input_buffer.clone()))
            .context("Failed to construct input tensor")?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => tensor])
            .context("ONNX Runtime inference failed")?;

        let (out_shape, out_data) = outputs["prob"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract output probability tensor")?;

        let out_h = out_shape
            .get(2)
            .copied()
            .unwrap_or(size as i64)
            .max(1) as usize;
        let out_w = out_shape
            .get(3)
            .copied()
            .unwrap_or(size as i64)
            .max(1) as usize;

        Ok(resize_bilinear_f32(out_data, out_w, out_h, frame_w, frame_h))
    }

    /// Extracts L2-normalized backbone embeddings for a pair of RGB foot crops `(left, right)`.
    pub fn extract_pair_embeddings(
        &mut self,
        left_rgb: &[u8],
        left_w: usize,
        left_h: usize,
        right_rgb: &[u8],
        right_w: usize,
        right_h: usize,
        model_size: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let size = sanitize_model_size(model_size);
        let one_item = 3 * size * size;
        let total = 2 * one_item;
        if self.batch_buffer.len() != total {
            self.batch_buffer.resize(total, 0.0);
        }

        preprocess_rgb_to_nchw(left_rgb, left_w, left_h, size, &mut self.batch_buffer[..one_item]);
        preprocess_rgb_to_nchw(
            right_rgb,
            right_w,
            right_h,
            size,
            &mut self.batch_buffer[one_item..],
        );

        let tensor = Tensor::from_array(([2usize, 3, size, size], self.batch_buffer.clone()))
            .context("Failed to construct batch embedding input tensor")?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => tensor])
            .context("ONNX Runtime embedding inference failed")?;

        let (out_shape, out_data) = outputs["embed"]
            .try_extract_tensor::<f32>()
            .context("Failed to extract backbone embedding tensor")?;

        let dim = out_shape.get(1).copied().unwrap_or(960).max(1) as usize;
        if out_data.len() < 2 * dim {
            anyhow::bail!(
                "Unexpected embedding tensor length {} (expected at least {})",
                out_data.len(),
                2 * dim
            );
        }

        Ok((out_data[..dim].to_vec(), out_data[dim..2 * dim].to_vec()))
    }
}

pub fn sanitize_model_size(size: usize) -> usize {
    let clamped = size.clamp(64, 1024);
    (clamped / 32) * 32
}

/// Resizes RGB24 input to `(dst_size, dst_size)` with bilinear interpolation,
/// normalizes using ImageNet statistics, and writes NCHW float32 output.
fn preprocess_rgb_to_nchw(
    src_rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_size: usize,
    dst_nchw: &mut [f32],
) {
    let plane = dst_size * dst_size;
    let scale_x = src_w as f32 / dst_size as f32;
    let scale_y = src_h as f32 / dst_size as f32;

    let inv_std = [
        1.0 / (255.0 * IMAGENET_STD[0]),
        1.0 / (255.0 * IMAGENET_STD[1]),
        1.0 / (255.0 * IMAGENET_STD[2]),
    ];
    let bias = [
        -IMAGENET_MEAN[0] / IMAGENET_STD[0],
        -IMAGENET_MEAN[1] / IMAGENET_STD[1],
        -IMAGENET_MEAN[2] / IMAGENET_STD[2],
    ];

    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;

    let mut x_idx0 = Vec::with_capacity(dst_size);
    let mut x_idx1 = Vec::with_capacity(dst_size);
    let mut x_frac = Vec::with_capacity(dst_size);
    for dx in 0..dst_size {
        let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        x_idx0.push(x0 * 3);
        x_idx1.push(x1 * 3);
        x_frac.push(sx - x0 as f32);
    }

    let (r_plane, gb_planes) = dst_nchw.split_at_mut(plane);
    let (g_plane, b_plane) = gb_planes.split_at_mut(plane);

    for dy in 0..dst_size {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy1 = sy - y0 as f32;
        let wy0 = 1.0 - wy1;

        let row0 = &src_rgb[y0 * src_w * 3..(y0 + 1) * src_w * 3];
        let row1 = &src_rgb[y1 * src_w * 3..(y1 + 1) * src_w * 3];
        let row_out = dy * dst_size;

        for dx in 0..dst_size {
            let i0 = x_idx0[dx];
            let i1 = x_idx1[dx];
            let wx1 = x_frac[dx];
            let wx0 = 1.0 - wx1;

            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy1 * wx0;
            let w11 = wy1 * wx1;

            let r = w00 * row0[i0] as f32
                + w01 * row0[i1] as f32
                + w10 * row1[i0] as f32
                + w11 * row1[i1] as f32;
            let g = w00 * row0[i0 + 1] as f32
                + w01 * row0[i1 + 1] as f32
                + w10 * row1[i0 + 1] as f32
                + w11 * row1[i1 + 1] as f32;
            let b = w00 * row0[i0 + 2] as f32
                + w01 * row0[i1 + 2] as f32
                + w10 * row1[i0 + 2] as f32
                + w11 * row1[i1 + 2] as f32;

            let idx = row_out + dx;
            r_plane[idx] = r * inv_std[0] + bias[0];
            g_plane[idx] = g * inv_std[1] + bias[1];
            b_plane[idx] = b * inv_std[2] + bias[2];
        }
    }
}

fn resize_bilinear_f32(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h && src.len() >= dst_w * dst_h {
        return src[..dst_w * dst_h].to_vec();
    }

    let mut dst = vec![0.0f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    let max_x = (src_w - 1) as f32;
    let max_y = (src_h - 1) as f32;

    let mut x0s = Vec::with_capacity(dst_w);
    let mut x1s = Vec::with_capacity(dst_w);
    let mut wxs = Vec::with_capacity(dst_w);
    for dx in 0..dst_w {
        let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        x0s.push(x0);
        x1s.push(x1);
        wxs.push(sx - x0 as f32);
    }

    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy1 = sy - y0 as f32;
        let wy0 = 1.0 - wy1;

        let row0 = &src[y0 * src_w..(y0 + 1) * src_w];
        let row1 = &src[y1 * src_w..(y1 + 1) * src_w];
        let out_row = &mut dst[dy * dst_w..(dy + 1) * dst_w];

        for dx in 0..dst_w {
            let x0 = x0s[dx];
            let x1 = x1s[dx];
            let wx1 = wxs[dx];
            let wx0 = 1.0 - wx1;
            out_row[dx] =
                (row0[x0] * wx0 + row0[x1] * wx1) * wy0 + (row1[x0] * wx0 + row1[x1] * wx1) * wy1;
        }
    }

    dst
}
