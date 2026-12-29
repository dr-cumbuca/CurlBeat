#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod camera;
mod keyboard;
mod model;
mod theme;
mod toe_curl;
mod vision;

use std::path::PathBuf;

use anyhow::Result;
use app::{default_model_path, CurlBeatApp};

struct CliArgs {
    model_path: PathBuf,
    force_cpu: bool,
    verify_image: Option<PathBuf>,
    render_pair: Option<(PathBuf, PathBuf)>,
    demo_image: Option<PathBuf>,
    screenshot_out: Option<PathBuf>,
    model_size: usize,
}

fn parse_args() -> CliArgs {
    let mut model_path = default_model_path();
    let mut force_cpu = false;
    let mut verify_image = None;
    let mut render_pair = None;
    let mut demo_image = None;
    let mut screenshot_out = None;
    let mut model_size: Option<usize> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                if let Some(val) = args.next() {
                    model_path = PathBuf::from(val);
                }
            }
            "--cpu" => force_cpu = true,
            "--size" => {
                if let Some(val) = args.next() {
                    if let Ok(parsed) = val.parse::<usize>() {
                        model_size = Some(model::sanitize_model_size(parsed));
                    }
                }
            }
            "--verify-image" => {
                if let Some(val) = args.next() {
                    verify_image = Some(PathBuf::from(val));
                }
            }
            "--render-image" => {
                if let (Some(inp), Some(out)) = (args.next(), args.next()) {
                    render_pair = Some((PathBuf::from(inp), PathBuf::from(out)));
                }
            }
            "--demo-image" => {
                if let Some(val) = args.next() {
                    demo_image = Some(PathBuf::from(val));
                }
            }
            "--screenshot-out" => {
                if let Some(val) = args.next() {
                    screenshot_out = Some(PathBuf::from(val));
                }
            }
            _ => {}
        }
    }

    CliArgs {
        model_path,
        force_cpu,
        verify_image,
        render_pair,
        demo_image,
        screenshot_out,
        model_size: model_size.unwrap_or(model::DEFAULT_MODEL_SIZE),
    }
}

fn render_example_image(
    model_path: &PathBuf,
    input_path: &PathBuf,
    output_path: &PathBuf,
    model_size: usize,
    force_cpu: bool,
) -> Result<()> {
    let loaded = image::open(input_path)?;
    let resized = if loaded.width() > 960 || loaded.height() > 960 {
        loaded.resize(960, 960, image::imageops::FilterType::Triangle)
    } else {
        loaded
    };
    let rgb_img = resized.to_rgb8();
    let (w, h) = rgb_img.dimensions();
    let raw = rgb_img.into_raw();

    let mut session = model::FootNetSession::load(model_path, force_cpu)?;
    let probs = session.predict_probabilities(&raw, w as usize, h as usize, model_size)?;
    let out = vision::apply_foot_contour(
        &raw,
        &probs,
        w as usize,
        h as usize,
        vision::ContourSettings {
            threshold: 0.50,
            largest_only: true,
            fill_mask: true,
            contour_thickness: 3,
        },
    );

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    image::save_buffer(output_path, &out.annotated_rgb, w, h, image::ColorType::Rgb8)?;
    println!(
        "Rendered {} ({w}x{h}, area={:.2}%, components={})",
        output_path.display(),
        out.area_percent,
        out.component_count
    );
    Ok(())
}

fn run_headless_verification(
    model_path: &PathBuf,
    image_path: &PathBuf,
    force_cpu: bool,
) -> Result<()> {
    let img = image::open(image_path)?.to_rgb8();
    let (w, h) = img.dimensions();
    let raw = img.into_raw();

    let mut session = model::FootNetSession::load(model_path, force_cpu)?;
    println!("Provider: {}", session.provider_label());

    for &size in &[256usize, 384usize] {
        let t0 = std::time::Instant::now();
        let probs = session.predict_probabilities(&raw, w as usize, h as usize, size)?;
        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let out = vision::apply_foot_contour(
            &raw,
            &probs,
            w as usize,
            h as usize,
            vision::ContourSettings::default(),
        );
        let mid = (w as usize) / 2;
        let left_crop = toe_curl::crop_foot_region(&raw, &out.mask, w as usize, h as usize, 0, mid, 0.12);
        let right_crop =
            toe_curl::crop_foot_region(&raw, &out.mask, w as usize, h as usize, mid, w as usize, 0.12);
        let (le, re) = session.extract_pair_embeddings(
            &left_crop.rgb,
            left_crop.width,
            left_crop.height,
            &right_crop.rgb,
            right_crop.width,
            right_crop.height,
            size,
        )?;
        println!(
            "Size {size}x{size}: infer={infer_ms:.1} ms, area={:.2}%, components={}, embed_dim=({}, {})",
            out.area_percent,
            out.component_count,
            le.len(),
            re.len()
        );
    }

    let cams = camera::list_webcams()?;
    println!("Webcams detected: {}", cams.len());
    for cam in &cams {
        println!("  - {}", cam.display_label());
    }
    if let Some(first) = cams.first() {
        let mut active = camera::ActiveCamera::open(first.index.clone(), 640, 480, 30)?;
        println!("Opened webcam 0: {}", active.info_summary());
        let frame = active.read_rgb_frame()?;
        let t0 = std::time::Instant::now();
        let probs = session.predict_probabilities(&frame.rgb, frame.width, frame.height, 256)?;
        let infer_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let out = vision::apply_foot_contour(
            &frame.rgb,
            &probs,
            frame.width,
            frame.height,
            vision::ContourSettings::default(),
        );
        println!(
            "Live webcam frame {}x{}: infer={infer_ms:.1} ms, area={:.2}%, components={}",
            frame.width, frame.height, out.area_percent, out.component_count
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = parse_args();

    if let Some((inp, out)) = args.render_pair {
        return render_example_image(&args.model_path, &inp, &out, args.model_size, args.force_cpu);
    }

    if let Some(img_path) = args.verify_image {
        return run_headless_verification(&args.model_path, &img_path, args.force_cpu);
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("CurlBeat")
            .with_inner_size([1180.0, 760.0])
            .with_min_inner_size([920.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "CurlBeat",
        native_options,
        Box::new(move |cc| {
            Ok(Box::new(CurlBeatApp::new(
                cc,
                args.model_path,
                args.force_cpu,
                args.demo_image,
                args.screenshot_out,
                args.model_size,
            )))
        }),
    )
    .map_err(|err| anyhow::anyhow!("Failed to start CurlBeat GUI: {err}"))?;

    Ok(())
}
