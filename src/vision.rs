use std::collections::VecDeque;

/// Result of post-processing a FootNet probability map and rendering the foot contour.
pub struct ContourOutput {
    pub annotated_rgb: Vec<u8>,
    pub mask: Vec<u8>,
    pub area_percent: f32,
    pub component_count: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ContourSettings {
    pub threshold: f32,
    pub largest_only: bool,
    pub fill_mask: bool,
    pub contour_thickness: u32,
}

impl Default for ContourSettings {
    fn default() -> Self {
        Self {
            threshold: 0.50,
            largest_only: true,
            fill_mask: true,
            contour_thickness: 2,
        }
    }
}

/// Thresholds probabilities, optionally keeps only the largest connected component,
/// and draws the foot contour (and optional translucent mask fill) onto an RGB24 buffer.
pub fn apply_foot_contour(
    src_rgb: &[u8],
    probs: &[f32],
    width: usize,
    height: usize,
    settings: ContourSettings,
) -> ContourOutput {
    let pixel_count = width * height;
    let mut mask = vec![0u8; pixel_count];
    for (m, &p) in mask.iter_mut().zip(probs.iter()) {
        if p >= settings.threshold {
            *m = 1;
        }
    }

    let component_count = if settings.largest_only {
        keep_largest_component(&mut mask, width, height)
    } else {
        count_components(&mask, width, height)
    };

    let mut foreground_pixels = 0usize;
    let mut annotated = src_rgb.to_vec();

    // Restrained clinical teal fill (#14b8a6) + crisp emerald-mint contour (#2dd4bf)
    const FILL_RGB: [f32; 3] = [20.0, 184.0, 166.0];
    const FILL_ALPHA: f32 = 0.28;
    const CONTOUR_RGB: [u8; 3] = [45, 212, 191];

    let mut boundary_points: Vec<(usize, usize)> = Vec::with_capacity(pixel_count / 16);

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            if mask[idx] == 0 {
                continue;
            }
            foreground_pixels += 1;

            if settings.fill_mask {
                let p = idx * 3;
                annotated[p] =
                    (FILL_ALPHA * FILL_RGB[0] + (1.0 - FILL_ALPHA) * annotated[p] as f32) as u8;
                annotated[p + 1] =
                    (FILL_ALPHA * FILL_RGB[1] + (1.0 - FILL_ALPHA) * annotated[p + 1] as f32) as u8;
                annotated[p + 2] =
                    (FILL_ALPHA * FILL_RGB[2] + (1.0 - FILL_ALPHA) * annotated[p + 2] as f32) as u8;
            }

            let is_border = x == 0
                || y == 0
                || x + 1 == width
                || y + 1 == height
                || mask[idx - 1] == 0
                || mask[idx + 1] == 0
                || mask[idx - width] == 0
                || mask[idx + width] == 0;

            if is_border {
                boundary_points.push((x, y));
            }
        }
    }

    if !boundary_points.is_empty() {
        let radius = settings.contour_thickness.saturating_sub(1).min(5) as isize;
        let offsets = disk_offsets(radius);
        for &(bx, by) in &boundary_points {
            let bx_i = bx as isize;
            let by_i = by as isize;
            for &(ox, oy) in &offsets {
                let nx = bx_i + ox;
                let ny = by_i + oy;
                if nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height {
                    let p = (ny as usize * width + nx as usize) * 3;
                    annotated[p] = CONTOUR_RGB[0];
                    annotated[p + 1] = CONTOUR_RGB[1];
                    annotated[p + 2] = CONTOUR_RGB[2];
                }
            }
        }
    }

    let area_percent = if pixel_count > 0 {
        (foreground_pixels as f32 / pixel_count as f32) * 100.0
    } else {
        0.0
    };

    ContourOutput {
        annotated_rgb: annotated,
        mask,
        area_percent,
        component_count,
    }
}

/// Draws a 1px rectangular overlay box (used to visualize Left/Right foot crop bounds).
pub fn draw_rect_outline(
    rgb: &mut [u8],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    color: [u8; 3],
) {
    if width == 0 || height == 0 || x0 >= x1 || y0 >= y1 {
        return;
    }
    let x1 = x1.min(width - 1);
    let y1 = y1.min(height - 1);

    for x in x0..=x1 {
        for &y in &[y0, y1] {
            let p = (y * width + x) * 3;
            rgb[p] = color[0];
            rgb[p + 1] = color[1];
            rgb[p + 2] = color[2];
        }
    }
    for y in y0..=y1 {
        for &x in &[x0, x1] {
            let p = (y * width + x) * 3;
            rgb[p] = color[0];
            rgb[p + 1] = color[1];
            rgb[p + 2] = color[2];
        }
    }
}

fn disk_offsets(radius: isize) -> Vec<(isize, isize)> {
    let mut offsets = Vec::new();
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                offsets.push((dx, dy));
            }
        }
    }
    offsets
}

/// Retains only the largest 8-connected foreground component in `mask`.
/// Returns 1 if a foreground component was kept, or 0 if the mask is empty.
pub fn keep_largest_component(mask: &mut [u8], width: usize, height: usize) -> usize {
    let n = width * height;
    let mut labels = vec![0u32; n];
    let mut queue = VecDeque::new();
    let mut current_label = 0u32;
    let mut best_label = 0u32;
    let mut best_area = 0usize;

    for start in 0..n {
        if mask[start] == 0 || labels[start] != 0 {
            continue;
        }
        current_label += 1;
        labels[start] = current_label;
        queue.push_back(start);
        let mut area = 0usize;

        while let Some(idx) = queue.pop_front() {
            area += 1;
            let x = idx % width;
            let y = idx / width;

            let y_min = y.saturating_sub(1);
            let y_max = (y + 1).min(height - 1);
            let x_min = x.saturating_sub(1);
            let x_max = (x + 1).min(width - 1);

            for ny in y_min..=y_max {
                let row = ny * width;
                for nx in x_min..=x_max {
                    let nidx = row + nx;
                    if mask[nidx] != 0 && labels[nidx] == 0 {
                        labels[nidx] = current_label;
                        queue.push_back(nidx);
                    }
                }
            }
        }

        if area > best_area {
            best_area = area;
            best_label = current_label;
        }
    }

    if best_label == 0 {
        return 0;
    }

    for (m, &lbl) in mask.iter_mut().zip(labels.iter()) {
        *m = u8::from(lbl == best_label);
    }
    1
}

/// Counts the number of 8-connected foreground regions in `mask`.
pub fn count_components(mask: &[u8], width: usize, height: usize) -> usize {
    let n = width * height;
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let mut count = 0usize;

    for start in 0..n {
        if mask[start] == 0 || visited[start] {
            continue;
        }
        count += 1;
        visited[start] = true;
        queue.push_back(start);

        while let Some(idx) = queue.pop_front() {
            let x = idx % width;
            let y = idx / width;

            let y_min = y.saturating_sub(1);
            let y_max = (y + 1).min(height - 1);
            let x_min = x.saturating_sub(1);
            let x_max = (x + 1).min(width - 1);

            for ny in y_min..=y_max {
                let row = ny * width;
                for nx in x_min..=x_max {
                    let nidx = row + nx;
                    if mask[nidx] != 0 && !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back(nidx);
                    }
                }
            }
        }
    }

    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_largest_component_and_draws_contour() {
        let w = 12;
        let h = 12;
        let mut probs = vec![0.0f32; w * h];

        // Component 1: 4x4 block (area = 16)
        for y in 1..5 {
            for x in 1..5 {
                probs[y * w + x] = 0.9;
            }
        }
        // Component 2: 2x2 block (area = 4)
        for y in 8..10 {
            for x in 8..10 {
                probs[y * w + x] = 0.9;
            }
        }

        let rgb = vec![0u8; w * h * 3];
        let out_largest = apply_foot_contour(
            &rgb,
            &probs,
            w,
            h,
            ContourSettings {
                threshold: 0.5,
                largest_only: true,
                fill_mask: false,
                contour_thickness: 1,
            },
        );
        assert_eq!(out_largest.component_count, 1);
        assert!((out_largest.area_percent - (16.0 / 144.0) * 100.0).abs() < 0.01);

        let out_all = apply_foot_contour(
            &rgb,
            &probs,
            w,
            h,
            ContourSettings {
                threshold: 0.5,
                largest_only: false,
                fill_mask: true,
                contour_thickness: 2,
            },
        );
        assert_eq!(out_all.component_count, 2);
        assert!((out_all.area_percent - (20.0 / 144.0) * 100.0).abs() < 0.01);
    }
}
