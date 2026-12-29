use egui::{Color32, CornerRadius, FontFamily, FontId, Shadow, Stroke, Style, TextStyle, Visuals};

// Semantic surface elevation ladder (warm dark — never pure #000000)
pub const SURFACE_PAGE: Color32 = Color32::from_rgb(15, 20, 25); // #0f1419
pub const SURFACE_PANEL: Color32 = Color32::from_rgb(28, 33, 39); // #1c2127
pub const SURFACE_ELEVATED: Color32 = Color32::from_rgb(36, 42, 49); // #242a31
pub const SURFACE_HOVER: Color32 = Color32::from_rgb(44, 52, 61); // #2c343d

// Structural borders (border-only separation, no heavy card shadows)
pub const BORDER_DEFAULT: Color32 = Color32::from_rgb(46, 53, 62);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(38, 44, 52);

// High-contrast text tokens (WCAG AA/AAA verified on #1c2127)
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(241, 245, 249); // #f1f5f9
pub const TEXT_BODY: Color32 = Color32::from_rgb(203, 213, 225); // #cbd5e1
pub const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184); // #94a3b8

// Single restrained product accent (clinical teal — interactive focal points only)
pub const ACCENT: Color32 = Color32::from_rgb(45, 212, 191); // #2dd4bf (8.7:1 on #1c2127)
pub const ACCENT_FILL: Color32 = Color32::from_rgb(13, 148, 136); // #0d9488

// Semantic state colors (status signaling only, never decorative)
pub const STATE_LIVE: Color32 = Color32::from_rgb(16, 185, 129); // #10b981
pub const STATE_DANGER_FILL: Color32 = Color32::from_rgb(185, 28, 28); // #b91c1c
pub const STATE_DANGER_TEXT: Color32 = Color32::from_rgb(252, 165, 165); // #fca5a5
pub const STATE_WARN: Color32 = Color32::from_rgb(245, 158, 11); // #f59e0b

pub fn apply_theme(ctx: &egui::Context) {
    let mut style = Style::default();
    let mut visuals = Visuals::dark();

    visuals.dark_mode = true;
    visuals.panel_fill = SURFACE_PANEL;
    visuals.window_fill = SURFACE_PANEL;
    visuals.extreme_bg_color = SURFACE_PAGE;
    visuals.faint_bg_color = SURFACE_ELEVATED;
    visuals.override_text_color = Some(TEXT_BODY);

    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.window_stroke = Stroke::new(1.0, BORDER_DEFAULT);
    visuals.window_shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(96),
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 4],
        blur: 12,
        spread: 0,
        color: Color32::from_black_alpha(80),
    };

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(45, 212, 191, 45);
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);
    visuals.hyperlink_color = ACCENT;

    visuals.widgets.noninteractive.bg_fill = SURFACE_PANEL;
    visuals.widgets.noninteractive.weak_bg_fill = SURFACE_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_BODY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(5);

    visuals.widgets.inactive.bg_fill = SURFACE_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = SURFACE_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_DEFAULT);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(5);

    visuals.widgets.hovered.bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.weak_bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(5);

    visuals.widgets.active.bg_fill = SURFACE_HOVER;
    visuals.widgets.active.weak_bg_fill = SURFACE_HOVER;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5, ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.active.corner_radius = CornerRadius::same(5);

    visuals.widgets.open.bg_fill = SURFACE_ELEVATED;
    visuals.widgets.open.weak_bg_fill = SURFACE_ELEVATED;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(5);

    style.visuals = visuals;

    // Deliberate, airy spacing and restrained typographic scale
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 6.0);
    style.spacing.combo_height = 220.0;
    style.spacing.slider_width = 175.0;

    style.text_styles = [
        (TextStyle::Heading, FontId::new(16.0, FontFamily::Proportional)),
        (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace)),
        (TextStyle::Button, FontId::new(13.0, FontFamily::Proportional)),
        (TextStyle::Small, FontId::new(11.5, FontFamily::Proportional)),
    ]
    .into();

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_style_of(egui::Theme::Dark, style);
}
