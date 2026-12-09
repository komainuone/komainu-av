//! Light and dark visual tokens for the compact desktop UI.

use eframe::egui::{self, Color32, Context, CornerRadius, Stroke};

/// Semantic colors shared by every view.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub background: Color32,
    pub surface: Color32,
    pub elevated: Color32,
    pub border: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub on_accent: Color32,
    pub success: Color32,
    pub danger: Color32,
    pub seal: Color32,
}

/// Returns the palette for the active system theme.
pub fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            background: rgb(0x0D, 0x12, 0x18),
            surface: rgb(0x14, 0x1C, 0x25),
            elevated: rgb(0x1B, 0x26, 0x32),
            border: rgb(0x2B, 0x39, 0x47),
            text: rgb(0xF1, 0xF5, 0xF9),
            muted: rgb(0x9A, 0xA9, 0xB8),
            accent: rgb(0x22, 0xC5, 0x5E),
            on_accent: rgb(0x06, 0x21, 0x0F),
            success: rgb(0x4A, 0xDE, 0x80),
            danger: rgb(0xF8, 0x71, 0x71),
            seal: rgb(
                crate::model::SEAL_RGB[0],
                crate::model::SEAL_RGB[1],
                crate::model::SEAL_RGB[2],
            ),
        }
    } else {
        Palette {
            background: rgb(0xF2, 0xF5, 0xF7),
            surface: rgb(0xFF, 0xFF, 0xFF),
            elevated: rgb(0xE8, 0xEE, 0xF2),
            border: rgb(0xD1, 0xDC, 0xE4),
            text: rgb(0x17, 0x21, 0x2B),
            muted: rgb(0x52, 0x61, 0x70),
            accent: rgb(0x15, 0x80, 0x3D),
            on_accent: Color32::WHITE,
            success: rgb(0x15, 0x80, 0x3D),
            danger: rgb(0xB9, 0x1C, 0x1C),
            seal: rgb(
                crate::model::SEAL_RGB[0],
                crate::model::SEAL_RGB[1],
                crate::model::SEAL_RGB[2],
            ),
        }
    }
}

const fn rgb(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}

/// Applies the semantic palette and compact control metrics to both themes.
pub fn apply(ctx: &Context) {
    for theme in [egui::Theme::Dark, egui::Theme::Light] {
        let dark = theme == egui::Theme::Dark;
        let colors = palette(dark);
        let mut style = (*ctx.style_of(theme)).clone();
        style.visuals.panel_fill = colors.background;
        style.visuals.window_fill = colors.surface;
        style.visuals.faint_bg_color = colors.surface;
        style.visuals.extreme_bg_color = colors.elevated;
        style.visuals.code_bg_color = colors.elevated;
        style.visuals.override_text_color = Some(colors.text);
        style.visuals.weak_text_color = Some(colors.muted);
        style.visuals.hyperlink_color = colors.accent;
        style.visuals.window_stroke = Stroke::new(1.0, colors.border);
        style.visuals.window_corner_radius = CornerRadius::same(12);
        style.visuals.menu_corner_radius = CornerRadius::same(8);
        style.visuals.selection.bg_fill = colors.accent;
        style.visuals.selection.stroke = Stroke::new(1.0, colors.on_accent);

        for widget in [
            &mut style.visuals.widgets.noninteractive,
            &mut style.visuals.widgets.inactive,
            &mut style.visuals.widgets.hovered,
            &mut style.visuals.widgets.active,
            &mut style.visuals.widgets.open,
        ] {
            widget.corner_radius = CornerRadius::same(8);
            widget.fg_stroke = Stroke::new(1.0, colors.text);
        }
        style.visuals.widgets.inactive.bg_fill = colors.elevated;
        style.visuals.widgets.inactive.weak_bg_fill = colors.elevated;
        style.visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, colors.border);
        style.visuals.widgets.hovered.bg_fill = colors.border;
        style.visuals.widgets.hovered.weak_bg_fill = colors.border;
        style.visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, colors.muted);
        style.visuals.widgets.active.bg_fill = colors.accent;
        style.visuals.widgets.active.weak_bg_fill = colors.accent;
        style.visuals.widgets.active.fg_stroke = Stroke::new(1.0, colors.text);

        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 7.0);
        style.spacing.interact_size.y = 30.0;
        ctx.set_style_of(theme, style);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relative_luminance(color: eframe::egui::Color32) -> f32 {
        fn channel(value: u8) -> f32 {
            let value = f32::from(value) / 255.0;
            if value <= 0.04045 {
                value / 12.92
            } else {
                ((value + 0.055) / 1.055).powf(2.4)
            }
        }
        0.2126 * channel(color.r()) + 0.7152 * channel(color.g()) + 0.0722 * channel(color.b())
    }

    fn contrast_ratio(a: eframe::egui::Color32, b: eframe::egui::Color32) -> f32 {
        let light = relative_luminance(a).max(relative_luminance(b));
        let dark = relative_luminance(a).min(relative_luminance(b));
        (light + 0.05) / (dark + 0.05)
    }

    #[test]
    fn strong_text_uses_readable_primary_color() {
        let ctx = eframe::egui::Context::default();
        apply(&ctx);
        for theme in [eframe::egui::Theme::Dark, eframe::egui::Theme::Light] {
            let style = ctx.style_of(theme);
            let colors = palette(theme == eframe::egui::Theme::Dark);
            assert_eq!(style.visuals.strong_text_color(), colors.text);
        }
    }

    #[test]
    fn primary_text_meets_wcag_aa_in_both_themes() {
        for dark in [false, true] {
            let palette = palette(dark);
            assert!(
                contrast_ratio(palette.text, palette.background) >= 4.5,
                "primary text contrast failed for dark={dark}"
            );
            assert!(
                contrast_ratio(palette.muted, palette.background) >= 4.5,
                "muted text contrast failed for dark={dark}"
            );
            assert!(
                contrast_ratio(palette.text, palette.surface) >= 4.5,
                "surface text contrast failed for dark={dark}"
            );
            assert!(
                contrast_ratio(palette.success, palette.background) >= 4.5,
                "success text contrast failed for dark={dark}"
            );
            assert!(
                contrast_ratio(palette.danger, palette.background) >= 4.5,
                "danger text contrast failed for dark={dark}"
            );
            assert!(
                contrast_ratio(palette.on_accent, palette.accent) >= 4.5,
                "primary button contrast failed for dark={dark}"
            );
            assert!(
                contrast_ratio(Color32::WHITE, palette.seal) >= 4.5,
                "SEI seal contrast failed for dark={dark}"
            );
        }
    }
}
