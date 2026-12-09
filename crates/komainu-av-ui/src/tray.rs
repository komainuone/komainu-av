//! Tray icon with the Komainu AV shield (issue #10).
//!
//! The tray uses the GTK-free KSNI StatusNotifierItem backend (native on
//! KDE Plasma); menu and click events arrive through process-global
//! handlers that forward [`TrayCommand`]s into the egui loop, so the
//! winit event loop needs no patching.
//!
//! The shield is rasterized at runtime with tiny-skia from the spec §3
//! brand colors — no binary assets, and every variant stays assertable
//! in unit tests.

use std::sync::mpsc::Sender;

use tray_icon::menu::{Menu, MenuEvent, MenuItem};
use tray_icon::{Icon, MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};

use crate::model::{self, TrayVariant};

/// Side length of the rasterized shield, in pixels.
pub const ICON_SIZE: u32 = 64;

/// What the tray tells the app to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayCommand {
    /// Show the main window (menu *Zobrazit přehled* or a click on the icon).
    Show,
    /// Quit the whole app (menu *Quit* only — closing the window just
    /// hides it to the tray).
    Quit,
}

/// Owns the tray icon; dropping it removes the icon from the tray.
pub struct TrayHandle {
    tray: TrayIcon,
    variant: Option<TrayVariant>,
    tooltip: String,
}

impl TrayHandle {
    /// Creates the tray icon, its menu and the global event handlers.
    ///
    /// Returns `None` when the tray backend cannot start (no session
    /// bus, no status notifier…): the app then runs without a tray and
    /// closing the window still quits normally.
    pub fn new(ctx: &eframe::egui::Context, commands: Sender<TrayCommand>) -> Option<Self> {
        // Menu first: on KSNI the menu is served over DBus by the host.
        let status = MenuItem::with_id("show", "Zobrazit přehled", true, None);
        let quit = MenuItem::with_id("quit", "Ukončit Komainu AV", true, None);
        let menu = Menu::new();
        menu.append(&status).ok()?;
        menu.append(&quit).ok()?;

        let icon = shield_icon(model::TrayVariant::Offline).ok()?;
        let tray = TrayIconBuilder::new()
            .with_id("komainu-av-tray")
            .with_icon(icon)
            .with_menu(Box::new(menu))
            .with_tooltip("Komainu AV — offline (komainu-avd neběží)")
            .build()
            .ok()?;

        // Global handlers (no winit integration needed): forward into
        // the egui loop and force a repaint so `App::logic` drains the
        // command within milliseconds, not on the next 5 s poll.
        let menu_ctx = ctx.clone();
        let menu_tx = commands.clone();
        MenuEvent::set_event_handler(Some(move |event: MenuEvent| {
            let command = match event.id().as_ref() {
                "show" => Some(TrayCommand::Show),
                "quit" => Some(TrayCommand::Quit),
                _ => None,
            };
            if let Some(command) = command {
                let _ = menu_tx.send(command);
                menu_ctx.request_repaint();
            }
        }));
        let tray_ctx = ctx.clone();
        let tray_tx = commands;
        TrayIconEvent::set_event_handler(Some(move |event: TrayIconEvent| {
            let clicked = matches!(
                event,
                TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                } | TrayIconEvent::DoubleClick {
                    button: MouseButton::Left,
                    ..
                }
            );
            if clicked {
                let _ = tray_tx.send(TrayCommand::Show);
                tray_ctx.request_repaint();
            }
        }));

        Some(Self {
            tray,
            variant: Some(model::TrayVariant::Offline),
            tooltip: String::new(),
        })
    }

    /// Applies a new variant/tooltip; no-ops when nothing changed (KSNI
    /// repaints the panel icon on every `set_icon`).
    pub fn update(&mut self, variant: TrayVariant, tooltip: &str) {
        if self.variant != Some(variant) {
            if let Ok(icon) = shield_icon(variant) {
                let _ = self.tray.set_icon(Some(icon));
            }
            self.variant = Some(variant);
        }
        if self.tooltip != tooltip {
            let _ = self.tray.set_tooltip(Some(tooltip));
            self.tooltip = tooltip.to_owned();
        }
    }
}

/// Renders one shield variant as a tray [`Icon`].
fn shield_icon(variant: TrayVariant) -> Result<Icon, tray_icon::BadIcon> {
    let rgba = shield_rgba(variant);
    Icon::from_rgba(rgba, ICON_SIZE, ICON_SIZE)
}

/// Rasterizes the shield at the tray size.
pub fn shield_rgba(variant: TrayVariant) -> Vec<u8> {
    shield_rgba_sized(variant, ICON_SIZE)
}

/// Rasterizes the geometric shield at any square size. The darker right
/// facet gives the mark depth without a gradient; the white state glyph
/// (✓ protected, ! attention/unprotected, ✕ daemon down) stays readable
/// on small panels. An open ensō ring and a small hanko signature tie the
/// icon to the desktop's Japanese visual language.
pub fn shield_rgba_sized(variant: TrayVariant, size: u32) -> Vec<u8> {
    assert!(size > 0, "shield raster size must be positive");
    let mut pixmap = tiny_skia::Pixmap::new(size, size).expect("positive raster size is valid");
    let scale = size as f32 / ICON_SIZE as f32;
    let transform = tiny_skia::Transform::from_scale(scale, scale);
    let fill = match variant {
        TrayVariant::Protected => model::GREEN_RGB,
        TrayVariant::Troubled => model::RED_RGB,
        TrayVariant::Offline => [0x6B, 0x72, 0x80],
    };
    let paint = tiny_skia::Paint {
        anti_alias: true,
        ..color_paint(fill)
    };
    pixmap.stroke_path(
        &enso_path(),
        &paint,
        &tiny_skia::Stroke {
            width: 2.0,
            line_cap: tiny_skia::LineCap::Round,
            ..Default::default()
        },
        transform,
        None,
    );
    pixmap.fill_path(
        &shield_path(),
        &paint,
        tiny_skia::FillRule::Winding,
        transform,
        None,
    );

    let facet = tiny_skia::Paint {
        anti_alias: true,
        ..color_paint(fill.map(|channel| (u16::from(channel) * 82 / 100) as u8))
    };
    pixmap.fill_path(
        &facet_path(),
        &facet,
        tiny_skia::FillRule::Winding,
        transform,
        None,
    );

    let outline = tiny_skia::Paint {
        anti_alias: true,
        ..color_paint([0x1F, 0x29, 0x37])
    };
    let stroke = tiny_skia::Stroke {
        width: 2.5,
        line_cap: tiny_skia::LineCap::Round,
        line_join: tiny_skia::LineJoin::Round,
        ..Default::default()
    };
    pixmap.stroke_path(&shield_path(), &outline, &stroke, transform, None);

    let glyph = glyph_path(variant);
    pixmap.stroke_path(
        &glyph,
        &tiny_skia::Paint {
            anti_alias: true,
            ..color_paint([0xFF, 0xFF, 0xFF])
        },
        &tiny_skia::Stroke {
            width: 6.0,
            ..stroke
        },
        transform,
        None,
    );

    let seal = seal_path();
    pixmap.fill_path(
        &seal,
        &tiny_skia::Paint {
            anti_alias: true,
            ..color_paint(crate::model::SEAL_RGB)
        },
        tiny_skia::FillRule::Winding,
        transform,
        None,
    );
    pixmap.stroke_path(
        &seal_glyph_path(),
        &tiny_skia::Paint {
            anti_alias: true,
            ..color_paint([0xFF, 0xFF, 0xFF])
        },
        &tiny_skia::Stroke {
            width: 2.0,
            line_cap: tiny_skia::LineCap::Square,
            line_join: tiny_skia::LineJoin::Miter,
            ..Default::default()
        },
        transform,
        None,
    );

    demultiply(pixmap.take())
}

/// Converts the premultiplied tiny-skia buffer into the straight alpha
/// RGBA that `Icon::from_rgba` expects (matters on antialiased edges).
fn demultiply(rgba: Vec<u8>) -> Vec<u8> {
    let mut out = rgba;
    let (pixels, _) = out.as_chunks_mut::<4>();
    for px in pixels {
        let a = px[3] as u16;
        if a == 0 || a == 255 {
            continue;
        }
        for c in &mut px[..3] {
            *c = ((*c as u16 * 255 + a / 2) / a) as u8;
        }
    }
    out
}

fn color_paint(rgb: [u8; 3]) -> tiny_skia::Paint<'static> {
    let mut paint = tiny_skia::Paint::default();
    paint.set_color_rgba8(rgb[0], rgb[1], rgb[2], 255);
    paint
}

/// Open ensō ring around the shield; the gap keeps the mark airy.
fn enso_path() -> tiny_skia::Path {
    let mut builder = tiny_skia::PathBuilder::new();
    for index in 0..=56 {
        let angle = (-35.0_f32 + 295.0 * index as f32 / 56.0).to_radians();
        let x = 32.0 + 30.0 * angle.cos();
        let y = 32.0 + 30.0 * angle.sin();
        if index == 0 {
            builder.move_to(x, y);
        } else {
            builder.line_to(x, y);
        }
    }
    builder.finish().expect("static enso path")
}

/// Small hanko seal in the lower-right corner.
fn seal_path() -> tiny_skia::Path {
    let mut builder = tiny_skia::PathBuilder::new();
    builder.move_to(48.0, 48.0);
    builder.line_to(62.0, 48.0);
    builder.line_to(62.0, 62.0);
    builder.line_to(48.0, 62.0);
    builder.close();
    builder.finish().expect("static seal path")
}

/// Geometric S signature inside the seal, drawn without a font.
fn seal_glyph_path() -> tiny_skia::Path {
    let mut builder = tiny_skia::PathBuilder::new();
    builder.move_to(58.0, 52.0);
    builder.line_to(52.0, 52.0);
    builder.line_to(52.0, 56.0);
    builder.line_to(58.0, 56.0);
    builder.line_to(58.0, 60.0);
    builder.line_to(52.0, 60.0);
    builder.finish().expect("static seal glyph path")
}

/// The angular shield silhouette inside the 64×64 canvas, with a shallow
/// top notch and tapered lower half.
fn shield_path() -> tiny_skia::Path {
    let mut builder = tiny_skia::PathBuilder::new();
    builder.move_to(8.0, 11.0);
    builder.line_to(26.0, 4.0);
    builder.line_to(32.0, 7.0);
    builder.line_to(38.0, 4.0);
    builder.line_to(56.0, 11.0);
    builder.line_to(54.0, 34.0);
    builder.quad_to(53.0, 47.0, 32.0, 60.0);
    builder.quad_to(11.0, 47.0, 10.0, 34.0);
    builder.close();
    builder.finish().expect("static shield path")
}

/// Right-hand plane of the shield, clipped by the same outer silhouette.
fn facet_path() -> tiny_skia::Path {
    let mut builder = tiny_skia::PathBuilder::new();
    builder.move_to(32.0, 7.0);
    builder.line_to(38.0, 4.0);
    builder.line_to(56.0, 11.0);
    builder.line_to(54.0, 34.0);
    builder.quad_to(53.0, 47.0, 32.0, 60.0);
    builder.close();
    builder.finish().expect("static facet path")
}

/// The white state glyph inside the shield, as a stroke path.
fn glyph_path(variant: TrayVariant) -> tiny_skia::Path {
    let mut builder = tiny_skia::PathBuilder::new();
    match variant {
        TrayVariant::Protected => {
            builder.move_to(21.0, 30.0);
            builder.line_to(28.5, 38.0);
            builder.line_to(44.0, 21.0);
        }
        TrayVariant::Troubled => {
            builder.move_to(32.0, 19.0);
            builder.line_to(32.0, 35.0);
            builder.move_to(32.0, 42.0);
            builder.line_to(32.0, 43.0);
        }
        TrayVariant::Offline => {
            builder.move_to(23.0, 23.0);
            builder.line_to(41.0, 41.0);
            builder.move_to(41.0, 23.0);
            builder.line_to(23.0, 41.0);
        }
    }
    builder.finish().expect("static glyph path")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pixel_sized(rgba: &[u8], size: u32, x: u32, y: u32) -> [u8; 4] {
        let index = ((y * size + x) * 4) as usize;
        [
            rgba[index],
            rgba[index + 1],
            rgba[index + 2],
            rgba[index + 3],
        ]
    }

    fn pixel(rgba: &[u8], x: u32, y: u32) -> [u8; 4] {
        pixel_sized(rgba, ICON_SIZE, x, y)
    }

    #[test]
    fn shield_variants_use_brand_colors() {
        for (variant, expected) in [
            (model::TrayVariant::Protected, model::GREEN_RGB),
            (model::TrayVariant::Troubled, model::RED_RGB),
            (model::TrayVariant::Offline, [0x6B, 0x72, 0x80]),
        ] {
            let rgba = shield_rgba(variant);
            assert_eq!(rgba.len(), (ICON_SIZE * ICON_SIZE * 4) as usize);
            // interior of the shield, safely away from glyph and outline
            let [r, g, b, a] = pixel(&rgba, 20, 14);
            assert_eq!([r, g, b], expected, "variant {variant:?}");
            assert_eq!(a, 255);
        }
    }

    #[test]
    fn shield_variants_differ() {
        let green = shield_rgba(model::TrayVariant::Protected);
        let red = shield_rgba(model::TrayVariant::Troubled);
        let gray = shield_rgba(model::TrayVariant::Offline);
        assert_ne!(green, red);
        assert_ne!(green, gray);
        assert_ne!(red, gray);
    }

    #[test]
    fn glyphs_are_white_and_corners_transparent() {
        let green = shield_rgba(model::TrayVariant::Protected);
        // middle of the checkmark stroke
        let [r, g, b, a] = pixel(&green, 28, 37);
        assert_eq!([r, g, b], [0xFF, 0xFF, 0xFF]);
        assert_eq!(a, 255);

        let gray = shield_rgba(model::TrayVariant::Offline);
        // middle of the ✕ stroke
        let [r, g, b, a] = pixel(&gray, 32, 32);
        assert_eq!([r, g, b], [0xFF, 0xFF, 0xFF]);
        assert_eq!(a, 255);
        // outside the shield: fully transparent
        let [.., a] = pixel(&gray, 2, 2);
        assert_eq!(a, 0);
    }

    #[test]
    fn shield_icon_wraps_the_raster() {
        let icon = shield_icon(model::TrayVariant::Protected);
        assert!(icon.is_ok(), "raster must be a valid tray icon");
    }

    #[test]
    fn sized_shield_has_expected_dimensions_and_transparent_corners() {
        let rgba = shield_rgba_sized(model::TrayVariant::Protected, 128);
        assert_eq!(rgba.len(), 128 * 128 * 4);
        assert_eq!(pixel_sized(&rgba, 128, 2, 2)[3], 0);
        assert_eq!(pixel_sized(&rgba, 128, 126, 126)[3], 0);
    }

    #[test]
    fn enso_and_hanko_complement_the_state_shield() {
        let rgba = shield_rgba(model::TrayVariant::Protected);
        assert_eq!(pixel(&rgba, 62, 32), [0x16, 0xA3, 0x4A, 0xFF]);
        assert_eq!(pixel(&rgba, 55, 54), [0xA9, 0x3B, 0x32, 0xFF]);
        assert_eq!(pixel(&rgba, 55, 52), [0xFF, 0xFF, 0xFF, 0xFF]);
        assert_eq!(pixel(&rgba, 28, 37), [0xFF, 0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn right_facet_distinguishes_modern_mark() {
        let rgba = shield_rgba(model::TrayVariant::Protected);
        let left = pixel(&rgba, 20, 14);
        let right = pixel(&rgba, 46, 14);
        assert_eq!(left, [0x16, 0xA3, 0x4A, 0xFF]);
        assert_eq!(right[3], 0xFF);
        assert!(right[1] < left[1], "right facet must be visibly darker");
    }
}
