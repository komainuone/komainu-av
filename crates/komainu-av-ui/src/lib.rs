//! # komainu-av-ui
//!
//! The minimalist desktop UI (spec §3, Phase 4):
//!
//! - native `eframe/egui`, compact 640 x 400 px window, resizable, no
//!   dashboard cards or graphs,
//! - one large protection emblem, a state text, a short description, the
//!   last important event, **Zkontrolovat soubor…**, and left navigation:
//!   **Přehled**, **Události**, **Ochrana**, **Systém**,
//! - green `#16A34A` shield for `PROTECTED`, red `#DC2626` for states
//!   that need attention; the state is never signaled by color alone
//!   (always icon + text),
//! - no window or notification on ordinary allows, no nagging on
//!   `UNKNOWN`, no animated threat scores, no ads, no upsell,
//! - read-only view over the daemon IPC socket (no privileges needed),
//!   on-demand file scan through the shared CLI pipeline,
//! - zero network telemetry: the only outbound channel is the local Unix
//!   socket of `komainu-avd`,
//! - a tray icon with the same shield (issue #10): the icon reflects the
//!   daemon state (green = protected, red = attention/unprotected, gray =
//!   daemon down), closing the window hides it to the tray and **Quit**
//!   lives only in the tray menu.
//!
//! [`model`] holds the pure mapping logic (unit-tested without a
//! display); [`app`] is the egui layer; [`tray`] owns the tray icon,
//! its menu and the shield rasterization.

pub mod app;
pub mod model;
pub mod theme;
pub mod tray;
