//! egui layer of the desktop UI (spec §3, Phase 4).
//!
//! All rendering state derives from [`crate::model`]; this module only
//! owns windows, threads and widgets. Every daemon interaction happens on
//! a worker thread (`std::thread` + channel) so the window never blocks,
//! and the file picker runs off the UI thread as the XDG portal requires.

use eframe::egui;
use eframe::egui::{Color32, Context, RichText, Stroke, Ui, ViewportCommand};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use komainu_av_core::{Decision, ProtectionState};
use komainu_av_proto::client::{default_socket_path, query};
use komainu_av_proto::{
    ClientRequest, DaemonResponse, DoctorResponse, EventsResponse, ScanVerdict, StatusResponse,
};

use crate::model;
use crate::theme;
use crate::tray::{self, TrayCommand, TrayHandle};

const POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Messages worker threads send back into the UI loop.
enum UiMsg {
    /// `status` + `events` answers arrived.
    Live(Box<StatusResponse>, Box<EventsResponse>),
    /// `doctor` answer arrived.
    Doctor(Box<DoctorResponse>),
    /// The daemon socket did not answer.
    Down(String),
    /// The file picker closed (path or cancel).
    Picked(Option<PathBuf>),
    /// The on-demand scan finished.
    ScanDone(PathBuf, Result<(String, ScanVerdict), String>),
}

/// Which secondary view is active (the shield is the home view).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum View {
    /// Home: shield + description + last event + buttons.
    Shield,
    /// Recent audit events.
    Events,
    /// Read-only protection health (`doctor`).
    Protection,
    /// Cylance-style System Check table (issue #10).
    Status,
}

/// State of the on-demand scan feature.
enum ScanState {
    /// Nothing scanned yet.
    Idle,
    /// A scan (or the file picker) is running.
    Running,
    /// A scan finished; show the verdict until dismissed.
    Done {
        /// Scanned path.
        path: PathBuf,
        /// ssdeep digest of the file.
        digest: String,
        /// Pipeline verdict.
        verdict: ScanVerdict,
    },
    /// The scan failed (missing file, store error…).
    Failed(String),
}

/// The eframe application.
pub struct KomainuAvApp {
    view: View,
    socket: PathBuf,
    store: PathBuf,
    live: Option<(Box<StatusResponse>, Box<EventsResponse>)>,
    last_state: Option<ProtectionState>,
    alert: Option<String>,
    down_reason: Option<String>,
    doctor: Option<Box<DoctorResponse>>,
    scan: ScanState,
    status_in_flight: bool,
    doctor_in_flight: bool,
    last_poll: Instant,
    tx: Sender<UiMsg>,
    rx: Receiver<UiMsg>,
    /// Tray icon; `None` when the tray backend failed to start (then
    /// closing the window still quits normally).
    tray: Option<TrayHandle>,
    /// Commands from the tray menu / tray icon clicks.
    tray_rx: Receiver<TrayCommand>,
    /// Set by tray *Quit* so the next close event really exits.
    quitting: bool,
    /// Winit picked a Wayland backend (close hides by minimizing there;
    /// winit's `set_visible` is a no-op on Wayland).
    wayland: bool,
    ctx: Context,
    shield_textures: HashMap<model::TrayVariant, egui::TextureHandle>,
}

impl KomainuAvApp {
    /// Creates the app and kicks off the first status query.
    pub fn new(ctx: &Context, socket_override: Option<PathBuf>) -> Self {
        let config = komainu_av_core::KomainuAvConfig::load(std::path::Path::new(
            komainu_av_proto::client::DEFAULT_CONFIG_PATH,
        ))
        .ok();
        let socket = default_socket_path(socket_override.as_deref());
        let store = config
            .map(|config| config.storage.references_dir.join("references.db"))
            .unwrap_or_else(|| PathBuf::from("/var/lib/komainu-av/references/references.db"));
        let (tx, rx) = mpsc::channel();
        let (tray_tx, tray_rx) = mpsc::channel();
        let tray = TrayHandle::new(ctx, tray_tx);
        if tray.is_none() {
            eprintln!("komainu-av-ui: tray backend unavailable; running without a tray icon");
        }
        let mut app = Self {
            view: View::Shield,
            socket,
            store,
            live: None,
            last_state: None,
            alert: None,
            down_reason: None,
            doctor: None,
            scan: ScanState::Idle,
            status_in_flight: false,
            doctor_in_flight: false,
            last_poll: Instant::now(),
            tx,
            rx,
            tray,
            tray_rx,
            quitting: false,
            wayland: is_wayland_display(),
            ctx: ctx.clone(),
            shield_textures: HashMap::new(),
        };
        app.refresh_status();
        app
    }

    fn shield_texture(
        &mut self,
        ctx: &Context,
        variant: model::TrayVariant,
    ) -> egui::TextureHandle {
        self.shield_textures
            .entry(variant)
            .or_insert_with(|| {
                let rgba = tray::shield_rgba_sized(variant, 128);
                let image = egui::ColorImage::from_rgba_unmultiplied([128, 128], &rgba);
                ctx.load_texture(
                    format!("komainu-av-shield-{variant:?}"),
                    image,
                    egui::TextureOptions::LINEAR,
                )
            })
            .clone()
    }

    fn spawn_worker(&self, f: impl FnOnce(Sender<UiMsg>) + Send + 'static) {
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            f(tx);
            ctx.request_repaint();
        });
    }

    fn refresh_status(&mut self) {
        if self.status_in_flight {
            return;
        }
        self.status_in_flight = true;
        self.last_poll = Instant::now();
        let socket = self.socket.clone();
        self.spawn_worker(move |tx| {
            let status = query(&socket, &ClientRequest::Status);
            let events = query(&socket, &ClientRequest::Events { limit: 100 });
            match (status, events) {
                (Ok(DaemonResponse::Status(status)), Ok(DaemonResponse::Events(events))) => {
                    let _ = tx.send(UiMsg::Live(Box::new(status), Box::new(events)));
                }
                (Ok(DaemonResponse::Error { detail, .. }), _)
                | (_, Ok(DaemonResponse::Error { detail, .. })) => {
                    let _ = tx.send(UiMsg::Down(detail));
                }
                (Err(err), _) | (_, Err(err)) => {
                    let _ = tx.send(UiMsg::Down(err.to_string()));
                }
                _ => {
                    let _ = tx.send(UiMsg::Down("daemon odpověděl nečekanou zprávou".to_owned()));
                }
            }
        });
    }

    fn refresh_doctor(&mut self) {
        if self.doctor_in_flight {
            return;
        }
        self.doctor_in_flight = true;
        let socket = self.socket.clone();
        self.spawn_worker(move |tx| match query(&socket, &ClientRequest::Doctor) {
            Ok(DaemonResponse::Doctor(report)) => {
                let _ = tx.send(UiMsg::Doctor(Box::new(report)));
            }
            Ok(DaemonResponse::Error { detail, .. }) => {
                let _ = tx.send(UiMsg::Down(detail));
            }
            Ok(_) => {
                let _ = tx.send(UiMsg::Down("daemon odpověděl nečekanou zprávou".to_owned()));
            }
            Err(err) => {
                let _ = tx.send(UiMsg::Down(err.to_string()));
            }
        });
    }

    fn open_picker(&self) {
        self.spawn_worker(move |tx| {
            let picked = rfd::FileDialog::new()
                .set_title("Vybrat soubor ke kontrole")
                .pick_file();
            let _ = tx.send(UiMsg::Picked(picked));
        });
    }

    fn start_scan(&self, path: PathBuf) {
        let store = self.store.clone();
        let scanned = path.clone();
        self.spawn_worker(move |tx| {
            let result = komainu_av_cli::scan_to_verdict(&scanned, &[], Some(&store))
                .map(|(digest, verdict)| (digest.to_string(), verdict))
                .map_err(|err| err.to_string());
            let _ = tx.send(UiMsg::ScanDone(scanned, result));
        });
    }

    fn open_view(&mut self, view: View) {
        self.view = view;
        match view {
            View::Shield | View::Events | View::Status => self.refresh_status(),
            View::Protection => self.refresh_doctor(),
        }
    }

    /// Applies tray commands: *Zobrazit přehled* or a click on the icon shows the
    /// window again; *Quit* exits the whole app even while hidden.
    fn drain_tray(&mut self, ctx: &Context) {
        while let Ok(command) = self.tray_rx.try_recv() {
            match command {
                TrayCommand::Show => {
                    ctx.send_viewport_cmd(ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(ViewportCommand::Focus);
                }
                TrayCommand::Quit => {
                    self.quitting = true;
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
            }
        }
    }

    /// Keeps the tray icon variant and tooltip in sync with the last
    /// status poll (issue #10).
    fn update_tray(&mut self) {
        let Some(tray) = self.tray.as_mut() else {
            return;
        };
        let live = self.live.as_ref().map(|(status, _)| status.as_ref());
        tray.update(model::tray_variant(live), &model::tray_tooltip(live));
    }

    fn drain_messages(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                UiMsg::Live(status, events) => {
                    self.status_in_flight = false;
                    let newest = events.events.first();
                    let next_alert =
                        model::should_notify(self.last_state, status.protection_state, newest);
                    if let Some(message) = next_alert {
                        self.alert = Some(message);
                    } else if status.protection_state == ProtectionState::Protected {
                        self.alert = None;
                    }
                    self.last_state = Some(status.protection_state);
                    self.live = Some((status, events));
                    self.down_reason = None;
                }
                UiMsg::Doctor(report) => {
                    self.doctor_in_flight = false;
                    self.doctor = Some(report);
                    self.down_reason = None;
                }
                UiMsg::Down(reason) => {
                    self.status_in_flight = false;
                    self.doctor_in_flight = false;
                    if let Some(message) =
                        model::should_notify(self.last_state, ProtectionState::Unprotected, None)
                    {
                        self.alert = Some(message);
                    }
                    self.last_state = Some(ProtectionState::Unprotected);
                    self.live = None;
                    self.doctor = None;
                    self.down_reason = Some(reason);
                }
                UiMsg::Picked(Some(path)) => {
                    self.scan = ScanState::Running;
                    self.start_scan(path);
                }
                UiMsg::Picked(None) => {
                    if matches!(self.scan, ScanState::Running) {
                        self.scan = ScanState::Idle;
                    }
                }
                UiMsg::ScanDone(path, Ok((digest, verdict))) => {
                    self.scan = ScanState::Done {
                        path,
                        digest,
                        verdict,
                    };
                }
                UiMsg::ScanDone(_, Err(err)) => {
                    self.scan = ScanState::Failed(err);
                }
            }
        }
    }
}

/// Best-effort path for the scan result card.
impl eframe::App for KomainuAvApp {
    fn logic(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.drain_messages();
        self.drain_tray(ctx);
        self.update_tray();
        if self.last_poll.elapsed() >= POLL_INTERVAL {
            self.refresh_status();
            if self.view == View::Protection {
                self.refresh_doctor();
            }
        }
        // Issue #10: closing the window hides it to the tray; only the
        // tray *Quit* (or a missing tray backend) lets the close through.
        // winit cannot hide a window on Wayland (`set_visible` is a
        // no-op there), so minimizing is the compositor-honored fallback;
        // restoring from the taskbar stays a user action on Wayland.
        let close_requested = ctx.input(|i| i.viewport().close_requested());
        if close_requested && !self.quitting && self.tray.is_some() {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            if self.wayland {
                ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
            } else {
                ctx.send_viewport_cmd(ViewportCommand::Visible(false));
            }
        }
        ctx.request_repaint_after(POLL_INTERVAL);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let colors = theme::palette(ui.visuals().dark_mode);
        let brand = self.shield_texture(ui.ctx(), model::TrayVariant::Protected);

        egui::Panel::top("header")
            .exact_size(64.0)
            .frame(
                egui::Frame::default()
                    .fill(colors.surface)
                    .inner_margin(egui::Margin::symmetric(20, 11)),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.add(egui::Image::new((brand.id(), egui::vec2(36.0, 36.0))));
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        ui.label(RichText::new("KOMAINU AV").size(18.0).strong());
                        ui.label(
                            RichText::new("TICHÁ PRE-EXECUTION OCHRANA")
                                .size(9.0)
                                .color(colors.muted),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("\u{21BB}").size(18.0).color(colors.muted),
                                )
                                .fill(colors.surface)
                                .stroke(Stroke::NONE),
                            )
                            .on_hover_text("Obnovit stav")
                            .clicked()
                        {
                            self.open_view(self.view);
                        }
                        hanko_seal(ui, &colors);
                        let (mode, online) = match &self.live {
                            Some((status, _)) => (status.mode.as_str().to_uppercase(), true),
                            None => ("OFFLINE".to_owned(), false),
                        };
                        egui::Frame::default()
                            .fill(if online {
                                colors.accent
                            } else {
                                colors.elevated
                            })
                            .corner_radius(6.0)
                            .inner_margin(egui::Margin::symmetric(10, 5))
                            .show(ui, |ui| {
                                ui.label(RichText::new(mode).size(9.0).strong().color(if online {
                                    colors.on_accent
                                } else {
                                    colors.muted
                                }));
                            });
                    });
                });
            });

        egui::Panel::left("navigation")
            .exact_size(92.0)
            .frame(
                egui::Frame::default()
                    .fill(colors.surface)
                    .inner_margin(egui::Margin::symmetric(8, 14)),
            )
            .show(ui, |ui| {
                for (candidate, label, icon) in [
                    (View::Shield, "Přehled", NavIcon::Shield),
                    (View::Events, "Události", NavIcon::Events),
                    (View::Protection, "Ochrana", NavIcon::Protection),
                    (View::Status, "Systém", NavIcon::System),
                ] {
                    if nav_item(ui, label, icon, self.view == candidate, &colors).clicked() {
                        self.open_view(candidate);
                    }
                    ui.add_space(6.0);
                }
                ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                    ui.label(RichText::new("BEZ CLOUDU").size(8.0).color(colors.muted));
                    egui::Frame::default()
                        .fill(colors.accent)
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(9, 5))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("LOKÁLNÍ")
                                    .size(8.0)
                                    .strong()
                                    .color(colors.on_accent),
                            );
                        });
                });
            });

        egui::CentralPanel::default()
            .frame(
                egui::Frame::default()
                    .fill(colors.background)
                    .inner_margin(egui::Margin::symmetric(24, 16)),
            )
            .show(ui, |ui| match self.view {
                View::Shield => self.shield_view(ui),
                View::Events => self.events_view(ui),
                View::Protection => self.protection_view(ui),
                View::Status => self.status_view(ui),
            });
    }
}

fn hanko_seal(ui: &mut Ui, colors: &theme::Palette) {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(26.0, 26.0), egui::Sense::hover());
    ui.painter().rect_filled(rect, 3.0, colors.seal);
    ui.painter().rect_stroke(
        rect.shrink(2.0),
        1.0,
        Stroke::new(0.7, Color32::from_white_alpha(150)),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        "SEI",
        egui::FontId::proportional(9.0),
        Color32::WHITE,
    );
    response.on_hover_text("SEI — japonská pečeť klidu a ticha");
}

#[derive(Clone, Copy)]
enum NavIcon {
    Shield,
    Events,
    Protection,
    System,
}

fn nav_item(
    ui: &mut Ui,
    label: &str,
    icon: NavIcon,
    selected: bool,
    colors: &theme::Palette,
) -> egui::Response {
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 50.0), egui::Sense::click());
    let color = if selected {
        colors.accent
    } else {
        colors.muted
    };
    if selected || response.hovered() {
        ui.painter().rect_filled(rect, 7.0, colors.elevated);
    }
    if selected {
        ui.painter().rect_filled(
            egui::Rect::from_min_size(rect.min, egui::vec2(3.0, rect.height())),
            2.0,
            colors.accent,
        );
    }
    let icon_center = egui::pos2(rect.center().x, rect.top() + 17.0);
    paint_nav_icon(ui.painter(), icon_center, icon, color);
    ui.painter().text(
        egui::pos2(rect.center().x, rect.bottom() - 10.0),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(10.0),
        color,
    );
    response
}

fn paint_nav_icon(painter: &egui::Painter, center: egui::Pos2, icon: NavIcon, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    let point = |x: f32, y: f32| center + egui::vec2(x, y);
    match icon {
        NavIcon::Shield => {
            painter.add(egui::Shape::closed_line(
                vec![
                    point(-6.0, -7.0),
                    point(0.0, -9.0),
                    point(6.0, -7.0),
                    point(5.0, 1.0),
                    point(0.0, 8.0),
                    point(-5.0, 1.0),
                ],
                stroke,
            ));
        }
        NavIcon::Events => {
            for y in [-6.0, 0.0, 6.0] {
                painter.line_segment([point(-4.0, y), point(7.0, y)], stroke);
                painter.circle_filled(point(-8.0, y), 1.2, color);
            }
        }
        NavIcon::Protection => {
            painter.circle_stroke(center, 8.0, stroke);
            painter.add(egui::Shape::line(
                vec![point(-4.0, 0.0), point(-1.0, 3.0), point(5.0, -4.0)],
                stroke,
            ));
        }
        NavIcon::System => {
            for y in [-6.0, 0.0, 6.0] {
                painter.line_segment([point(-8.0, y), point(8.0, y)], stroke);
            }
            painter.circle_filled(point(-3.0, -6.0), 2.5, color);
            painter.circle_filled(point(4.0, 0.0), 2.5, color);
            painter.circle_filled(point(-1.0, 6.0), 2.5, color);
        }
    }
}

fn protection_emblem(
    ui: &mut Ui,
    shield: &egui::TextureHandle,
    state_color: Color32,
    colors: &theme::Palette,
) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(140.0, 108.0), egui::Sense::hover());
    let monitor = egui::Rect::from_center_size(
        egui::pos2(rect.center().x, rect.top() + 52.0),
        egui::vec2(94.0, 62.0),
    );
    let enso = (0..=56)
        .map(|index| {
            let angle = (-35.0_f32 + 295.0 * index as f32 / 56.0).to_radians();
            egui::pos2(
                monitor.center().x + 51.0 * angle.cos(),
                monitor.center().y + 51.0 * angle.sin(),
            )
        })
        .collect::<Vec<_>>();
    ui.painter().add(egui::Shape::line(
        enso,
        Stroke::new(1.4, state_color.gamma_multiply(0.22)),
    ));
    ui.painter().rect_filled(monitor, 8.0, colors.surface);
    ui.painter().rect_stroke(
        monitor,
        8.0,
        Stroke::new(2.0, state_color),
        egui::StrokeKind::Outside,
    );
    let shield_rect = egui::Rect::from_center_size(monitor.center(), egui::vec2(40.0, 40.0));
    ui.painter().image(
        shield.id(),
        shield_rect,
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        Color32::WHITE,
    );
    let base = egui::pos2(monitor.center().x, monitor.bottom() + 13.0);
    ui.painter().line_segment(
        [egui::pos2(monitor.center().x, monitor.bottom()), base],
        Stroke::new(2.0, state_color),
    );
    ui.painter().line_segment(
        [base - egui::vec2(15.0, 0.0), base + egui::vec2(15.0, 0.0)],
        Stroke::new(2.0, state_color),
    );
}

impl KomainuAvApp {
    fn shield_view(&mut self, ui: &mut Ui) {
        let colors = theme::palette(ui.visuals().dark_mode);
        let live = self.live.as_ref().map(|(status, _)| status.as_ref());
        let shield = self.shield_texture(ui.ctx(), model::tray_variant(live));
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                let (view, description, latest) = match (&self.live, &self.down_reason) {
                    (Some((status, events)), _) => (
                        model::shield(status.protection_state),
                        model::describe(status),
                        model::latest_significant(&events.events),
                    ),
                    _ => {
                        let (view, description) = model::daemon_down();
                        (view, description, None)
                    }
                };
                let state_color = match view.kind {
                    model::ShieldKind::Green => colors.success,
                    model::ShieldKind::Red => colors.danger,
                };

                ui.vertical_centered(|ui| {
                    protection_emblem(ui, &shield, state_color, &colors);
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(view.title.to_uppercase())
                            .size(22.0)
                            .color(state_color),
                    );
                    ui.add(
                        egui::Label::new(RichText::new(description).size(11.0).color(colors.muted))
                            .wrap(),
                    );
                    ui.add_space(8.0);
                    let check = egui::Button::new(
                        RichText::new("Zkontrolovat soubor\u{2026}")
                            .size(13.0)
                            .strong()
                            .color(colors.on_accent),
                    )
                    .fill(colors.accent)
                    .stroke(Stroke::NONE)
                    .corner_radius(8.0);
                    if ui
                        .add_enabled(
                            !matches!(self.scan, ScanState::Running),
                            check.min_size(egui::vec2(176.0, 32.0)),
                        )
                        .on_hover_text("Vybrat soubor a zkontrolovat ho bez spuštění")
                        .clicked()
                    {
                        self.scan = ScanState::Running;
                        self.open_picker();
                    }
                });

                if let Some(alert) = &self.alert {
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(format!("\u{26A0} {alert}"))
                            .small()
                            .color(rgb(model::RED_RGB)),
                    );
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let right_width = 112.0;
                    let left_width = (ui.available_width() - right_width - 8.0).max(140.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(left_width, 52.0),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            egui::Frame::default()
                                .fill(colors.surface)
                                .corner_radius(7.0)
                                .inner_margin(egui::Margin::symmetric(10, 6))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new("POSLEDNÍ DŮLEŽITÁ UDÁLOST")
                                            .size(8.0)
                                            .strong()
                                            .color(colors.muted),
                                    );
                                    let line = latest
                                        .unwrap_or_else(|| "Žádné důležité události.".to_owned());
                                    ui.add(
                                        egui::Label::new(RichText::new(line).size(10.0)).truncate(),
                                    );
                                });
                        },
                    );
                    ui.add_space(8.0);
                    egui::Frame::default()
                        .fill(colors.surface)
                        .stroke(Stroke::new(1.0, colors.border))
                        .corner_radius(7.0)
                        .inner_margin(egui::Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.set_width(right_width - 20.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("BEZ SPUŠTĚNÍ")
                                        .size(9.0)
                                        .strong()
                                        .color(colors.success),
                                );
                                ui.label(
                                    RichText::new("jen čtení souboru")
                                        .size(8.0)
                                        .color(colors.muted),
                                );
                            });
                        });
                });

                if !matches!(self.scan, ScanState::Idle) {
                    ui.add_space(8.0);
                    if scan_card(ui, &self.scan) {
                        self.scan = ScanState::Idle;
                    }
                }
            });
    }

    fn events_view(&mut self, ui: &mut Ui) {
        let colors = theme::palette(ui.visuals().dark_mode);
        section_heading(ui, "Události", "Důležité změny ochrany a výsledky kontrol");
        match (&self.live, &self.down_reason) {
            (Some((_, events)), _) => {
                if events.events.is_empty() {
                    ui.label(RichText::new("Žádné události.").color(colors.muted));
                    return;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for event in &events.events {
                        egui::Frame::default()
                            .fill(colors.surface)
                            .corner_radius(8.0)
                            .inner_margin(egui::Margin::symmetric(10, 7))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(model::format_event(event)).size(11.0),
                                    )
                                    .wrap(),
                                );
                            });
                        ui.add_space(5.0);
                    }
                });
            }
            _ => {
                let (_, text) = model::daemon_down();
                ui.label(RichText::new(text).color(rgb(model::RED_RGB)));
            }
        }
    }

    fn protection_view(&mut self, ui: &mut Ui) {
        let colors = theme::palette(ui.visuals().dark_mode);
        section_heading(ui, "Ochrana", "Kontrola služby, senzoru a skeneru");
        match (&self.doctor, &self.down_reason) {
            (Some(report), _) => {
                let view = model::shield(report.protection_state);
                ui.label(
                    RichText::new(format!(
                        "{} {} · {}",
                        view.icon,
                        view.title,
                        report.protection_state.as_str()
                    ))
                    .size(13.0)
                    .strong()
                    .color(match view.kind {
                        model::ShieldKind::Green => colors.success,
                        model::ShieldKind::Red => colors.danger,
                    }),
                );
                ui.add_space(8.0);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for check in &report.checks {
                        egui::Frame::default()
                            .fill(colors.surface)
                            .corner_radius(8.0)
                            .inner_margin(egui::Margin::symmetric(10, 7))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    ui.label(check_status_icon(check.status));
                                    ui.label(RichText::new(&check.name).strong());
                                });
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&check.detail).size(11.0).color(colors.muted),
                                    )
                                    .wrap(),
                                );
                            });
                        ui.add_space(5.0);
                    }
                });
            }
            _ => {
                let (_, text) = model::daemon_down();
                ui.label(RichText::new(text).color(rgb(model::RED_RGB)));
            }
        }
    }

    /// Cylance System Check style table (issue #10): component, state,
    /// detail — fed by the same 5 s status poll as the tray icon.
    fn status_view(&mut self, ui: &mut Ui) {
        section_heading(
            ui,
            "Stav systému",
            "Komponenty ochrany a aktuální konfigurace",
        );
        let live = self.live.as_ref().map(|(status, _)| status.as_ref());
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("system_check")
                .num_columns(3)
                .striped(true)
                .spacing([18.0, 6.0])
                .show(ui, |ui| {
                    for row in model::system_check(live, &self.socket) {
                        ui.label(RichText::new(&row.component).strong());
                        let state = RichText::new(&row.state).color(if row.ok {
                            Color32::from_rgb(
                                model::GREEN_RGB[0],
                                model::GREEN_RGB[1],
                                model::GREEN_RGB[2],
                            )
                        } else {
                            Color32::from_rgb(
                                model::RED_RGB[0],
                                model::RED_RGB[1],
                                model::RED_RGB[2],
                            )
                        });
                        ui.label(state);
                        ui.label(RichText::new(&row.detail).small().weak());
                        ui.end_row();
                    }
                });
        });
        ui.add_space(6.0);
        if live.is_none() {
            ui.label(
                RichText::new("Daemon komainu-avd neodpovídá; tray ikona je šedá (offline).")
                    .small()
                    .weak(),
            );
        }
        ui.label(
            RichText::new(format!(
                "Socket {} · stav se aktualizuje každých {} s",
                self.socket.display(),
                POLL_INTERVAL.as_secs()
            ))
            .small()
            .weak(),
        );
    }
}

fn check_status_icon(status: komainu_av_proto::CheckStatus) -> RichText {
    match status {
        komainu_av_proto::CheckStatus::Ok => RichText::new("\u{2713}").color(Color32::from_rgb(
            model::GREEN_RGB[0],
            model::GREEN_RGB[1],
            model::GREEN_RGB[2],
        )),
        komainu_av_proto::CheckStatus::Warn => {
            RichText::new("\u{26A0}").color(Color32::from_rgb(0xD9, 0x77, 0x06))
        }
        komainu_av_proto::CheckStatus::Fail => RichText::new("\u{2717}").color(Color32::from_rgb(
            model::RED_RGB[0],
            model::RED_RGB[1],
            model::RED_RGB[2],
        )),
    }
}

const fn rgb(rgb: [u8; 3]) -> Color32 {
    Color32::from_rgb(rgb[0], rgb[1], rgb[2])
}

fn section_heading(ui: &mut Ui, title: &str, subtitle: &str) {
    let colors = theme::palette(ui.visuals().dark_mode);
    ui.label(RichText::new(title).size(20.0).strong());
    ui.label(RichText::new(subtitle).size(11.0).color(colors.muted));
    ui.add_space(8.0);
}

/// Renders the scan outcome card; returns `true` when the user dismissed
/// it (the caller then resets the scan state).
fn scan_card(ui: &mut Ui, scan: &ScanState) -> bool {
    match scan {
        ScanState::Idle => false,
        ScanState::Running => {
            ui.label(RichText::new("Kontrola probíhá…").weak());
            false
        }
        ScanState::Failed(err) => {
            let mut dismissed = false;
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Kontrolu se nepodařilo dokončit").strong());
                    if ui
                        .add(egui::Button::new(RichText::new("zavřít").small()))
                        .clicked()
                    {
                        dismissed = true;
                    }
                });
                ui.label(RichText::new(err).small());
            });
            dismissed
        }
        ScanState::Done {
            path,
            digest,
            verdict,
        } => {
            let mut dismissed = false;
            let (headline, rgb) = decision_headline(&verdict.decision);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(headline)
                            .strong()
                            .color(Color32::from_rgb(rgb[0], rgb[1], rgb[2])),
                    );
                    if ui
                        .add(egui::Button::new(RichText::new("zavřít").small()))
                        .clicked()
                    {
                        dismissed = true;
                    }
                });
                ui.label(RichText::new(path.display().to_string()).small().weak());
                ui.label(RichText::new(format!("ssdeep: {digest}")).small().weak());
                ui.label(
                    RichText::new(format!(
                        "rozhodnutí: {} (akce: {})",
                        verdict.decision, verdict.policy_action
                    ))
                    .small()
                    .weak(),
                );
                if let Some(score) = verdict.unknown_score {
                    ui.label(
                        RichText::new(format!("unknown skóre: {score}"))
                            .small()
                            .weak(),
                    );
                }
                for neighbor in verdict.neighbors.iter().take(3) {
                    ui.label(
                        RichText::new(format!(
                            "  {} · {} · {:.0} %",
                            neighbor.reference_id,
                            neighbor.family_or_project,
                            neighbor.similarity.get() * 100.0
                        ))
                        .small()
                        .weak(),
                    );
                }
                ui.label(
                    RichText::new("Soubor byl pouze přečten, nikdy spuštěn.")
                        .small()
                        .weak(),
                );
            });
            dismissed
        }
    }
}

/// Czech headline + color for a pipeline decision (never color-only).
fn decision_headline(decision: &Decision) -> (&'static str, [u8; 3]) {
    match decision {
        Decision::KnownVariant => ("Shoda se známou hrozbou", model::RED_RGB),
        Decision::BenignSimilar => (
            "V pořádku — podobá se známému bezpečnému software",
            [0x16, 0xA3, 0x4A],
        ),
        Decision::DirectSuspicious => ("Podezřelý soubor", [0xD9, 0x77, 0x06]),
        Decision::Unknown => ("Neznámý soubor — bez verdiktu", [0x6B, 0x72, 0x80]),
        Decision::Abstain => ("Model se nevyjádřil", [0x6B, 0x72, 0x80]),
    }
}

/// Entry point for the desktop binary with the default daemon socket.
///
/// # Errors
///
/// Returns the eframe error when the window cannot be created.
pub fn run() -> Result<(), eframe::Error> {
    run_with_socket(None)
}

/// True when winit runs on the Wayland backend: `WAYLAND_DISPLAY` is
/// set and the backend was not forced to X11. Winit exposes no public
/// per-window check, and the only cost of a wrong guess is the hide
/// style after a window close (minimize vs true hide).
fn is_wayland_display() -> bool {
    let forced_x11 = std::env::var("WINIT_UNIX_BACKEND").is_ok_and(|v| v == "x11");
    std::env::var_os("WAYLAND_DISPLAY").is_some() && !forced_x11
}

/// Entry point for the desktop binary with an optional daemon socket
/// override (useful for non-root testing against a dedicated instance).
///
/// # Errors
///
/// Returns the eframe error when the window cannot be created.
pub fn run_with_socket(socket_override: Option<PathBuf>) -> Result<(), eframe::Error> {
    // Window icon: the same shield the tray shows, in the healthy
    // variant (issue #10; the tray variant follows the daemon state).
    let rgba = tray::shield_rgba(model::TrayVariant::Protected);
    let icon = egui::IconData {
        rgba,
        width: tray::ICON_SIZE,
        height: tray::ICON_SIZE,
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_icon(std::sync::Arc::new(icon))
            .with_inner_size([640.0, 400.0])
            .with_min_inner_size([560.0, 360.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Komainu AV",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_theme(egui::ThemePreference::System);
            theme::apply(&cc.egui_ctx);
            Ok(Box::new(KomainuAvApp::new(&cc.egui_ctx, socket_override)))
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ShieldKind;

    #[test]
    fn decision_headlines_never_rely_on_color_only() {
        let decisions = [
            Decision::KnownVariant,
            Decision::BenignSimilar,
            Decision::DirectSuspicious,
            Decision::Unknown,
            Decision::Abstain,
        ];
        let headlines: Vec<&str> = decisions
            .iter()
            .map(|decision| decision_headline(decision).0)
            .collect();
        for headline in &headlines {
            assert!(!headline.is_empty());
        }
        // distinct outcomes keep distinct headlines
        let mut sorted = headlines.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), headlines.len());
    }

    #[test]
    fn red_shield_used_for_unprotected_and_attention() {
        assert_eq!(
            model::shield(komainu_av_core::ProtectionState::Attention).kind,
            ShieldKind::Red
        );
        assert_eq!(
            model::shield(komainu_av_core::ProtectionState::Unprotected).kind,
            ShieldKind::Red
        );
    }
}
