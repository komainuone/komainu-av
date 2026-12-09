//! Pure, GUI-independent view model of the desktop UI (spec §3, §12
//! Phase 4).
//!
//! Everything the window renders is derived here from `komainu-av-proto`
//! responses so the mapping is unit-testable without a display:
//!
//! - [`shield`]: `ProtectionState` → the big shield (color **and** icon
//!   **and** text — the state is never communicated by color alone),
//! - [`describe`]: a single short human sentence for the current status,
//! - [`format_event`] / [`latest_significant`]: audit events rendered as
//!   one line each; routine `ALLOW` scans never surface as noise,
//! - [`daemon_down`]: the honest fallback view when the daemon socket does
//!   not answer (`UNPROTECTED`, with a hint how to start it).
//!
//! No function in this module performs I/O.

use std::path::Path;

use komainu_av_core::{DegradationCause, PolicyAction, ProtectionState};
use komainu_av_proto::{AuditEvent, AuditEventKind, StatusResponse};

/// Shield green, `#16A34A` (spec §3).
pub const GREEN_RGB: [u8; 3] = [0x16, 0xA3, 0x4A];
/// Shield red, `#DC2626` (spec §3).
pub const RED_RGB: [u8; 3] = [0xDC, 0x26, 0x26];
/// Cinnabar seal, `#A93B32` (Sora's hanko accent).
pub const SEAL_RGB: [u8; 3] = [0xA9, 0x3B, 0x32];

/// Which of the two shield variants is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShieldKind {
    /// Green: protected.
    Green,
    /// Red: attention or unprotected (spec §3: both are the red shield).
    Red,
}

/// Everything the big shield needs: color, icon and title together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShieldView {
    /// Which variant.
    pub kind: ShieldKind,
    /// Large title, e.g. `Chráněno`.
    pub title: &'static str,
    /// Icon glyph next to the title (never color-only signalling).
    pub icon: &'static str,
    /// Shield fill color as RGB bytes.
    pub rgb: [u8; 3],
}

impl ShieldView {
    /// Green shield view (constant).
    pub const GREEN: ShieldView = ShieldView {
        kind: ShieldKind::Green,
        title: "Chráněno",
        icon: "\u{2713}",
        rgb: GREEN_RGB,
    };
    /// Red shield view (constant).
    pub const RED: ShieldView = ShieldView {
        kind: ShieldKind::Red,
        title: "Vyžaduje pozornost",
        icon: "\u{26A0}",
        rgb: RED_RGB,
    };
}

/// Maps the daemon protection state to the shield (spec §3: `ATTENTION`
/// and `UNPROTECTED` share the red shield, `PROTECTED` is green).
pub fn shield(state: ProtectionState) -> ShieldView {
    match state {
        ProtectionState::Protected => ShieldView::GREEN,
        ProtectionState::Attention | ProtectionState::Unprotected => ShieldView::RED,
    }
}

/// One short Czech sentence describing a degradation cause.
pub fn cause_text(cause: DegradationCause) -> &'static str {
    match cause {
        DegradationCause::SensorInactive => "Ochrana senzoru neběží.",
        DegradationCause::PreExecCheckNonFunctional => {
            "Kontrola před spuštěním není funkční (skener neodpovídá)."
        }
        DegradationCause::ThreatAwaitingReview => "Blokovaná hrozba čeká na vaše posouzení.",
        DegradationCause::ModelInvalid => "Model nebo referenční index není platný.",
        DegradationCause::RepeatedScanErrors => "Opakované chyby kontroly souborů.",
        DegradationCause::SensorOverflow => {
            "Fronta událostí senzoru se přetekla; některé události mohly být ztraceny."
        }
    }
}

/// Short status description shown under the shield: distinguishes
/// `PROTECTED`, `ATTENTION` and `UNPROTECTED` by text as well as by the
/// active causes in daemon order (spec §3, §12 Phase 4).
pub fn describe(status: &StatusResponse) -> String {
    let causes = status
        .causes
        .iter()
        .map(|cause| cause_text(*cause))
        .collect::<Vec<_>>()
        .join(" ");

    match status.protection_state {
        ProtectionState::Protected if causes.is_empty() => format!(
            "Ochrana běží v režimu {} (epocha indexu {}).",
            status.mode.as_str(),
            status.reference_epoch
        ),
        ProtectionState::Protected => causes,
        ProtectionState::Attention if causes.is_empty() => {
            "Omezená ochrana (ATTENTION) — stav vyžaduje kontrolu.".to_owned()
        }
        ProtectionState::Attention => format!("Omezená ochrana: {causes}"),
        ProtectionState::Unprotected if causes.is_empty() => {
            "Počítač není chráněn (UNPROTECTED) — senzor nebo kontrola neběží.".to_owned()
        }
        ProtectionState::Unprotected => format!("Počítač není chráněn: {causes}"),
    }
}

/// The fallback view when the daemon socket does not answer: the UI stays
/// read-only and honest — `UNPROTECTED`, red shield, actionable hint
/// (spec §12 Phase 4: „UI funguje bez rootu … správně rozlišuje ATTENTION
/// a UNPROTECTED“).
pub fn daemon_down() -> (ShieldView, String) {
    (
        ShieldView::RED,
        "Služba komainu-avd neběží nebo neodpovídá — počítač není chráněn. \
Spusťte ji příkazem: systemctl start komainu-avd"
            .to_owned(),
    )
}

/// Formats `ms` since the Unix epoch as a local `HH:MM:SS` stamp.
fn time_stamp(timestamp_ms: i64) -> String {
    chrono::DateTime::from_timestamp_millis(timestamp_ms)
        .map(|ts| {
            ts.with_timezone(&chrono::Local)
                .format("%H:%M:%S")
                .to_string()
        })
        .unwrap_or_else(|| "??:??:??".to_owned())
}

/// Czech one-liner for an event kind (without the file/decision part).
fn event_kind_text(kind: AuditEventKind) -> &'static str {
    match kind {
        AuditEventKind::ExecScan => "kontrola souboru",
        AuditEventKind::WorkerLost => "ztracen skener",
        AuditEventKind::WorkerRestored => "skener obnoven",
        AuditEventKind::StateChange => "změna stavu ochrany",
        AuditEventKind::QueueOverflow => "přetečení fronty událostí",
        AuditEventKind::DaemonStart => "start služby",
        AuditEventKind::RetroDetection => "zpětný nález",
        AuditEventKind::RetroCleared => "zpětně odvolaný poplach",
        AuditEventKind::RetroPass => "zpětné přeskenování",
    }
}

/// Renders one audit event as a single line, e.g.
/// `14:02:11 · kontrola souboru /tmp/x (KNOWN_VARIANT)`.
pub fn format_event(event: &AuditEvent) -> String {
    let time = time_stamp(event.timestamp_ms);
    let kind = event_kind_text(event.kind);
    let mut line = format!("{time} · {kind}");
    if let Some(path) = &event.path {
        line.push(' ');
        line.push_str(path);
    } else if let Some(detail) = &event.detail {
        if !detail.is_empty() {
            line.push_str(" — ");
            line.push_str(detail);
        }
    }
    if let Some(decision) = &event.decision {
        line.push_str(&format!(" ({decision})"));
    }
    if event.cached {
        line.push_str(" · z mezipaměti");
    }
    line
}

/// True when an event must surface in the UI at all. Routine allows (with
/// or without cache) are deliberately **not** significant — the spec
/// forbids nagging on `ALLOW`; `UNKNOWN` is likewise not noise (§3).
pub fn is_significant(event: &AuditEvent) -> bool {
    match event.kind {
        AuditEventKind::WorkerLost
        | AuditEventKind::WorkerRestored
        | AuditEventKind::StateChange
        | AuditEventKind::QueueOverflow
        | AuditEventKind::DaemonStart
        | AuditEventKind::RetroDetection
        | AuditEventKind::RetroCleared => true,
        // Routine bookkeeping of the retro rescan; a stopped pass is
        // surfaced through its detail in `komainu-av events`.
        AuditEventKind::RetroPass => false,
        AuditEventKind::ExecScan => {
            let blocked = matches!(
                event.policy_action,
                Some(PolicyAction::Block | PolicyAction::Deny | PolicyAction::Review)
            );
            blocked || event.degraded
        }
    }
}

/// Picks the newest significant event (events arrive newest first) and
/// formats it for the shield view; `None` when there is nothing worth
/// showing.
pub fn latest_significant(events: &[AuditEvent]) -> Option<String> {
    events
        .iter()
        .find(|event| is_significant(event))
        .map(format_event)
}

/// Decides whether an in-window alert banner should surface (spec §3):
/// notifications only appear when a threat is blocked/held or when
/// protection is lost/degraded — never for ordinary `ALLOW` or `UNKNOWN`.
pub fn should_notify(
    prev_state: Option<ProtectionState>,
    next_state: ProtectionState,
    newest_event: Option<&AuditEvent>,
) -> Option<String> {
    if let Some(event) = newest_event {
        if matches!(
            event.policy_action,
            Some(PolicyAction::Block | PolicyAction::Deny | PolicyAction::Review)
        ) {
            return Some(format_event(event));
        }
    }
    let lost_protection = matches!(
        (prev_state, next_state),
        (
            Some(ProtectionState::Protected),
            ProtectionState::Attention | ProtectionState::Unprotected
        )
    );
    if lost_protection {
        return Some(match next_state {
            ProtectionState::Attention => {
                "Ochrana přešla do stavu Vyžaduje pozornost (degradace).".to_owned()
            }
            ProtectionState::Unprotected => "Ztráta ochrany: senzor nebo skener neběží.".to_owned(),
            ProtectionState::Protected => unreachable!(),
        });
    }
    None
}

/// Which shield variant the tray icon shows (issue #10): the icon must
/// reflect the daemon state at a glance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrayVariant {
    /// Daemon online and protection healthy — brand green with ✓.
    Protected,
    /// Daemon online but attention/unprotected — red with !.
    Troubled,
    /// Daemon offline — gray with ✕.
    Offline,
}

/// Maps the freshest status poll to a tray icon variant.
pub fn tray_variant(live: Option<&StatusResponse>) -> TrayVariant {
    match live {
        Some(status) if status.protection_state == ProtectionState::Protected => {
            TrayVariant::Protected
        }
        Some(_) => TrayVariant::Troubled,
        None => TrayVariant::Offline,
    }
}

/// Tooltip of the tray icon: daemon state plus the effective mode.
pub fn tray_tooltip(live: Option<&StatusResponse>) -> String {
    match live {
        Some(status) => format!(
            "Komainu AV — {} · režim {}",
            shield(status.protection_state).title,
            status.mode.as_str()
        ),
        None => "Komainu AV — offline (komainu-avd neběží)".to_owned(),
    }
}

/// One row of the System Check table (Cylance-style status view).
pub struct CheckRow {
    /// Component name (first column).
    pub component: String,
    /// Running/not-found style state (second column).
    pub state: String,
    /// Extra facts: version, socket, mode, epoch… (third column).
    pub detail: String,
    /// Drives the state color in the UI: green when healthy, red when not.
    pub ok: bool,
}

/// Builds the System Check table (issue #10): daemon, sensor, scanner
/// worker, model bundle and reference index, from the status poll.
pub fn system_check(live: Option<&StatusResponse>, socket: &Path) -> Vec<CheckRow> {
    let Some(status) = live else {
        return vec![CheckRow {
            component: "Služba komainu-avd".to_owned(),
            state: "Nedostupná".to_owned(),
            detail: format!("socket {}", socket.display()),
            ok: false,
        }];
    };
    vec![
        CheckRow {
            component: "Služba komainu-avd".to_owned(),
            state: format!("Běží (verze {})", status.version),
            detail: format!("{} · režim {}", socket.display(), status.mode.as_str()),
            ok: true,
        },
        CheckRow {
            component: "Senzor (eBPF)".to_owned(),
            state: if status.sensor_active {
                "Aktivní".to_owned()
            } else {
                "Neaktivní".to_owned()
            },
            detail: String::new(),
            ok: status.sensor_active,
        },
        CheckRow {
            component: "Skener (worker)".to_owned(),
            state: if status.worker_healthy {
                "Zdravý".to_owned()
            } else {
                "Nedostupný".to_owned()
            },
            detail: String::new(),
            ok: status.worker_healthy,
        },
        CheckRow {
            component: "Model bundle".to_owned(),
            state: shorten_digest(status.model_digest.as_str()),
            detail: format!("efektivní režim {}", status.mode.as_str()),
            ok: true,
        },
        CheckRow {
            component: "Referenční index".to_owned(),
            state: format!("Epocha {}", status.reference_epoch),
            detail: format!("epocha politiky {}", status.policy_epoch),
            ok: true,
        },
        CheckRow {
            component: "Mezipaměť verdiktů".to_owned(),
            state: format!("{}", status.cache_entries),
            detail: String::new(),
            ok: true,
        },
    ]
}

/// Shortens a `sha256:<hex>` digest for display: first 8 hex chars plus
/// an ellipsis, keeping the prefix.
fn shorten_digest(digest: &str) -> String {
    if digest.len() <= 16 {
        digest.to_owned()
    } else {
        format!("{}…", &digest[..16])
    }
}

#[cfg(test)]
mod tests {
    use komainu_av_core::{
        Decision, PolicyAction, ProtectionMode, ProtectionState, ReasonCode, SecurityProfile,
    };
    use komainu_av_proto::{AuditEvent, AuditEventKind, ModelDigest, StatusResponse};

    use super::*;

    fn status(state: ProtectionState, causes: &[DegradationCause]) -> StatusResponse {
        StatusResponse {
            schema_version: komainu_av_proto::SCHEMA_VERSION,
            protection_state: state,
            causes: causes.to_vec(),
            mode: ProtectionMode::Audit,
            profile: SecurityProfile::Balanced,
            sensor_active: state == ProtectionState::Protected,
            worker_healthy: state == ProtectionState::Protected,
            model_digest: ModelDigest::new(
                "sha256:0000000000000000000000000000000000000000000000000000000000000000",
            )
            .expect("valid digest"),
            reference_epoch: 7,
            policy_epoch: 1,
            cache_entries: 0,
            version: "test".to_owned(),
        }
    }

    fn event(kind: AuditEventKind, action: Option<PolicyAction>) -> AuditEvent {
        AuditEvent {
            schema_version: komainu_av_proto::SCHEMA_VERSION,
            event_id: "ev_000001".to_owned(),
            timestamp_ms: 1_760_000_000_000,
            kind,
            request_id: Some("scan-1".to_owned()),
            path: Some("/tmp/sample".to_owned()),
            decision: Some(Decision::KnownVariant),
            policy_action: action,
            protection_state: ProtectionState::Attention,
            reason_codes: Vec::new(),
            degraded: false,
            sha256: None,
            cached: false,
            detail: None,
            evidence: None,
        }
    }

    #[test]
    fn shield_green_only_for_protected() {
        assert_eq!(shield(ProtectionState::Protected), ShieldView::GREEN);
        assert_eq!(shield(ProtectionState::Attention), ShieldView::RED);
        assert_eq!(shield(ProtectionState::Unprotected), ShieldView::RED);
    }

    #[test]
    fn shield_view_carries_icon_text_and_color() {
        assert_eq!(ShieldView::GREEN.title, "Chráněno");
        assert_ne!(ShieldView::GREEN.icon, "");
        assert_eq!(ShieldView::GREEN.rgb, [0x16, 0xA3, 0x4A]);
        assert_eq!(ShieldView::RED.title, "Vyžaduje pozornost");
        assert_ne!(ShieldView::RED.icon, "");
        assert_eq!(ShieldView::RED.rgb, [0xDC, 0x26, 0x26]);
        // color-only signalling is impossible: kinds differ in title+icon
        assert_ne!(ShieldView::GREEN.title, ShieldView::RED.title);
        assert_ne!(ShieldView::GREEN.icon, ShieldView::RED.icon);
    }

    #[test]
    fn describe_distinguishes_attention_and_unprotected() {
        let attention = describe(&status(
            ProtectionState::Attention,
            &[DegradationCause::ThreatAwaitingReview],
        ));
        let unprotected = describe(&status(
            ProtectionState::Unprotected,
            &[DegradationCause::SensorInactive],
        ));
        assert!(attention.starts_with("Omezená ochrana:"));
        assert!(unprotected.starts_with("Počítač není chráněn:"));
        assert_ne!(attention, unprotected);
    }

    #[test]
    fn describe_lists_causes_in_daemon_order() {
        let causes = [
            DegradationCause::ThreatAwaitingReview,
            DegradationCause::RepeatedScanErrors,
        ];
        let text = describe(&status(ProtectionState::Attention, &causes));
        assert!(text.contains("Blokovaná hrozba"));
        assert!(text.contains("Opakované chyby"));
        assert!(text.find("Blokovaná").unwrap() < text.find("Opakované").unwrap());
    }

    #[test]
    fn describe_protected_is_calm() {
        let text = describe(&status(ProtectionState::Protected, &[]));
        assert!(text.starts_with("Ochrana běží"));
    }

    #[test]
    fn daemon_down_is_red_and_actionable() {
        let (view, text) = daemon_down();
        assert_eq!(view.kind, ShieldKind::Red);
        assert!(text.contains("komainu-avd"));
        assert!(text.contains("systemctl start komainu-avd"));
    }

    #[test]
    fn format_event_shows_time_kind_path_decision() {
        let line = format_event(&event(AuditEventKind::ExecScan, Some(PolicyAction::Block)));
        assert!(line.contains('\u{b7}'));
        assert!(line.contains("kontrola souboru"));
        assert!(line.contains("/tmp/sample"));
        assert!(line.contains("KNOWN_VARIANT"));
    }

    #[test]
    fn format_event_shows_detail_when_path_is_absent() {
        let mut state_ev = event(AuditEventKind::StateChange, None);
        state_ev.path = None;
        state_ev.decision = None;
        state_ev.detail = Some("worker restored".to_owned());
        let line = format_event(&state_ev);
        assert!(line.contains("změna stavu ochrany — worker restored"));
    }

    #[test]
    fn allow_scans_are_not_significant() {
        assert!(!is_significant(&event(
            AuditEventKind::ExecScan,
            Some(PolicyAction::Allow)
        )));
        assert!(!is_significant(&event(
            AuditEventKind::ExecScan,
            Some(PolicyAction::AllowAudit)
        )));
    }

    #[test]
    fn blocks_denies_reviews_and_degraded_are_significant() {
        assert!(is_significant(&event(
            AuditEventKind::ExecScan,
            Some(PolicyAction::Block)
        )));
        assert!(is_significant(&event(
            AuditEventKind::ExecScan,
            Some(PolicyAction::Deny)
        )));
        assert!(is_significant(&event(
            AuditEventKind::ExecScan,
            Some(PolicyAction::Review)
        )));
        let mut degraded = event(AuditEventKind::ExecScan, Some(PolicyAction::Allow));
        degraded.degraded = true;
        degraded.reason_codes = vec![ReasonCode::SnapshotInconsistent];
        assert!(is_significant(&degraded));
    }

    #[test]
    fn state_and_worker_events_are_significant() {
        assert!(is_significant(&event(AuditEventKind::WorkerLost, None)));
        assert!(is_significant(&event(AuditEventKind::StateChange, None)));
        assert!(is_significant(&event(AuditEventKind::QueueOverflow, None)));
    }

    #[test]
    fn latest_significant_skips_routine_allows() {
        let allow = event(AuditEventKind::ExecScan, Some(PolicyAction::Allow));
        let block = event(AuditEventKind::ExecScan, Some(PolicyAction::Block));
        let events = vec![allow.clone(), block.clone()];
        let latest = latest_significant(&events).expect("block must surface");
        assert!(latest.contains("/tmp/sample"));
        assert_eq!(latest, format_event(&block));
        assert!(latest_significant(&[allow]).is_none());
        assert!(latest_significant(&[]).is_none());
    }

    #[test]
    fn notifications_only_for_blocked_threats_or_lost_protection() {
        let mut unknown_allow = event(AuditEventKind::ExecScan, Some(PolicyAction::AllowAudit));
        unknown_allow.decision = Some(Decision::Unknown);
        assert!(should_notify(
            Some(ProtectionState::Protected),
            ProtectionState::Protected,
            Some(&unknown_allow)
        )
        .is_none());

        let block = event(AuditEventKind::ExecScan, Some(PolicyAction::Block));
        assert!(should_notify(
            Some(ProtectionState::Protected),
            ProtectionState::Attention,
            Some(&block)
        )
        .is_some());

        assert!(should_notify(
            Some(ProtectionState::Protected),
            ProtectionState::Unprotected,
            None
        )
        .is_some());
    }

    #[test]
    fn tray_variant_reflects_daemon_state() {
        assert_eq!(
            tray_variant(Some(&status(ProtectionState::Protected, &[]))),
            TrayVariant::Protected
        );
        assert_eq!(
            tray_variant(Some(&status(ProtectionState::Attention, &[]))),
            TrayVariant::Troubled
        );
        assert_eq!(
            tray_variant(Some(&status(
                ProtectionState::Unprotected,
                &[DegradationCause::RepeatedScanErrors]
            ))),
            TrayVariant::Troubled
        );
        assert_eq!(tray_variant(None), TrayVariant::Offline);
    }

    #[test]
    fn tray_tooltip_carries_state_and_mode() {
        let tooltip = tray_tooltip(Some(&status(ProtectionState::Protected, &[])));
        assert!(tooltip.contains("audit"), "tooltip: {tooltip}");
        assert!(tooltip.contains("Chráněno"), "tooltip: {tooltip}");
        let offline = tray_tooltip(None);
        assert!(offline.contains("komainu-avd"), "tooltip: {offline}");
    }

    #[test]
    fn system_check_lists_daemon_worker_model_and_epoch() {
        let rows = system_check(
            Some(&status(ProtectionState::Protected, &[])),
            Path::new("/run/komainu-av/komainu-avd.sock"),
        );
        let components: Vec<&str> = rows.iter().map(|row| row.component.as_str()).collect();
        assert!(components.contains(&"Služba komainu-avd"));
        assert!(components.contains(&"Skener (worker)"));
        assert!(components.contains(&"Model bundle"));
        assert!(components.contains(&"Referenční index"));
        let daemon = &rows[0];
        assert!(
            daemon.state.contains("test"),
            "verze ve stavu: {}",
            daemon.state
        );
        assert!(daemon.detail.contains("komainu-avd.sock"));
        assert!(daemon.detail.contains("audit"));
        let model = rows
            .iter()
            .find(|row| row.component == "Model bundle")
            .unwrap();
        assert!(model.state.starts_with("sha256:0000"));
        assert!(model.state.ends_with('…'));
        assert!(model.detail.contains("audit"));

        let offline = system_check(None, Path::new("/run/komainu-av/komainu-avd.sock"));
        assert_eq!(offline.len(), 1);
        assert_eq!(offline[0].component, "Služba komainu-avd");
        assert_eq!(offline[0].state, "Nedostupná");
        assert!(!offline[0].ok);
        assert!(offline[0].detail.contains("komainu-avd.sock"));

        let mut degraded = status(ProtectionState::Attention, &[]);
        degraded.sensor_active = false;
        degraded.worker_healthy = false;
        let rows = system_check(
            Some(&degraded),
            Path::new("/run/komainu-av/komainu-avd.sock"),
        );
        for row in &rows {
            match row.component.as_str() {
                "Senzor (eBPF)" | "Skener (worker)" => assert!(!row.ok, "{}", row.component),
                _ => assert!(row.ok, "{}", row.component),
            }
        }
    }
}
