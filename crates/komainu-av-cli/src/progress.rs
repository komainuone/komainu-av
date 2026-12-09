//! Terminal UI helpers for `komainu-av scan`: ASCII banner, throttled live
//! progress bar on `stderr`, and aligned Unicode/ASCII summary card.
//!
//! Zero external dependencies: uses `std::io::IsTerminal` and respects
//! `NO_COLOR`. Machine-readable outputs (`--json`) and non-interactive pipes
//! stay completely clean unless `--progress` is explicitly requested.

use std::fmt;
use std::io::{IsTerminal, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use komainu_av_core::Decision;

/// Controls whether `komainu-av scan` renders the banner, live progress bar and
/// boxed summary card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProgressMode {
    /// Automatically enable on interactive terminals (`stderr.is_terminal()`).
    #[default]
    Auto,
    /// Force banner, progress milestones and boxed summary even without a TTY.
    Always,
    /// Suppress banner, progress and boxed summary even on a TTY.
    Never,
}

impl ProgressMode {
    /// True when the rich progress UI on `stderr` should be enabled.
    pub fn show_progress(self) -> bool {
        match self {
            Self::Auto => std::io::stderr().is_terminal(),
            Self::Always => true,
            Self::Never => false,
        }
    }

    /// True when the boxed summary card should be rendered to text output.
    pub fn show_summary_box(self, json: bool) -> bool {
        if json {
            return false;
        }
        match self {
            Self::Auto => std::io::stdout().is_terminal() || std::io::stderr().is_terminal(),
            Self::Always => true,
            Self::Never => false,
        }
    }
}

/// ANSI styling palette (disabled cleanly when `enabled == false`).
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    enabled: bool,
}

impl Palette {
    /// Detects ANSI color support for `stderr`, honoring `NO_COLOR`.
    pub fn for_stderr() -> Self {
        Self {
            enabled: std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        }
    }

    /// Detects ANSI color support for `stdout`, honoring `NO_COLOR`.
    pub fn for_stdout() -> Self {
        Self {
            enabled: std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        }
    }

    /// Explicit plain (uncolored) palette for deterministic rendering / tests.
    pub const fn plain() -> Self {
        Self { enabled: false }
    }

    fn wrap(self, code: &str, text: &str) -> String {
        if self.enabled {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    fn cyan_bold(self, s: &str) -> String {
        self.wrap("1;36", s)
    }

    fn dim(self, s: &str) -> String {
        self.wrap("2", s)
    }

    fn bold(self, s: &str) -> String {
        self.wrap("1", s)
    }

    fn green_bold(self, s: &str) -> String {
        self.wrap("1;32", s)
    }

    fn yellow_bold(self, s: &str) -> String {
        self.wrap("1;33", s)
    }

    fn red_bold(self, s: &str) -> String {
        self.wrap("1;31", s)
    }

    fn green(self, s: &str) -> String {
        self.wrap("32", s)
    }

    fn yellow(self, s: &str) -> String {
        self.wrap("33", s)
    }

    fn red(self, s: &str) -> String {
        self.wrap("31", s)
    }

    fn cyan(self, s: &str) -> String {
        self.wrap("36", s)
    }
}

/// Prints the compact Komainu AV ASCII banner to `stderr`.
pub fn print_banner(target: &Path, workers: usize, all_files: bool, palette: Palette) {
    let ver = env!("CARGO_PKG_VERSION");
    let target_str = truncate_middle(&target.display().to_string(), 40);
    let scope_str = if all_files {
        "scope:  all regular files (--all-files)"
    } else {
        "scope:  executables & ELF (--all-files for all)"
    };
    let art = [
        (
            "   _  __                                     ",
            format!("Komainu AV v{ver} · komainu.one"),
        ),
        (
            "  | |/ /___  _ __ ___   __ _(_)_ __  _   _   ",
            format!("target: {target_str}"),
        ),
        (
            "  | ' // _ \\| '_ ` _ \\ / _` | | '_ \\| | | |  ",
            format!("engine: parallel ({workers} threads)"),
        ),
        (
            "  | . \\ (_) | | | | | | (_| | | | | | |_| |  ",
            scope_str.to_owned(),
        ),
        (
            "  |_|\\_\\___/|_| |_| |_|\\__,_|_|_| |_|\\__,_|  ",
            "detect: ssdeep-only".to_owned(),
        ),
    ];
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err);
    for (left, right) in art {
        if right.is_empty() {
            let _ = writeln!(err, "{}", palette.cyan_bold(left.trim_end()));
        } else {
            let _ = writeln!(err, "{}{}", palette.cyan_bold(left), palette.dim(&right));
        }
    }
}

/// Prints a single-line phase update to `stderr`.
pub fn print_phase_start(step: u8, total: u8, message: &str, palette: Palette) {
    let mut err = std::io::stderr().lock();
    let tag = palette.cyan(&format!("[{step}/{total}]"));
    if std::io::stderr().is_terminal() {
        let _ = write!(err, "\r\x1b[2K  {tag} {message}");
        let _ = err.flush();
    } else {
        let _ = writeln!(err, "  {tag} {message}");
    }
}

/// Completes a phase line on `stderr` with a checkmark.
pub fn print_phase_done(step: u8, total: u8, message: &str, palette: Palette) {
    let mut err = std::io::stderr().lock();
    let check = palette.green_bold("✓");
    let tag = palette.dim(&format!("[{step}/{total}]"));
    if std::io::stderr().is_terminal() {
        let _ = writeln!(err, "\r\x1b[2K  {check} {tag} {message}");
    } else {
        let _ = writeln!(err, "  {check} {tag} {message}");
    }
}

/// Lock-free progress counters shared between parallel scan worker threads and
/// the throttled progress renderer thread.
pub struct ScanProgress {
    total_files: usize,
    total_bytes: u64,
    done_files: AtomicUsize,
    done_bytes: AtomicU64,
    alerts: AtomicUsize,
    errors: AtomicUsize,
    finished: AtomicBool,
    current_path: Mutex<String>,
    started: Instant,
}

impl ScanProgress {
    /// Creates a new progress tracker for `total_files` totaling `total_bytes`.
    pub fn new(total_files: usize, total_bytes: u64) -> Self {
        Self {
            total_files,
            total_bytes,
            done_files: AtomicUsize::new(0),
            done_bytes: AtomicU64::new(0),
            alerts: AtomicUsize::new(0),
            errors: AtomicUsize::new(0),
            finished: AtomicBool::new(false),
            current_path: Mutex::new(String::new()),
            started: Instant::now(),
        }
    }

    /// Records one completed file without ever blocking a scan worker on UI I/O.
    pub fn record_file(&self, bytes: u64, decision: Option<Decision>, path: &Path) {
        self.done_files.fetch_add(1, Ordering::Relaxed);
        self.done_bytes.fetch_add(bytes, Ordering::Relaxed);
        if let Some(d) = decision {
            if matches!(d, Decision::KnownVariant | Decision::DirectSuspicious) {
                self.alerts.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut slot) = self.current_path.try_lock() {
            *slot = path.display().to_string();
        }
    }

    /// Signals the progress renderer loop to print the final 100% line and exit.
    pub fn mark_finished(&self) {
        self.finished.store(true, Ordering::Release);
    }

    /// Runs the throttled rendering loop on `stderr` until [`Self::mark_finished`].
    pub fn render_loop(&self, palette: Palette) {
        const SPINNER: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
        let is_tty = std::io::stderr().is_terminal();
        let mut tick = 0usize;
        let mut last_milestone = 0usize;

        while !self.finished.load(Ordering::Acquire) {
            if is_tty {
                let line = self.format_bar(SPINNER[tick % SPINNER.len()], true, palette);
                let mut err = std::io::stderr().lock();
                let _ = write!(err, "\r\x1b[2K{line}");
                let _ = err.flush();
                tick = tick.wrapping_add(1);
            } else {
                // Non-TTY forced `--progress`: emit clean milestone lines (25/50/75%).
                let done = self.done_files.load(Ordering::Relaxed);
                let pct = (done * 100).checked_div(self.total_files).unwrap_or(100);
                let milestone = (pct / 25) * 25;
                if (25..100).contains(&milestone) && milestone > last_milestone {
                    last_milestone = milestone;
                    let line = self.format_bar('*', false, palette);
                    let mut err = std::io::stderr().lock();
                    let _ = writeln!(err, "{line}");
                }
            }
            std::thread::sleep(Duration::from_millis(65));
        }

        let final_line = self.format_bar('✓', false, palette);
        let mut err = std::io::stderr().lock();
        if is_tty {
            let _ = writeln!(err, "\r\x1b[2K{final_line}");
        } else {
            let _ = writeln!(err, "{final_line}");
        }
    }

    fn format_bar(&self, symbol: char, show_path: bool, palette: Palette) -> String {
        let done = self.done_files.load(Ordering::Relaxed);
        let total = self.total_files.max(1);
        let bytes = self.done_bytes.load(Ordering::Relaxed);
        let alerts = self.alerts.load(Ordering::Relaxed);
        let elapsed = self.started.elapsed().as_secs_f64();
        let ratio = (done as f64 / total as f64).clamp(0.0, 1.0);
        let pct = ratio * 100.0;
        let bar = render_bar(ratio, 22);
        let rate = if elapsed > 0.01 {
            done as f64 / elapsed
        } else {
            0.0
        };
        let mib_s = if elapsed > 0.01 {
            (bytes as f64 / (1024.0 * 1024.0)) / elapsed
        } else {
            0.0
        };
        let time_col = if show_path && done > 0 && done < total && rate > 0.1 {
            let eta_secs = ((total - done) as f64 / rate).ceil() as u64;
            format!("ETA {}", format_hms(eta_secs))
        } else {
            format_duration(self.started.elapsed())
        };
        let sym_str = symbol.to_string();
        let sym_colored = if symbol == '✓' {
            palette.green_bold(&sym_str)
        } else {
            palette.cyan_bold(&sym_str)
        };
        let bar_colored = if alerts > 0 {
            palette.red(&bar)
        } else if symbol == '✓' {
            palette.green(&bar)
        } else {
            palette.cyan(&bar)
        };
        let alert_label = format!("alerts:{alerts}");
        let alert_colored = if alerts > 0 {
            palette.red_bold(&alert_label)
        } else {
            palette.dim(&alert_label)
        };
        let bytes_hint = if self.total_bytes > 0 && show_path {
            format!(" ({:.1} MiB/s)", mib_s)
        } else if bytes > 0 {
            format!(" ({}, {:.1} MiB/s)", format_bytes(bytes), mib_s)
        } else {
            String::new()
        };
        let path_tail = if show_path {
            self.current_path
                .try_lock()
                .ok()
                .filter(|p| !p.is_empty())
                .map(|p| format!("  {}", palette.dim(&truncate_middle(&p, 28))))
                .unwrap_or_default()
        } else {
            String::new()
        };
        format!(
            "  {sym_colored} [{bar_colored}] {pct:5.1}% | {done}/{total} | {rate:.0}/s{bytes_hint} | {time_col} | {alert_colored}{path_tail}"
        )
    }
}

/// Complete statistics needed to render the final boxed scan summary card.
#[derive(Debug, Clone)]
pub struct ScanSummary<'a> {
    /// Target directory or file path.
    pub target: &'a Path,
    /// Total regular files scanned successfully.
    pub scanned: usize,
    /// Total bytes read across scanned files.
    pub bytes_scanned: u64,
    /// Count of alarm verdicts (`KNOWN_VARIANT` + `DIRECT_SUSPICIOUS`).
    pub alerts: usize,
    /// Count of `KNOWN_VARIANT` verdicts.
    pub known_variants: usize,
    /// Count of `DIRECT_SUSPICIOUS` verdicts.
    pub direct_suspicious: usize,
    /// Count of `BENIGN_SIMILAR` verdicts.
    pub benign: usize,
    /// Count of `UNKNOWN` + `ABSTAIN` verdicts.
    pub inconclusive: usize,
    /// Count of paths skipped due to I/O errors (`--continue-on-error`).
    pub skipped_errors: usize,
    /// Count of files skipped due to `--max-file-bytes`.
    pub skipped_oversized: usize,
    /// Count of non-executable / non-ELF regular files skipped by default.
    pub skipped_non_exec: usize,
    /// Active reference store epoch.
    pub reference_epoch: u64,
    /// Short model/view identifier (e.g. first 12 hex characters).
    pub model_short: String,
    /// Number of parallel worker threads used.
    pub workers: usize,
    /// Wall time spent discovering files.
    pub walk_duration: Duration,
    /// Wall time spent loading the reference index and model.
    pub index_duration: Duration,
    /// Wall time spent hashing and classifying files.
    pub scan_duration: Duration,
    /// Optional path to the detailed JSONL scan log written via `--log-file`.
    pub log_file: Option<&'a Path>,
}

/// Renders an aligned 74-column Unicode box summary with a mini ASCII bar
/// chart of verdicts, throughput metrics and overall status badge.
pub fn render_summary_box<W: fmt::Write>(
    out: &mut W,
    summary: &ScanSummary<'_>,
    palette: Palette,
) -> fmt::Result {
    const INNER: usize = 74;
    let total_dur = summary.walk_duration + summary.index_duration + summary.scan_duration;
    let scan_secs = summary.scan_duration.as_secs_f64();
    let total_secs = total_dur.as_secs_f64();
    let files_per_s = if total_secs > 0.001 {
        summary.scanned as f64 / total_secs
    } else {
        0.0
    };
    let mib_per_s = if scan_secs > 0.001 {
        (summary.bytes_scanned as f64 / (1024.0 * 1024.0)) / scan_secs
    } else {
        0.0
    };

    let (status_plain, status_styled) = if summary.alerts > 0 {
        let s = format!("ALERT ({})", summary.alerts);
        let styled = palette.red_bold(&s);
        (s, styled)
    } else if summary.skipped_errors > 0 {
        let s = "DEGRADED".to_owned();
        let styled = palette.yellow_bold(&s);
        (s, styled)
    } else if summary.inconclusive > 0 {
        let s = "NO ALERTS".to_owned();
        let styled = palette.cyan_bold(&s);
        (s, styled)
    } else {
        let s = "CLEAN".to_owned();
        let styled = palette.green_bold(&s);
        (s, styled)
    };

    let top = format!("┌{}┐", "─".repeat(INNER));
    let mid = format!("├{}┤", "─".repeat(INNER));
    let bot = format!("└{}┘", "─".repeat(INNER));

    writeln!(out, "{}", palette.dim(&top))?;

    // Header line: title left, status badge right.
    let title = "KOMAINU AV SCAN SUMMARY";
    let status_prefix = "STATUS: ";
    let gap = INNER.saturating_sub(2 + title.len() + status_prefix.len() + status_plain.len() + 2);
    writeln!(
        out,
        "{}  {}{}{}{}  {}",
        palette.dim("│"),
        palette.bold(title),
        " ".repeat(gap),
        palette.dim(status_prefix),
        status_styled,
        palette.dim("│")
    )?;

    writeln!(out, "{}", palette.dim(&mid))?;

    let target_val = truncate_middle(&summary.target.display().to_string(), INNER - 18);
    write_kv_row(out, INNER, "Target", &target_val, palette)?;

    let timing_val = format!(
        "{} (index {}, scan {}) · {} thr",
        format_duration(total_dur),
        format_duration(summary.index_duration),
        format_duration(summary.scan_duration),
        summary.workers
    );
    write_kv_row(out, INNER, "Duration", &timing_val, palette)?;

    let throughput_val = format!(
        "{} files ({}) · {}/s · {:.1} MiB/s",
        format_count(summary.scanned),
        format_bytes(summary.bytes_scanned),
        format_count(files_per_s.round() as usize),
        mib_per_s
    );
    write_kv_row(out, INNER, "Throughput", &throughput_val, palette)?;

    let store_val = format!(
        "epoch {} · model {}",
        summary.reference_epoch, summary.model_short
    );
    write_kv_row(out, INNER, "Reference", &store_val, palette)?;

    writeln!(out, "{}", palette.dim(&mid))?;

    // Verdict bar chart rows.
    let denom = summary.scanned.max(1) as f64;
    let alert_extra = if summary.alerts > 0 {
        format!(
            " ({}v/{}s)",
            summary.known_variants, summary.direct_suspicious
        )
    } else {
        String::new()
    };
    write_bar_row(
        out,
        INNER,
        "Alerts",
        summary.alerts,
        summary.alerts as f64 / denom,
        &alert_extra,
        if summary.alerts > 0 {
            BarTone::Red
        } else {
            BarTone::Dim
        },
        palette,
    )?;
    write_bar_row(
        out,
        INNER,
        "Benign",
        summary.benign,
        summary.benign as f64 / denom,
        "",
        BarTone::Green,
        palette,
    )?;
    write_bar_row(
        out,
        INNER,
        "Inconclusive",
        summary.inconclusive,
        summary.inconclusive as f64 / denom,
        "",
        BarTone::Yellow,
        palette,
    )?;

    let skipped_val = if summary.skipped_non_exec > 0 {
        format!(
            "{} non-exec · {} errors · {} oversized",
            format_count(summary.skipped_non_exec),
            format_count(summary.skipped_errors),
            format_count(summary.skipped_oversized)
        )
    } else {
        format!(
            "{} errors · {} oversized",
            format_count(summary.skipped_errors),
            format_count(summary.skipped_oversized)
        )
    };
    write_kv_row(out, INNER, "Skipped", &skipped_val, palette)?;

    if let Some(log_path) = summary.log_file {
        let log_val = truncate_middle(&log_path.display().to_string(), INNER - 17);
        write_kv_row(out, INNER, "Log file", &log_val, palette)?;
    }

    writeln!(out, "{}", palette.dim(&bot))?;
    Ok(())
}

#[derive(Clone, Copy)]
enum BarTone {
    Red,
    Green,
    Yellow,
    Dim,
}

fn write_kv_row<W: fmt::Write>(
    out: &mut W,
    inner: usize,
    label: &str,
    value: &str,
    palette: Palette,
) -> fmt::Result {
    let label_col = format!("{label:<12}");
    let val_clipped = truncate_end(value, inner.saturating_sub(17));
    let used = 2 + label_col.chars().count() + 2 + val_clipped.chars().count();
    let pad = inner.saturating_sub(used);
    writeln!(
        out,
        "{}  {}  {}{}{}",
        palette.dim("│"),
        palette.dim(&label_col),
        val_clipped,
        " ".repeat(pad),
        palette.dim("│")
    )
}

#[allow(clippy::too_many_arguments)]
fn write_bar_row<W: fmt::Write>(
    out: &mut W,
    inner: usize,
    label: &str,
    count: usize,
    ratio: f64,
    extra: &str,
    tone: BarTone,
    palette: Palette,
) -> fmt::Result {
    let label_col = format!("{label:<12}");
    let count_col = format!("{:>9}", format_count(count));
    let pct_col = format!("({:5.1}%)", (ratio * 100.0).clamp(0.0, 100.0));
    let bar_plain = render_bar(ratio, 22);
    let bar_styled = match tone {
        BarTone::Red => palette.red_bold(&bar_plain),
        BarTone::Green => palette.green(&bar_plain),
        BarTone::Yellow => palette.yellow(&bar_plain),
        BarTone::Dim => palette.dim(&bar_plain),
    };
    let count_styled = match tone {
        BarTone::Red => palette.red_bold(&count_col),
        BarTone::Green => palette.green(&count_col),
        BarTone::Yellow => palette.yellow(&count_col),
        BarTone::Dim => palette.dim(&count_col),
    };
    let used_base = 2
        + label_col.chars().count()
        + 1
        + count_col.chars().count()
        + 2
        + pct_col.chars().count()
        + 2
        + 1
        + bar_plain.chars().count()
        + 1;
    let extra_clipped = truncate_end(extra, inner.saturating_sub(used_base + 1));
    let pad = inner.saturating_sub(used_base + extra_clipped.chars().count());
    writeln!(
        out,
        "{}  {} {}  {}  [{}]{}{}{}",
        palette.dim("│"),
        palette.dim(&label_col),
        count_styled,
        palette.dim(&pct_col),
        bar_styled,
        extra_clipped,
        " ".repeat(pad),
        palette.dim("│")
    )
}

/// Builds a Unicode block bar of exact character width `width`.
pub fn render_bar(ratio: f64, width: usize) -> String {
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = ((clamped * width as f64).round() as usize).min(width);
    let empty = width.saturating_sub(filled);
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

/// Formats an integer with narrow ASCII space thousands separators (`1 801`).
pub fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 && (s.len() - idx).is_multiple_of(3) {
            out.push(' ');
        }
        out.push(ch);
    }
    out
}

/// Formats a byte count into human-readable IEC units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a duration concisely (`142ms`, `2.94s`, `01m 14s`).
pub fn format_duration(d: Duration) -> String {
    let secs = d.as_secs_f64();
    if secs < 1.0 {
        format!("{}ms", d.as_millis())
    } else if secs < 60.0 {
        format!("{secs:.2}s")
    } else {
        let total = d.as_secs();
        let mins = total / 60;
        let rem = total % 60;
        format!("{mins:02}m {rem:02}s")
    }
}

fn format_hms(secs: u64) -> String {
    if secs >= 3600 {
        format!(
            "{:02}:{:02}:{:02}",
            secs / 3600,
            (secs % 3600) / 60,
            secs % 60
        )
    } else {
        format!("{:02}:{:02}", secs / 60, secs % 60)
    }
}

/// Truncates long paths in the middle (`.../tail`) to at most `max_chars`
/// Unicode scalar values.
pub fn truncate_middle(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_owned();
    }
    if max_chars <= 3 {
        return ".".repeat(max_chars);
    }
    let tail_len = max_chars - 3;
    let tail: String = chars[chars.len() - tail_len..].iter().collect();
    format!("...{tail}")
}

fn truncate_end(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_owned();
    }
    if max_chars <= 1 {
        return chars.into_iter().take(max_chars).collect();
    }
    let head: String = chars[..max_chars - 1].iter().collect();
    format!("{head}…")
}

/// Shortens a `sha256:...` digest to its first 12 hex characters for compact display.
pub fn short_digest(digest: &str) -> String {
    let raw = digest.strip_prefix("sha256:").unwrap_or(digest);
    raw.chars().take(12).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_box_lines_have_exact_equal_width() {
        let summary = ScanSummary {
            target: Path::new("/usr/bin"),
            scanned: 1801,
            bytes_scanned: 432_640_000,
            alerts: 2,
            known_variants: 1,
            direct_suspicious: 1,
            benign: 1478,
            inconclusive: 321,
            skipped_errors: 0,
            skipped_oversized: 3,
            skipped_non_exec: 199_008,
            reference_epoch: 21,
            model_short: "bc534102a305".to_owned(),
            workers: 16,
            walk_duration: Duration::from_millis(45),
            index_duration: Duration::from_millis(1320),
            scan_duration: Duration::from_millis(1620),
            log_file: Some(Path::new("/tmp/sylence-scan.jsonl")),
        };
        let mut rendered = String::new();
        render_summary_box(&mut rendered, &summary, Palette::plain()).expect("render");
        let lines: Vec<&str> = rendered.lines().collect();
        assert!(lines.len() >= 10, "expected full card:\n{rendered}");
        let expected_width = lines[0].chars().count();
        assert_eq!(expected_width, 76);
        for (idx, line) in lines.iter().enumerate() {
            assert_eq!(
                line.chars().count(),
                expected_width,
                "misaligned line {idx}: {line:?}\nfull card:\n{rendered}"
            );
        }
        assert!(rendered.contains("ALERT (2)"));
        assert!(rendered.contains("1 801 files"));
        assert!(rendered.contains("MiB/s"));
        assert!(rendered.contains("epoch 21"));
    }

    #[test]
    fn helpers_format_counts_bytes_and_bars() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(1801), "1 801");
        assert_eq!(format_count(1_234_567), "1 234 567");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KiB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5.0 MiB");
        assert_eq!(render_bar(0.5, 10), "█████░░░░░");
        assert_eq!(
            truncate_middle("/a/very/long/path/bin/tool", 12),
            ".../bin/tool"
        );
        assert_eq!(short_digest("sha256:abcdef0123456789"), "abcdef012345");
    }
}
