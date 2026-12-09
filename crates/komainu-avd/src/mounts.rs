//! Which filesystems the sensor marks.
//!
//! A mount mark (`FAN_MARK_MOUNT`) on `/` only sees executions through that
//! one mount. Files on `/tmp`, `/dev/shm` or a separate `/home` or `/var`
//! live on other mounts and stay invisible. Inside a systemd unit with its
//! own mount namespace (`ProtectSystem=`, `PrivateTmp=`), even `/` is a
//! private copy of the host mount, so executions on the host never reach
//! the mark. A filesystem mark (`FAN_MARK_FILESYSTEM`) sits on the
//! superblock instead and sees every execution from that filesystem,
//! through any mount in any namespace.
//!
//! This module reads `/proc/self/mountinfo` and picks one reachable path
//! per filesystem (one per `major:minor` of the superblock). A path counts
//! as reachable when opening it lands on the listed mount (`mnt_id` in
//! `/proc/self/fdinfo`). A mount point covered by another mount (for
//! example `/home` under `ProtectHome=yes`) lands elsewhere and is reported
//! as not marked instead of silently marking the wrong filesystem. Device
//! numbers from `stat` are not used: btrfs subvolumes report their own
//! anonymous device there, different from the superblock in `mountinfo`.

use std::path::{Path, PathBuf};

/// One line of `/proc/self/mountinfo` (the fields the sensor needs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MountEntry {
    /// Mount identifier (first `mountinfo` field, `mnt_id` in fdinfo).
    pub mount_id: u64,
    /// Major device number of the filesystem.
    pub major: u32,
    /// Minor device number of the filesystem.
    pub minor: u32,
    /// Mount point in the daemon's mount namespace.
    pub mount_point: PathBuf,
    /// Filesystem type (`ext4`, `tmpfs`, ...).
    pub fs_type: String,
}

/// A filesystem chosen for a mark, reachable through `path`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkTarget {
    /// Path whose device matches the filesystem.
    pub path: PathBuf,
    /// Filesystem type.
    pub fs_type: String,
}

/// A filesystem the sensor could not mark, with the reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedFs {
    /// Mount point as listed in `mountinfo`.
    pub mount_point: PathBuf,
    /// Filesystem type.
    pub fs_type: String,
    /// Why no mark was placed.
    pub reason: String,
}

/// Kernel and virtual filesystems that hold no executable files.
const PSEUDO_FS: &[&str] = &[
    "autofs",
    "binfmt_misc",
    "bpf",
    "cgroup",
    "cgroup2",
    "configfs",
    "debugfs",
    "devpts",
    "efivarfs",
    "fusectl",
    "hugetlbfs",
    "mqueue",
    "nsfs",
    "proc",
    "pstore",
    "rpc_pipefs",
    "securityfs",
    "selinuxfs",
    "sysfs",
    "tracefs",
];

/// True for kernel and virtual filesystems the sensor never marks.
pub fn is_pseudo_fs(fs_type: &str) -> bool {
    PSEUDO_FS.contains(&fs_type)
}

/// Parses `/proc/self/mountinfo`; malformed lines are skipped.
///
/// Format (`proc(5)`): `id parent major:minor root mount_point options
/// [optional fields...] - fs_type source super_options`.
pub fn parse_mountinfo(text: &str) -> Vec<MountEntry> {
    text.lines().filter_map(parse_line).collect()
}

fn parse_line(line: &str) -> Option<MountEntry> {
    let fields: Vec<&str> = line.split(' ').collect();
    let mount_id = fields.first()?.parse().ok()?;
    let dev = fields.get(2)?;
    let (major, minor) = dev.split_once(':')?;
    let mount_point = fields.get(4)?;
    let separator = fields.iter().position(|f| *f == "-")?;
    if separator < 6 {
        return None;
    }
    let fs_type = fields.get(separator + 1)?;
    Some(MountEntry {
        mount_id,
        major: major.parse().ok()?,
        minor: minor.parse().ok()?,
        mount_point: PathBuf::from(unescape(mount_point)),
        fs_type: unescape(fs_type),
    })
}

/// Decodes the octal escapes the kernel uses for space, tab, newline and
/// backslash (`\040`, `\011`, `\012`, `\134`).
fn unescape(field: &str) -> String {
    let bytes = field.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            let octal = &bytes[i + 1..i + 4];
            if octal.iter().all(|b| (b'0'..=b'7').contains(b)) {
                let value = octal
                    .iter()
                    .fold(0u32, |acc, b| acc * 8 + u32::from(b - b'0'));
                if let Ok(value) = u8::try_from(value) {
                    out.push(value);
                    i += 4;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Mount identifier the path resolves to now, from `/proc/self/fdinfo`
/// (`mnt_id`, Linux 3.15+). `None` when the path cannot be opened.
pub fn mount_id_of(path: &Path) -> Option<u64> {
    use std::os::fd::AsRawFd;
    let file = std::fs::File::open(path).ok()?;
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", file.as_raw_fd())).ok()?;
    info.lines()
        .find_map(|line| line.strip_prefix("mnt_id:"))
        .and_then(|value| value.trim().parse().ok())
}

/// Picks one reachable path per filesystem, root first.
///
/// `mount_id_of` resolves a path to the mount it lands on now; a mount point
/// that lands on a different mount than its `mountinfo` entry is covered.
/// Filesystems without any reachable mount point end up in the skipped
/// list so `komainu-av doctor` can show the gap.
pub fn select_targets(
    entries: &[MountEntry],
    mount_id_of: impl Fn(&Path) -> Option<u64>,
) -> (Vec<MarkTarget>, Vec<SkippedFs>) {
    let mut ordered: Vec<&MountEntry> = entries
        .iter()
        .filter(|e| !is_pseudo_fs(&e.fs_type))
        .collect();
    // Root first: the daemon refuses to start without it.
    ordered.sort_by_key(|e| e.mount_point != Path::new("/"));

    let mut chosen: Vec<(u32, u32)> = Vec::new();
    let mut targets = Vec::new();
    let mut unreachable: Vec<&MountEntry> = Vec::new();
    for entry in ordered {
        let dev = (entry.major, entry.minor);
        if chosen.contains(&dev) {
            continue;
        }
        if mount_id_of(&entry.mount_point) == Some(entry.mount_id) {
            chosen.push(dev);
            targets.push(MarkTarget {
                path: entry.mount_point.clone(),
                fs_type: entry.fs_type.clone(),
            });
        } else {
            unreachable.push(entry);
        }
    }

    let mut skipped: Vec<SkippedFs> = Vec::new();
    for entry in unreachable {
        let dev = (entry.major, entry.minor);
        if chosen.contains(&dev) || skipped.iter().any(|s| s.mount_point == entry.mount_point) {
            continue;
        }
        skipped.push(SkippedFs {
            mount_point: entry.mount_point.clone(),
            fs_type: entry.fs_type.clone(),
            reason: "mount point covered by another mount or not reachable".to_owned(),
        });
    }
    (targets, skipped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const SAMPLE: &str = "\
22 1 0:21 / /proc rw,nosuid,nodev,noexec,relatime shared:5 - proc proc rw
23 1 0:22 / /sys rw,nosuid,nodev,noexec,relatime shared:6 - sysfs sysfs rw
1 0 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw
25 1 0:23 / /dev rw,nosuid shared:2 - devtmpfs devtmpfs rw,size=4096k
26 25 0:24 / /dev/shm rw,nosuid,nodev shared:3 - tmpfs tmpfs rw
27 1 0:25 / /tmp rw,nosuid,nodev shared:7 master:3 - tmpfs tmpfs rw
28 1 259:3 / /home rw,relatime shared:8 - xfs /dev/nvme0n1p3 rw
29 28 259:3 /user/shared /mnt/with\\040space rw,relatime - xfs /dev/nvme0n1p3 rw
30 1 0:26 / /run/user/1000/doc rw - fuse.portal portal rw
31 1 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw
";

    /// Path -> mount id it lands on (absent = unreachable).
    fn lands(pairs: &[(&str, u64)]) -> HashMap<PathBuf, u64> {
        pairs
            .iter()
            .map(|(p, id)| (PathBuf::from(p), *id))
            .collect()
    }

    #[test]
    fn parses_fields_and_escapes() {
        let entries = parse_mountinfo(SAMPLE);
        assert_eq!(entries.len(), 10);
        let root = &entries[2];
        assert_eq!((root.mount_id, root.major, root.minor), (1, 259, 2));
        assert_eq!(root.mount_point, PathBuf::from("/"));
        assert_eq!(root.fs_type, "ext4");
        assert_eq!(entries[5].fs_type, "tmpfs", "optional fields skipped");
        assert_eq!(entries[7].mount_point, PathBuf::from("/mnt/with space"));
        assert_eq!(entries[8].fs_type, "fuse.portal");
    }

    #[test]
    fn malformed_lines_are_skipped() {
        let text = "garbage\n1 0 x:y / / rw - ext4 a rw\n1 0 8:1 / / rw - ext4 /dev/sda1 rw\n";
        let entries = parse_mountinfo(text);
        assert_eq!(entries.len(), 1);
        assert_eq!((entries[0].major, entries[0].minor), (8, 1));
    }

    #[test]
    fn one_target_per_filesystem_root_first_pseudo_excluded() {
        let entries = parse_mountinfo(SAMPLE);
        let dev = lands(&[
            ("/", 1),
            ("/dev", 25),
            ("/dev/shm", 26),
            ("/tmp", 27),
            ("/home", 28),
            ("/mnt/with space", 29),
            ("/run/user/1000/doc", 30),
        ]);
        let (targets, skipped) = select_targets(&entries, |p| dev.get(p).copied());
        let paths: Vec<&str> = targets.iter().map(|t| t.path.to_str().unwrap()).collect();
        assert_eq!(
            paths,
            [
                "/",
                "/dev",
                "/dev/shm",
                "/tmp",
                "/home",
                "/run/user/1000/doc"
            ]
        );
        assert!(skipped.is_empty(), "{skipped:?}");
    }

    #[test]
    fn covered_mount_point_is_reported_not_marked() {
        // ProtectHome=yes: /home resolves to an empty tmpfs on top, the
        // bind mount of the same xfs elsewhere stays reachable.
        let entries = parse_mountinfo(SAMPLE);
        let dev = lands(&[("/", 1), ("/home", 99), ("/mnt/with space", 29)]);
        let (targets, skipped) = select_targets(&entries, |p| dev.get(p).copied());
        assert!(targets
            .iter()
            .any(|t| t.path == Path::new("/mnt/with space")));
        assert!(skipped.iter().all(|s| s.mount_point != Path::new("/home")));

        // Without the bind mount the xfs filesystem is a visible gap.
        let no_bind: Vec<MountEntry> = entries
            .into_iter()
            .filter(|e| e.mount_point != Path::new("/mnt/with space"))
            .collect();
        let (_, skipped) = select_targets(&no_bind, |p| dev.get(p).copied());
        assert!(skipped.iter().any(|s| s.mount_point == Path::new("/home")));
    }

    #[test]
    fn live_mountinfo_yields_root_target() {
        // Runs unprivileged (also on btrfs, where stat devices differ from
        // mountinfo): the live system must yield a reachable root target.
        let text = std::fs::read_to_string("/proc/self/mountinfo").expect("mountinfo");
        let (targets, _) = select_targets(&parse_mountinfo(&text), mount_id_of);
        assert_eq!(
            targets.first().map(|t| t.path.as_path()),
            Some(Path::new("/"))
        );
    }
}
