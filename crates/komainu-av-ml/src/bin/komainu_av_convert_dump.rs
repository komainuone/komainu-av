//! Converts a LightGBM tree dump into the SYLM v2 payload format.
//!
//! The dump is the `dump_model()` JSON of the Phase 7 Layer B model (314
//! trees for the unified variant). The conversion is a build-time step; the
//! resulting payload is the artefact the production evaluator reads.
//!
//! ```sh
//! cargo run --release -p komainu-av-ml --bin komainu_av_convert_dump -- \
//!   <dump.json> <idf_dir> <corpus> <out.bin> <platt_a> <platt_b>
//! ```
//!
//! The payload written here carries the Layer B trees, the Platt
//! calibration and the IDF tables. Layer C coefficients are not part of
//! this converter; they stay in the bundle exporter
//! (`training/export/export_model.py`), which owns the complete bundle.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::Value;

use komainu_av_ml::TreeNode;

/// Node layout of one tree in the payload (see `bundle_v2`).
struct NodeWriter {
    nodes: Vec<TreeNode>,
}

impl NodeWriter {
    fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    fn push_leaf(&mut self, value: f64) -> u16 {
        self.nodes.push(TreeNode {
            kind: 0,
            feature: 0,
            threshold: f64::NAN,
            left: 0xFFFF,
            right: 0xFFFF,
            leaf_value: value,
        });
        (self.nodes.len() - 1) as u16
    }

    fn push_split(&mut self, feature: u16, threshold: f64, left: u16, right: u16) -> u16 {
        self.nodes.push(TreeNode {
            kind: 1,
            feature,
            threshold,
            left,
            right,
            leaf_value: f64::NAN,
        });
        (self.nodes.len() - 1) as u16
    }
}

/// Converts one `tree_structure` node into the payload node list.
///
/// The payload stores the tree root at index 0, so the conversion reserves
/// index 0 for the root and fills the children afterwards.
fn convert(node: &Value, writer: &mut NodeWriter) -> u16 {
    if let Some(leaf) = node.get("leaf_value").and_then(Value::as_f64) {
        return writer.push_leaf(leaf);
    }
    let feature = node
        .get("split_feature")
        .and_then(Value::as_u64)
        .expect("split node carries a feature") as u16;
    let threshold = node
        .get("threshold")
        .and_then(Value::as_f64)
        .expect("split node carries a threshold");
    let left_node = node
        .get("left_child")
        .expect("split node carries a left child");
    let right_node = node
        .get("right_child")
        .expect("split node carries a right child");
    let left = convert(left_node, writer);
    let right = convert(right_node, writer);
    writer.push_split(feature, threshold, left, right)
}

/// Converts one tree, placing its root at index 0.
///
/// The children are converted first into a temporary list; the root is then
/// written at index 0 and the whole list is re-indexed in one pass, so
/// every child pointer stays correct.
fn convert_tree(structure: &Value) -> Vec<TreeNode> {
    let mut writer = NodeWriter::new();
    let root = convert(structure, &mut writer);
    let root_node = writer.nodes[root as usize];

    // Old index → new index: the root becomes 0, every other node keeps
    // its relative order after it.
    let mut mapping: Vec<u16> = vec![0; writer.nodes.len()];
    mapping[root as usize] = 0;
    let mut next = 1u16;
    for (index, _) in writer.nodes.iter().enumerate() {
        if index != root as usize {
            mapping[index] = next;
            next += 1;
        }
    }

    let mut nodes: Vec<TreeNode> = Vec::with_capacity(writer.nodes.len());
    nodes.push(root_node);
    for (index, node) in writer.nodes.iter().enumerate() {
        if index == root as usize {
            continue;
        }
        let mut moved = *node;
        if moved.kind == 1 {
            moved.left = mapping[usize::from(moved.left)];
            moved.right = mapping[usize::from(moved.right)];
        }
        nodes.push(moved);
    }
    let mut root_node = nodes[0];
    if root_node.kind == 1 {
        root_node.left = mapping[usize::from(root_node.left)];
        root_node.right = mapping[usize::from(root_node.right)];
    }
    nodes[0] = root_node;
    nodes
}

/// Reads the IDF tables of one corpus from the `SYID` binary files.
type IdfTable = HashMap<(u32, Vec<u8>), u16>;

fn read_idf(dir: &Path, corpus: &str) -> (u32, Vec<(u8, IdfTable)>) {
    let mut out = Vec::new();
    let mut n_docs = 0u32;
    for q in [3u8, 4, 5] {
        let path = dir.join(format!("idf_{corpus}_{q}g.bin"));
        let raw = fs::read(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
        let mut off = 0usize;
        let take = |off: &mut usize, n: usize| -> &[u8] {
            let end = *off + n;
            let slice = &raw[*off..end];
            *off = end;
            slice
        };
        assert_eq!(
            take(&mut off, 4),
            b"SYID",
            "bad magic in {}",
            path.display()
        );
        let version = u32::from_le_bytes(take(&mut off, 4).try_into().expect("4 bytes"));
        assert_eq!(version, 1, "unsupported SYID version");
        let q_read = take(&mut off, 1)[0];
        assert_eq!(q_read, q, "gram length mismatch");
        off += 3; // reserved
        n_docs = u32::from_le_bytes(take(&mut off, 4).try_into().expect("4 bytes"));
        let n_recs = u32::from_le_bytes(take(&mut off, 4).try_into().expect("4 bytes"));
        let mut table = HashMap::with_capacity(n_recs as usize);
        for _ in 0..n_recs {
            let eff = u32::from_le_bytes(take(&mut off, 4).try_into().expect("4 bytes"));
            let gram = take(&mut off, q as usize).to_vec();
            let df = u16::from_le_bytes(take(&mut off, 2).try_into().expect("2 bytes"));
            table.insert((eff, gram), df);
        }
        assert_eq!(off, raw.len(), "trailing bytes in {}", path.display());
        out.push((q, table));
    }
    (n_docs, out)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dump_path = args
        .next()
        .expect("usage: convert <dump.json> <idf_dir> <corpus> <out.bin>");
    let idf_dir = args
        .next()
        .expect("usage: convert <dump.json> <idf_dir> <corpus> <out.bin>");
    let corpus = args
        .next()
        .expect("usage: convert <dump.json> <idf_dir> <corpus> <out.bin>");
    let out_path = args
        .next()
        .expect("usage: convert <dump.json> <idf_dir> <corpus> <out.bin>");
    let platt_a: f64 = args
        .next()
        .expect("usage: convert <dump.json> <idf_dir> <corpus> <out.bin> <platt_a> <platt_b>")
        .parse()
        .expect("platt_a parses");
    let platt_b: f64 = args
        .next()
        .expect("usage: convert <dump.json> <idf_dir> <corpus> <out.bin> <platt_a> <platt_b>")
        .parse()
        .expect("platt_b parses");
    let idf_dir = PathBuf::from(idf_dir);

    let dump_text = fs::read_to_string(&dump_path).expect("dump readable");
    let dump: Value = serde_json::from_str(&dump_text).expect("dump parses");
    let trees = dump
        .get("tree_info")
        .and_then(Value::as_array)
        .expect("dump carries tree_info");

    let mut payload: Vec<u8> = Vec::new();
    payload.extend_from_slice(b"SYLM");
    payload.extend_from_slice(&2u32.to_le_bytes()); // format version
    payload.extend_from_slice(&0u32.to_le_bytes()); // n_docs (Layer C; filled by the exporter)
    payload.extend_from_slice(&(1u32 << 18).to_le_bytes()); // dim
    payload.push(2); // ngram_min
    payload.push(8); // ngram_max
    payload.push(0b111); // flags: blocksize + second channel + lengths
    payload.extend_from_slice(&0f64.to_le_bytes()); // lc_intercept
    payload.extend_from_slice(&0f64.to_le_bytes()); // lc_platt_a
    payload.extend_from_slice(&0f64.to_le_bytes()); // lc_platt_b
    payload.extend_from_slice(&platt_a.to_le_bytes()); // lb_platt_a
    payload.extend_from_slice(&platt_b.to_le_bytes()); // lb_platt_b
    let total_cols = (1usize << 18) + 4;
    payload.extend(std::iter::repeat_n(0u8, total_cols * 2)); // df
    payload.extend(std::iter::repeat_n(0u8, total_cols * 2)); // weights

    payload.extend_from_slice(&(trees.len() as u32).to_le_bytes());
    for (index, tree) in trees.iter().enumerate() {
        let structure = tree
            .get("tree_structure")
            .expect("tree carries a structure");
        let nodes = convert_tree(structure);
        payload.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
        for node in &nodes {
            payload.push(node.kind);
            payload.extend_from_slice(&node.feature.to_le_bytes());
            payload.extend_from_slice(&node.threshold.to_le_bytes());
            payload.extend_from_slice(&node.left.to_le_bytes());
            payload.extend_from_slice(&node.right.to_le_bytes());
            payload.extend_from_slice(&node.leaf_value.to_le_bytes());
        }
        eprintln!("tree {index}: {} nodes", nodes.len());
    }

    payload.extend_from_slice(&60u32.to_le_bytes()); // pair feature count

    let (n_docs, tables) = read_idf(&idf_dir, &corpus);
    payload.extend_from_slice(&(tables.len() as u32).to_le_bytes());
    for (q, table) in &tables {
        payload.push(*q);
        payload.extend_from_slice(&n_docs.to_le_bytes());
        payload.extend_from_slice(&(table.len() as u32).to_le_bytes());
        let mut sorted: Vec<(&(u32, Vec<u8>), &u16)> = table.iter().collect();
        sorted.sort_by(|a, b| a.0 .0.cmp(&b.0 .0).then(a.0 .1.cmp(&b.0 .1)));
        for ((eff, gram), df) in sorted {
            payload.extend_from_slice(&eff.to_le_bytes());
            payload.extend_from_slice(gram);
            payload.extend_from_slice(&df.to_le_bytes());
        }
    }

    let file = fs::File::create(&out_path).expect("output writable");
    let mut encoder = flate2::write::ZlibEncoder::new(file, flate2::Compression::default());
    encoder.write_all(&payload).expect("write payload");
    encoder.finish().expect("finish payload");
    eprintln!(
        "wrote {out_path}: {} trees, {} payload bytes",
        trees.len(),
        payload.len()
    );
}
