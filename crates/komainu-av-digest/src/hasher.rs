//! Streaming ssdeep hasher: a faithful port of the reference `fuzzy.c`
//! state machine (see ADR-0002 for provenance and the golden-test strategy).

use crate::digest::{Digest, B64_ALPHABET, MAX_SEQUENCE_LEN, MIN_BLOCK_SIZE, ROLLING_WINDOW};

const NUM_BLOCKHASHES: usize = 31;
const HASH_INIT: u8 = 0x27;

const FLAG_NEED_LASTHASH: u32 = 1;
const FLAG_SIZE_FIXED: u32 = 2;

/// 8-lane SWAR constants for parallel 6-bit FNV (`((h * 0x13) ^ c) & 0x3f`):
/// `0x13 = 16 + 2 + 1`, and for 6-bit lanes `48 + 62 + 63 = 173 <= 255`, so
/// no carry ever crosses an 8-bit lane boundary.
const SWAR_SPLAT: u64 = 0x0101_0101_0101_0101;
const SWAR_M6: u64 = 0x3f3f_3f3f_3f3f_3f3f;
const SWAR_M4: u64 = 0x3030_3030_3030_3030;
const SWAR_M1: u64 = 0x3e3e_3e3e_3e3e_3e3e;

/// Hard input-size limit of the reference implementation
/// (`FUZZY_TOTAL_SIZE_MAX`).
pub const TOTAL_INPUT_MAX: u64 =
    (MIN_BLOCK_SIZE << (NUM_BLOCKHASHES - 1) as u64) * MAX_SEQUENCE_LEN as u64;

fn block_size_at(slot: u32) -> u64 {
    MIN_BLOCK_SIZE << slot
}

#[derive(Debug, Clone)]
struct RollState {
    window: [u8; ROLLING_WINDOW],
    h1: u32,
    h2: u32,
    h3: u32,
    n: usize,
}

impl RollState {
    fn new() -> Self {
        Self {
            window: [0; ROLLING_WINDOW],
            h1: 0,
            h2: 0,
            h3: 0,
            n: 0,
        }
    }

    fn roll_hash(&mut self, c: u8) {
        self.h2 = self.h2.wrapping_sub(self.h1);
        self.h2 = self.h2.wrapping_add(ROLLING_WINDOW as u32 * c as u32);
        self.h1 = self.h1.wrapping_add(c as u32);
        self.h1 = self.h1.wrapping_sub(self.window[self.n] as u32);
        self.window[self.n] = c;
        self.n += 1;
        if self.n == ROLLING_WINDOW {
            self.n = 0;
        }
        self.h3 = self.h3.wrapping_shl(5) ^ c as u32;
    }

    fn roll_sum(&self) -> u32 {
        self.h1.wrapping_add(self.h2).wrapping_add(self.h3)
    }
}

/// One block-hash digest buffer; `digest` uses 0 as the terminator sentinel,
/// mirroring the reference implementation. The hot per-byte accumulators (`h`
/// and `halfh`) live in flat Structure-of-Arrays buffers on [`FuzzyHasher`] so
/// the byte loop never touches these 64-byte arrays unless a trigger fires.
#[derive(Debug, Clone)]
struct BlockhashContext {
    dindex: usize,
    digest: [u8; MAX_SEQUENCE_LEN],
    halfdigest: u8,
}

impl BlockhashContext {
    fn fresh() -> Self {
        Self {
            dindex: 0,
            digest: [0; MAX_SEQUENCE_LEN],
            halfdigest: 0,
        }
    }
}

/// Incremental ssdeep hasher.
///
/// Feed data with [`FuzzyHasher::update`] and finish with
/// [`FuzzyHasher::finalize`]. When the total input length is known upfront,
/// [`FuzzyHasher::set_total_input_length`] reproduces the reference
/// behaviour exactly (it influences the block-size search window); the
/// streaming path without it is also supported and matches the reference's
/// stream mode.
#[derive(Debug, Clone)]
pub struct FuzzyHasher {
    total_size: u64,
    fixed_size: u64,
    reduce_border: u64,
    bhstart: usize,
    bhend: usize,
    bhendlimit: usize,
    flags: u32,
    rollmask: u32,
    /// Hot per-byte FNV accumulators (SoA, 31 bytes each — fit in one cache line).
    h: [u8; NUM_BLOCKHASHES],
    halfh: [u8; NUM_BLOCKHASHES],
    bh: [BlockhashContext; NUM_BLOCKHASHES],
    roll: RollState,
    lasth: u8,
    overflowed: bool,
}

impl FuzzyHasher {
    /// Creates a hasher in the initial state of the reference
    /// implementation.
    pub fn new() -> Self {
        let mut h = [0u8; NUM_BLOCKHASHES];
        let mut halfh = [0u8; NUM_BLOCKHASHES];
        h[0] = HASH_INIT;
        halfh[0] = HASH_INIT;
        Self {
            total_size: 0,
            fixed_size: 0,
            reduce_border: MIN_BLOCK_SIZE * MAX_SEQUENCE_LEN as u64,
            bhstart: 0,
            bhend: 1,
            bhendlimit: NUM_BLOCKHASHES - 1,
            flags: 0,
            rollmask: 0,
            h,
            halfh,
            bh: std::array::from_fn(|_| BlockhashContext::fresh()),
            roll: RollState::new(),
            lasth: 0,
            overflowed: false,
        }
    }

    /// Pre-declares the total input length (reference:
    /// `fuzzy_set_total_input_length`).
    ///
    /// # Errors
    ///
    /// Returns [`HasherError::InputTooLarge`] when the length exceeds
    /// [`TOTAL_INPUT_MAX`], or [`HasherError::ConflictingLength`] when a
    /// different length was already declared.
    pub fn set_total_input_length(&mut self, total: u64) -> Result<(), HasherError> {
        if total > TOTAL_INPUT_MAX {
            return Err(HasherError::InputTooLarge);
        }
        if self.flags & FLAG_SIZE_FIXED != 0 && self.fixed_size != total {
            return Err(HasherError::ConflictingLength);
        }
        self.flags |= FLAG_SIZE_FIXED;
        self.fixed_size = total;

        let mut bi = 0u32;
        while block_size_at(bi) * (MAX_SEQUENCE_LEN as u64) < total {
            bi += 1;
            if bi == NUM_BLOCKHASHES as u32 - 2 {
                break;
            }
        }
        bi += 1;
        self.bhendlimit = bi as usize;
        Ok(())
    }

    /// Hashes `data`; may be called repeatedly.
    ///
    /// # Errors
    ///
    /// Returns [`HasherError::InputTooLarge`] when the cumulative input
    /// would exceed [`TOTAL_INPUT_MAX`]; the hasher is poisoned afterwards.
    pub fn update(&mut self, data: &[u8]) -> Result<(), HasherError> {
        if self.overflowed {
            return Err(HasherError::InputTooLarge);
        }
        let added = data.len() as u64;
        if added > TOTAL_INPUT_MAX || TOTAL_INPUT_MAX - added < self.total_size {
            self.overflowed = true;
            return Err(HasherError::InputTooLarge);
        }
        self.total_size += added;
        let mut pos = 0;
        while pos < data.len() {
            let active = self.bhend - self.bhstart;
            if self.flags & FLAG_NEED_LASTHASH == 0 && active <= 4 {
                pos += self.update_swar4(&data[pos..]);
            } else if self.flags & FLAG_NEED_LASTHASH == 0 && active <= 8 {
                pos += self.update_swar8(&data[pos..]);
            } else {
                pos += self.update_scalar(&data[pos..]);
            }
        }
        Ok(())
    }

    /// Fast path for `bhend - bhstart <= 4` (covers almost the entire body of
    /// medium and large files): packs both `h` (lanes 0..4) and `halfh`
    /// (lanes 4..8) into a single `u64` register and checks `(horg & rollmask)
    /// == 0` before any division by 3.
    fn update_swar4(&mut self, data: &[u8]) -> usize {
        let mut window = self.roll.window;
        let mut h1 = self.roll.h1;
        let mut h2 = self.roll.h2;
        let mut h3 = self.roll.h3;
        let mut n = self.roll.n;

        let mut bhstart = self.bhstart;
        let mut bhend = self.bhend;
        let mut rollmask = self.rollmask;
        let mut pack = pack_h_halfh_4(&self.h, &self.halfh, bhstart, bhend);

        for (idx, &c) in data.iter().enumerate() {
            let c32 = c as u32;
            h2 = h2
                .wrapping_sub(h1)
                .wrapping_add((ROLLING_WINDOW as u32) * c32);
            h1 = h1.wrapping_add(c32).wrapping_sub(window[n] as u32);
            window[n] = c;
            n += 1;
            if n == ROLLING_WINDOW {
                n = 0;
            }
            h3 = h3.wrapping_shl(5) ^ c32;

            pack = swar_sum_hash(pack, c);

            let horg = h1.wrapping_add(h2).wrapping_add(h3).wrapping_add(1);
            // gcd(3, 2^k) = 1, so `horg` is a multiple of `3 * 2^bhstart` iff
            // `(horg & rollmask) == 0 && horg % 3 == 0`.
            if (horg & rollmask) == 0 && horg != 0 && horg.is_multiple_of(MIN_BLOCK_SIZE as u32) {
                unpack_h_halfh_4(pack, &mut self.h, &mut self.halfh, bhstart, bhend);
                self.on_trigger(horg);
                bhstart = self.bhstart;
                bhend = self.bhend;
                rollmask = self.rollmask;
                if self.flags & FLAG_NEED_LASTHASH != 0 || bhend - bhstart > 4 {
                    self.roll = RollState {
                        window,
                        h1,
                        h2,
                        h3,
                        n,
                    };
                    return idx + 1;
                }
                pack = pack_h_halfh_4(&self.h, &self.halfh, bhstart, bhend);
            }
        }

        unpack_h_halfh_4(pack, &mut self.h, &mut self.halfh, bhstart, bhend);
        self.roll = RollState {
            window,
            h1,
            h2,
            h3,
            n,
        };
        data.len()
    }

    /// Fast path for `5 <= bhend - bhstart <= 8`: packs `h` in one `u64` and
    /// `halfh` in a second `u64`.
    fn update_swar8(&mut self, data: &[u8]) -> usize {
        let mut window = self.roll.window;
        let mut h1 = self.roll.h1;
        let mut h2 = self.roll.h2;
        let mut h3 = self.roll.h3;
        let mut n = self.roll.n;

        let mut bhstart = self.bhstart;
        let mut bhend = self.bhend;
        let mut rollmask = self.rollmask;
        let mut pack_h = pack_lanes_8(&self.h, bhstart, bhend);
        let mut pack_hh = pack_lanes_8(&self.halfh, bhstart, bhend);

        for (idx, &c) in data.iter().enumerate() {
            let c32 = c as u32;
            h2 = h2
                .wrapping_sub(h1)
                .wrapping_add((ROLLING_WINDOW as u32) * c32);
            h1 = h1.wrapping_add(c32).wrapping_sub(window[n] as u32);
            window[n] = c;
            n += 1;
            if n == ROLLING_WINDOW {
                n = 0;
            }
            h3 = h3.wrapping_shl(5) ^ c32;

            pack_h = swar_sum_hash(pack_h, c);
            pack_hh = swar_sum_hash(pack_hh, c);

            let horg = h1.wrapping_add(h2).wrapping_add(h3).wrapping_add(1);
            if (horg & rollmask) == 0 && horg != 0 && horg.is_multiple_of(MIN_BLOCK_SIZE as u32) {
                unpack_lanes_8(pack_h, &mut self.h, bhstart, bhend);
                unpack_lanes_8(pack_hh, &mut self.halfh, bhstart, bhend);
                self.on_trigger(horg);
                bhstart = self.bhstart;
                bhend = self.bhend;
                rollmask = self.rollmask;
                let active = bhend - bhstart;
                if self.flags & FLAG_NEED_LASTHASH != 0 || active <= 4 || active > 8 {
                    self.roll = RollState {
                        window,
                        h1,
                        h2,
                        h3,
                        n,
                    };
                    return idx + 1;
                }
                pack_h = pack_lanes_8(&self.h, bhstart, bhend);
                pack_hh = pack_lanes_8(&self.halfh, bhstart, bhend);
            }
        }

        unpack_lanes_8(pack_h, &mut self.h, bhstart, bhend);
        unpack_lanes_8(pack_hh, &mut self.halfh, bhstart, bhend);
        self.roll = RollState {
            window,
            h1,
            h2,
            h3,
            n,
        };
        data.len()
    }

    /// General SoA scalar path when more than 8 slots are active or `lasth` is
    /// tracked.
    fn update_scalar(&mut self, data: &[u8]) -> usize {
        for (idx, &c) in data.iter().enumerate() {
            self.roll.roll_hash(c);
            let bhstart = self.bhstart;
            let bhend = self.bhend;
            for h in &mut self.h[bhstart..bhend] {
                *h = sum_hash(c, *h);
            }
            for hh in &mut self.halfh[bhstart..bhend] {
                *hh = sum_hash(c, *hh);
            }
            if self.flags & FLAG_NEED_LASTHASH != 0 {
                self.lasth = sum_hash(c, self.lasth);
            }
            let horg = self.roll.roll_sum().wrapping_add(1);
            if (horg & self.rollmask) == 0
                && horg != 0
                && horg.is_multiple_of(MIN_BLOCK_SIZE as u32)
            {
                self.on_trigger(horg);
                if self.flags & FLAG_NEED_LASTHASH == 0 && self.bhend - self.bhstart <= 8 {
                    return idx + 1;
                }
            }
        }
        data.len()
    }

    /// Produces the final digest (reference `fuzzy_digest` with default
    /// flags).
    ///
    /// # Errors
    ///
    /// Returns [`HasherError::InputTooLarge`] on overflow or
    /// [`HasherError::ConflictingLength`] when a declared total length does
    /// not match the bytes actually fed in.
    pub fn finalize(&self) -> Result<Digest, HasherError> {
        if self.overflowed || self.total_size > TOTAL_INPUT_MAX {
            return Err(HasherError::InputTooLarge);
        }
        if self.flags & FLAG_SIZE_FIXED != 0 && self.fixed_size != self.total_size {
            return Err(HasherError::ConflictingLength);
        }

        let roll_sum = self.roll.roll_sum();

        // Initial blocksize guess from the total size.
        let mut bi = self.bhstart;
        while block_size_at(bi as u32) * (MAX_SEQUENCE_LEN as u64) < self.total_size {
            bi += 1;
        }
        // Adapt the guess to the actually observed digest lengths.
        if bi >= self.bhend {
            bi = self.bhend - 1;
        }
        while bi > self.bhstart && self.bh[bi].dindex < MAX_SEQUENCE_LEN / 2 {
            bi -= 1;
        }

        let block_size = block_size_at(bi as u32);
        let mut hash_1 = sequence_string(&self.bh[bi].digest, self.bh[bi].dindex);
        let ch = if roll_sum != 0 {
            B64_ALPHABET[self.h[bi] as usize] as char
        } else {
            self.bh[bi].digest[self.bh[bi].dindex] as char
        };
        if ch != '\0' {
            hash_1.push(ch);
        }

        let mut hash_2 = String::new();
        if bi < self.bhend - 1 {
            let bh2 = &self.bh[bi + 1];
            let mut sz = bh2.dindex;
            if sz > MAX_SEQUENCE_LEN / 2 - 1 {
                sz = MAX_SEQUENCE_LEN / 2 - 1;
            }
            hash_2 = sequence_string(&bh2.digest, sz);
            let ch2 = if roll_sum != 0 {
                B64_ALPHABET[self.halfh[bi + 1] as usize] as char
            } else {
                bh2.halfdigest as char
            };
            if ch2 != '\0' {
                hash_2.push(ch2);
            }
        } else if roll_sum != 0 {
            let last = if bi == 0 {
                B64_ALPHABET[self.h[bi] as usize]
            } else {
                B64_ALPHABET[self.lasth as usize]
            };
            hash_2.push(last as char);
        }

        Digest::new(block_size, &hash_1, &hash_2).map_err(|_| HasherError::Internal)
    }

    fn try_fork_blockhash(&mut self) {
        if self.bhend <= self.bhendlimit {
            let prev = self.bhend - 1;
            self.h[self.bhend] = self.h[prev];
            self.halfh[self.bhend] = self.halfh[prev];
            self.bh[self.bhend] = BlockhashContext::fresh();
            self.bhend += 1;
        } else if self.bhend == NUM_BLOCKHASHES && self.flags & FLAG_NEED_LASTHASH == 0 {
            self.flags |= FLAG_NEED_LASTHASH;
            self.lasth = self.h[self.bhend - 1];
        }
    }

    fn try_reduce_blockhash(&mut self) {
        if self.bhend - self.bhstart < 2 {
            return;
        }
        let effective_size = if self.flags & FLAG_SIZE_FIXED != 0 {
            self.fixed_size
        } else {
            self.total_size
        };
        if self.reduce_border >= effective_size {
            return;
        }
        if self.bh[self.bhstart + 1].dindex < MAX_SEQUENCE_LEN / 2 {
            return;
        }
        self.bhstart += 1;
        self.reduce_border *= 2;
        self.rollmask = self.rollmask.wrapping_mul(2).wrapping_add(1);
    }

    #[cold]
    #[inline(never)]
    fn on_trigger(&mut self, horg: u32) {
        let mut h = (horg / MIN_BLOCK_SIZE as u32) >> self.bhstart;
        let mut i = self.bhstart;
        loop {
            if self.bh[i].dindex == 0 {
                self.try_fork_blockhash();
            }
            let bh = &mut self.bh[i];
            bh.digest[bh.dindex] = B64_ALPHABET[self.h[i] as usize];
            bh.halfdigest = B64_ALPHABET[self.halfh[i] as usize];
            if bh.dindex < MAX_SEQUENCE_LEN - 1 {
                bh.dindex += 1;
                bh.digest[bh.dindex] = 0;
                self.h[i] = HASH_INIT;
                if bh.dindex < MAX_SEQUENCE_LEN / 2 {
                    self.halfh[i] = HASH_INIT;
                    bh.halfdigest = 0;
                }
            } else {
                self.try_reduce_blockhash();
            }
            if h & 1 != 0 {
                break;
            }
            h >>= 1;
            i += 1;
            if i >= self.bhend {
                break;
            }
        }
    }
}

impl Default for FuzzyHasher {
    fn default() -> Self {
        Self::new()
    }
}

/// The hasher could not produce a digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HasherError {
    /// Cumulative input exceeds [`TOTAL_INPUT_MAX`].
    #[error("input exceeds the ssdeep total size limit")]
    InputTooLarge,
    /// A declared total length does not match the bytes fed in.
    #[error("declared total input length does not match the actual input")]
    ConflictingLength,
    /// An internal invariant was violated (cannot happen for valid input).
    #[error("internal hasher invariant violated")]
    Internal,
}

/// Algebraic form of `SUM_TABLE[h][c & 0x3f]` (partial FNV-1a mod 64,
/// verified exhaustively against `sum_table::SUM_TABLE` in unit tests).
#[inline(always)]
fn sum_hash(c: u8, h: u8) -> u8 {
    (h.wrapping_mul(0x13) ^ c) & 0x3f
}

#[inline(always)]
fn swar_sum_hash(v: u64, c: u8) -> u64 {
    let c_splat = ((c & 0x3f) as u64).wrapping_mul(SWAR_SPLAT);
    let t = ((v << 4) & SWAR_M4)
        .wrapping_add((v << 1) & SWAR_M1)
        .wrapping_add(v);
    (t ^ c_splat) & SWAR_M6
}

#[inline]
fn pack_h_halfh_4(
    h: &[u8; NUM_BLOCKHASHES],
    halfh: &[u8; NUM_BLOCKHASHES],
    start: usize,
    end: usize,
) -> u64 {
    let mut pack = 0u64;
    for j in 0..(end - start) {
        pack |= (h[start + j] as u64) << (j * 8);
        pack |= (halfh[start + j] as u64) << ((j + 4) * 8);
    }
    pack
}

#[inline]
fn unpack_h_halfh_4(
    pack: u64,
    h: &mut [u8; NUM_BLOCKHASHES],
    halfh: &mut [u8; NUM_BLOCKHASHES],
    start: usize,
    end: usize,
) {
    for j in 0..(end - start) {
        h[start + j] = ((pack >> (j * 8)) & 0x3f) as u8;
        halfh[start + j] = ((pack >> ((j + 4) * 8)) & 0x3f) as u8;
    }
}

#[inline]
fn pack_lanes_8(arr: &[u8; NUM_BLOCKHASHES], start: usize, end: usize) -> u64 {
    let mut pack = 0u64;
    for j in 0..(end - start) {
        pack |= (arr[start + j] as u64) << (j * 8);
    }
    pack
}

#[inline]
fn unpack_lanes_8(pack: u64, arr: &mut [u8; NUM_BLOCKHASHES], start: usize, end: usize) {
    for j in 0..(end - start) {
        arr[start + j] = ((pack >> (j * 8)) & 0x3f) as u8;
    }
}

fn sequence_string(digest: &[u8; MAX_SEQUENCE_LEN], len: usize) -> String {
    let bytes = &digest[..len];
    // Digest bytes are either base64 alphabet characters or the 0 sentinel
    // terminator; both are valid UTF-8.
    String::from_utf8_lossy(bytes).into_owned()
}

/// Hashes a byte slice in one call (reference `fuzzy_hash_buf`).
///
/// # Errors
///
/// See [`FuzzyHasher::finalize`].
pub fn hash_bytes(data: &[u8]) -> Result<Digest, HasherError> {
    let mut hasher = FuzzyHasher::new();
    hasher.set_total_input_length(data.len() as u64)?;
    hasher.update(data)?;
    hasher.finalize()
}

/// Failure while hashing a stream.
#[derive(Debug, thiserror::Error)]
pub enum HashError {
    /// The hasher rejected the input.
    #[error(transparent)]
    Hasher(#[from] HasherError),
    /// The reader failed.
    #[error("I/O error while reading input: {0}")]
    Io(#[from] std::io::Error),
}

/// Hashes the contents of a reader (reference stream mode: the total length
/// is not declared upfront).
///
/// # Errors
///
/// Returns [`HashError::Io`] on read failures and [`HashError::Hasher`]
/// when the input exceeds the size limit.
pub fn hash_reader<R: std::io::Read>(mut reader: R) -> Result<Digest, HashError> {
    let mut hasher = FuzzyHasher::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n])?;
    }
    Ok(hasher.finalize()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_matches_reference() {
        let digest = hash_bytes(b"").expect("empty input hashes");
        assert_eq!(digest.to_string(), "3::");
    }

    #[test]
    fn single_byte_matches_reference() {
        let digest = hash_bytes(b"\x00").expect("one byte hashes");
        assert_eq!(digest.to_string(), "3::");
    }

    #[test]
    fn seven_ordered_bytes_match_reference() {
        let digest = hash_bytes(bytes_range(7).as_slice()).expect("seven bytes hash");
        assert_eq!(digest.to_string(), "3:4:4");
    }

    #[test]
    fn streaming_and_declared_length_agree() {
        let data = bytes_range(70000);
        let declared = hash_bytes(&data).expect("declared-length hash");
        let mut hasher = FuzzyHasher::new();
        for chunk in data.chunks(4096) {
            hasher.update(chunk).expect("stream update");
        }
        let streamed = hasher.finalize().expect("stream finalize");
        assert_eq!(declared, streamed);
    }

    #[test]
    fn conflicting_declared_length_is_rejected() {
        let mut hasher = FuzzyHasher::new();
        hasher.set_total_input_length(100).expect("declare 100");
        assert_eq!(
            hasher.set_total_input_length(200),
            Err(HasherError::ConflictingLength)
        );
        hasher.update(&[0u8; 150]).expect("feed 150");
        assert_eq!(hasher.finalize(), Err(HasherError::ConflictingLength));
    }

    #[test]
    fn oversized_input_is_rejected() {
        let mut hasher = FuzzyHasher::new();
        hasher
            .set_total_input_length(TOTAL_INPUT_MAX + 1)
            .expect_err("over-limit length rejected");
        hasher
            .set_total_input_length(TOTAL_INPUT_MAX)
            .expect("exact limit accepted");
    }

    #[test]
    fn sum_hash_and_swar_match_reference_table() {
        use crate::sum_table::SUM_TABLE;
        for h in 0u8..64 {
            for c in 0u8..=255 {
                let expected = SUM_TABLE[h as usize][(c & 0x3f) as usize];
                assert_eq!(sum_hash(c, h), expected);
                // Pack h alongside worst-case 0x3f neighbors in all 8 lanes.
                let mut pack = 0u64;
                for lane in 0..8 {
                    let val = if lane % 2 == 0 { h } else { 0x3f };
                    pack |= (val as u64) << (lane * 8);
                }
                let out = swar_sum_hash(pack, c);
                let max_expected = SUM_TABLE[0x3f][(c & 0x3f) as usize];
                for lane in 0..8 {
                    let got = ((out >> (lane * 8)) & 0xff) as u8;
                    let exp = if lane % 2 == 0 {
                        expected
                    } else {
                        max_expected
                    };
                    assert_eq!(got, exp);
                }
            }
        }
    }

    fn bytes_range(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 256) as u8).collect()
    }
}
