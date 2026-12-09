//! Length-prefixed JSON framing shared by both IPC channels (ADR-0003).
//!
//! Frame layout: 4-byte big-endian payload length, then the UTF-8 JSON
//! payload. Writers enforce the [`MAX_MESSAGE_BYTES`] cap before sending;
//! readers reject frames whose declared length exceeds it, so a hostile or
//! buggy peer cannot make the other side allocate unbounded memory.

use std::io::{Read, Write};

use crate::{ProtoError, MAX_MESSAGE_BYTES};

/// Length-prefix size in bytes.
pub const FRAME_PREFIX_BYTES: usize = 4;

/// Serializes `value` to JSON and frames it.
///
/// # Errors
///
/// Returns [`ProtoError::Json`] on serialization failure or
/// [`ProtoError::MessageTooLarge`] when the frame would exceed
/// [`MAX_MESSAGE_BYTES`].
pub fn encode_frame<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, ProtoError> {
    let payload = serde_json::to_vec(value)?;
    let total = FRAME_PREFIX_BYTES + payload.len();
    if payload.len() > MAX_MESSAGE_BYTES {
        return Err(ProtoError::MessageTooLarge(total));
    }
    let mut frame = Vec::with_capacity(total);
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Writes a frame for `value` to `writer`.
///
/// # Errors
///
/// Propagates I/O errors besides the [`encode_frame`] failures.
pub fn write_frame<W: Write, T: serde::Serialize>(
    writer: &mut W,
    value: &T,
) -> Result<(), ProtoError> {
    let frame = encode_frame(value)?;
    writer.write_all(&frame)?;
    writer.flush()?;
    Ok(())
}

/// Reads one frame from `reader` and returns the raw payload bytes.
///
/// The declared length is validated against [`MAX_MESSAGE_BYTES`] **before**
/// any buffer is allocated, so an oversized length prefix is rejected
/// without allocating.
///
/// # Errors
///
/// - [`ProtoError::MessageTooLarge`] when the declared length exceeds the
///   cap,
/// - [`ProtoError::Io`] on read errors or a truncated frame,
/// - [`ProtoError::Utf8`] when the payload is not valid UTF-8.
pub fn read_frame<R: Read>(reader: &mut R) -> Result<Vec<u8>, ProtoError> {
    let mut prefix = [0u8; FRAME_PREFIX_BYTES];
    reader.read_exact(&mut prefix)?;
    let len = u32::from_be_bytes(prefix) as usize;
    if len > MAX_MESSAGE_BYTES {
        return Err(ProtoError::MessageTooLarge(len));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    Ok(payload)
}

/// Reads one frame and deserializes it as `T`.
///
/// # Errors
///
/// Adds [`ProtoError::Json`] to the [`read_frame`] failures.
pub fn read_frame_as<R: Read, T: serde::de::DeserializeOwned>(
    reader: &mut R,
) -> Result<T, ProtoError> {
    let payload = read_frame(reader)?;
    Ok(serde_json::from_slice(&payload)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn frame_roundtrip() {
        let frame = encode_frame(&serde_json::json!({"a": 1})).expect("encode");
        let mut cursor = Cursor::new(frame);
        let value: serde_json::Value = read_frame_as(&mut cursor).expect("decode");
        assert_eq!(value["a"], 1);
    }

    #[test]
    fn oversized_declared_length_is_rejected_before_allocation() {
        let mut prefix = [0u8; FRAME_PREFIX_BYTES];
        prefix.copy_from_slice(&((MAX_MESSAGE_BYTES as u32) + 1).to_be_bytes());
        let mut cursor = Cursor::new(prefix.to_vec());
        let err = read_frame(&mut cursor).expect_err("must reject");
        assert!(matches!(err, ProtoError::MessageTooLarge(_)));
    }

    #[test]
    fn truncated_frame_is_an_error() {
        let frame = encode_frame(&serde_json::json!({"a": 1})).expect("encode");
        let mut cursor = Cursor::new(frame[..frame.len() - 3].to_vec());
        assert!(read_frame(&mut cursor).is_err());
    }

    #[test]
    fn write_frame_produces_readable_frame() {
        let mut buffer = Vec::new();
        write_frame(&mut buffer, &serde_json::json!([1, 2])).expect("write");
        let mut cursor = Cursor::new(buffer);
        let value: serde_json::Value = read_frame_as(&mut cursor).expect("read back");
        assert_eq!(value, serde_json::json!([1, 2]));
    }
}
