//! Reading a glTF without trusting it: where its files may come from, how big
//! its images may be before they are decoded, and whether an accessor can be
//! read as the type the loader asks for. Everything returns `Err`, never panics.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// The longest side, in pixels, of a base-colour image the loader will decode.
/// Larger ones are refused before decoding (a small file can inflate to gigabytes).
/// `max_tex` of `load` then box-filters what is accepted down further.
pub const MAX_SOURCE_IMAGE_PX: u32 = 4096;

type Import = (gltf::Document, Vec<gltf::buffer::Data>, Vec<gltf::image::Data>);

/// `gltf::import` for a file, with the loader's checks: external URIs must stay inside the
/// file's own directory, and an image over [`MAX_SOURCE_IMAGE_PX`] is refused before decoding.
pub(crate) fn import_path(path: &Path) -> Result<Import, String> {
    let base = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let gltf::Gltf { document, blob } = gltf::Gltf::from_reader(std::io::BufReader::new(file)).map_err(|e| e.to_string())?;
    for b in document.buffers() {
        if let gltf::buffer::Source::Uri(uri) = b.source() {
            external_path(base, uri)?;
        }
    }
    let buffers = gltf::import_buffers(&document, Some(base), blob).map_err(|e| e.to_string())?;
    let images = decode_images(&document, Some(base), &buffers)?;
    Ok((document, buffers, images))
}

/// As [`import_path`], from a self-contained `.glb` in memory: nothing is read from disk.
pub(crate) fn import_bytes(glb: &[u8]) -> Result<Import, String> {
    let gltf::Gltf { document, blob } = gltf::Gltf::from_slice(glb).map_err(|e| e.to_string())?;
    let buffers = gltf::import_buffers(&document, None, blob).map_err(|e| e.to_string())?;
    let images = decode_images(&document, None, &buffers)?;
    Ok((document, buffers, images))
}

/// Decode the base-colour images only (the others are never drawn): every other slot gets a
/// 1 x 1 white placeholder so image indices still line up.
fn decode_images(doc: &gltf::Document, base: Option<&Path>, buffers: &[gltf::buffer::Data]) -> Result<Vec<gltf::image::Data>, String> {
    let used: Vec<usize> = doc.materials().filter_map(|m| m.pbr_metallic_roughness().base_color_texture()).map(|t| t.texture().source().index()).collect();
    let mut out = Vec::new();
    for image in doc.images() {
        if !used.contains(&image.index()) {
            out.push(gltf::image::Data { pixels: vec![255; 4], format: gltf::image::Format::R8G8B8A8, width: 1, height: 1 });
            continue;
        }
        let encoded: Option<Cow<[u8]>> = match image.source() {
            gltf::image::Source::View { view, .. } => {
                let data = &buffers[view.buffer().index()].0;
                let end = view.offset().checked_add(view.length()).ok_or("image view overflows")?;
                Some(Cow::Borrowed(data.get(view.offset()..end).ok_or("image view is outside its buffer")?))
            }
            // Without a base directory the decoder refuses a URI image itself.
            gltf::image::Source::Uri { uri, .. } => match base {
                None => None,
                Some(base) => Some(Cow::Owned(match external_path(base, uri)? {
                    Some(file) => std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?,
                    None => base64_decode(uri.split_once(',').ok_or("image data URI has no data")?.1)?,
                })),
            },
        };
        if let Some(bytes) = encoded {
            let (w, h) = image_size(&bytes)?;
            if w == 0 || h == 0 || w > MAX_SOURCE_IMAGE_PX || h > MAX_SOURCE_IMAGE_PX {
                return Err(format!("image {} is {w} x {h} px; the limit is {MAX_SOURCE_IMAGE_PX}", image.index()));
            }
        }
        out.push(gltf::image::Data::from_source(image.source(), base, buffers).map_err(|e| e.to_string())?);
    }
    Ok(out)
}

/// Where the file at `uri` is, if it is a file: `Ok(None)` for an embedded `data:` URI, `Ok(Some)`
/// for a path inside `base` (symlinks and `..` resolved), `Err` for anything that leaves it
/// (an absolute path, `..`, a symlink, `file:` and every other scheme). This reads the URI as the
/// glTF crate does (percent-decoded, joined to `base`), so what is checked is what is opened.
fn external_path(base: &Path, uri: &str) -> Result<Option<PathBuf>, String> {
    if uri.contains(':') {
        return if uri.starts_with("data:") { Ok(None) } else { Err(format!("external URI {uri:?} is refused: only files beside the model and data: URIs are read")) };
    }
    let rel = percent_decode(uri)?;
    if rel.is_empty() || rel.contains('\0') {
        return Err(format!("bad file name in URI {uri:?}"));
    }
    let root = base.canonicalize().map_err(|e| format!("{}: {e}", base.display()))?;
    let file = base.join(&rel).canonicalize().map_err(|e| format!("{uri:?}: {e}"))?;
    if !file.starts_with(&root) {
        return Err(format!("URI {uri:?} leaves the model's directory"));
    }
    Ok(Some(file))
}

fn percent_decode(s: &str) -> Result<String, String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hex = b.get(i + 1..i + 3).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok());
            out.push(hex.ok_or_else(|| format!("bad %-escape in URI {s:?}"))?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| format!("URI {s:?} is not UTF-8"))
}

fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0);
    for c in s.bytes().filter(|c| !c.is_ascii_whitespace() && *c != b'=') {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return Err("bad base64 in a data URI".into()),
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// Width and height from a PNG or JPEG header, without decoding.
fn image_size(b: &[u8]) -> Result<(u32, u32), String> {
    if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        let ihdr = b.get(12..24).filter(|h| &h[..4] == b"IHDR").ok_or("PNG without a header")?;
        let be = |o: usize| u32::from_be_bytes([ihdr[o], ihdr[o + 1], ihdr[o + 2], ihdr[o + 3]]);
        return Ok((be(4), be(8)));
    }
    if b.starts_with(&[0xFF, 0xD8]) {
        let mut i = 2;
        while i + 4 <= b.len() {
            if b[i] != 0xFF {
                return Err("JPEG marker expected".into());
            }
            let m = b[i + 1];
            if m == 0xFF {
                i += 1; // fill byte
                continue;
            }
            if m == 0x01 || (0xD0..=0xD9).contains(&m) {
                i += 2; // no length
                continue;
            }
            let len = u16::from_be_bytes([b[i + 2], b[i + 3]]) as usize;
            if (0xC0..=0xCF).contains(&m) && !matches!(m, 0xC4 | 0xC8 | 0xCC) {
                let s = b.get(i + 5..i + 9).ok_or("JPEG header cut short")?;
                return Ok((u16::from_be_bytes([s[2], s[3]]) as u32, u16::from_be_bytes([s[0], s[1]]) as u32));
            }
            i += 2 + len.max(2);
        }
        return Err("JPEG without a frame header".into());
    }
    Err("images must be PNG or JPEG".into())
}

/// Check that `acc` can be read as `dims` of one of `types`, with every element inside its
/// buffer, so the reader neither panics (debug) nor reads out of range. `what` names it in the error.
pub(crate) fn check_accessor(what: &str, acc: &gltf::Accessor, dims: &[gltf::accessor::Dimensions], types: &[gltf::accessor::DataType]) -> Result<(), String> {
    if acc.sparse().is_some() {
        return Err(format!("{what}: sparse accessors are not supported"));
    }
    if !dims.contains(&acc.dimensions()) || !types.contains(&acc.data_type()) {
        return Err(format!("{what}: accessor is {:?} {:?}, not what this attribute is read as", acc.dimensions(), acc.data_type()));
    }
    let view = acc.view().ok_or_else(|| format!("{what}: accessor has no buffer view"))?;
    let size = acc.size();
    let stride = view.stride().unwrap_or(size);
    let count = acc.count();
    if count == 0 || stride < size {
        return Err(format!("{what}: accessor has no elements or a stride below the element size"));
    }
    let end = (count - 1).checked_mul(stride).and_then(|n| n.checked_add(acc.offset())).and_then(|n| n.checked_add(size));
    if end.is_none_or(|e| e > view.length()) {
        return Err(format!("{what}: accessor reads past the end of its buffer view"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_and_percent_decoding() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVsbG8").unwrap(), b"hello");
        assert!(base64_decode("a$b").is_err());
        assert_eq!(percent_decode("a%20b.png").unwrap(), "a b.png");
        assert!(percent_decode("%zz").is_err());
        assert!(percent_decode("%ff").is_err()); // not UTF-8: the glTF crate would panic on it
    }

    #[test]
    fn image_sizes_come_from_the_header() {
        let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        png.extend_from_slice(&[0, 0, 0x20, 0, 0, 0, 0x10, 0, 8, 6, 0, 0, 0]);
        assert_eq!(image_size(&png).unwrap(), (8192, 4096));
        // SOI, an APP0 segment, then SOF0: precision 8, height 300, width 500.
        let mut jpg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 4, 0, 0];
        jpg.extend_from_slice(&[0xFF, 0xC0, 0, 17, 8, 1, 44, 1, 244, 3]);
        assert_eq!(image_size(&jpg).unwrap(), (500, 300));
        assert!(image_size(b"GIF89a").is_err());
        assert!(image_size(&png[..14]).is_err());
        assert!(image_size(&jpg[..10]).is_err());
    }

    #[test]
    fn uris_stay_inside_the_directory() {
        let dir = std::env::temp_dir().join(format!("character-render-uri-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.bin"), b"x").unwrap();
        std::fs::write(dir.join("sub/b.bin"), b"x").unwrap();
        std::fs::write(dir.parent().unwrap().join(format!("character-render-outside-{}.bin", std::process::id())), b"x").unwrap();
        assert!(external_path(&dir, "a.bin").unwrap().is_some());
        assert!(external_path(&dir, "sub/b.bin").unwrap().is_some());
        assert!(external_path(&dir, "sub/../a.bin").unwrap().is_some());
        assert!(external_path(&dir, "data:application/octet-stream;base64,AA==").unwrap().is_none());
        assert!(external_path(&dir, "../etc/passwd").is_err());
        assert!(external_path(&dir, &format!("../character-render-outside-{}.bin", std::process::id())).is_err());
        assert!(external_path(&dir, "%2e%2e/etc/passwd").is_err());
        assert!(external_path(&dir, "/etc/passwd").is_err());
        assert!(external_path(&dir, "file:///etc/passwd").is_err());
        assert!(external_path(&dir, "http://example.com/a.bin").is_err());
        assert!(external_path(&dir, "missing.bin").is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc/passwd", dir.join("link.bin")).unwrap();
            assert!(external_path(&dir, "link.bin").is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(dir.parent().unwrap().join(format!("character-render-outside-{}.bin", std::process::id())));
    }
}
