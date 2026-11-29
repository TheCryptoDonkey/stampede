//! Hand-made bad files: the loader must answer `Err`, never panic or run away.
//! Each case starts from one valid single-triangle model and breaks one thing.

use character_render::{CharacterAsset, CharacterRenderer, MAX_SOURCE_IMAGE_PX};

/// Binary layout: positions (36 bytes), u16 indices (6, padded to 8), JOINTS_0 as u8 x4 (12),
/// WEIGHTS_0 as f32 x4 (48): 104 bytes. An optional extra blob follows (an image).
fn bin(indices: [u16; 3], joints: [u8; 12], extra: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        p.iter().for_each(|c| b.extend_from_slice(&c.to_le_bytes()));
    }
    indices.iter().for_each(|i| b.extend_from_slice(&i.to_le_bytes()));
    b.extend_from_slice(&[0, 0]);
    b.extend_from_slice(&joints);
    for _ in 0..3 {
        [1.0f32, 0.0, 0.0, 0.0].iter().for_each(|c| b.extend_from_slice(&c.to_le_bytes()));
    }
    b.extend_from_slice(extra);
    b
}

fn good_bin() -> Vec<u8> {
    bin([0, 1, 2], [0; 12], &[])
}

/// A model with one triangle. `{NODES}`, `{ATTRS}`, `{ACCESSORS}`, `{EXTRA}` and `{BUFFER}` are filled per case.
const MODEL: &str = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[{SCENE}]}],
"nodes":{NODES},
"meshes":[{"primitives":[{"attributes":{"POSITION":0{ATTRS}},"indices":1{PRIM}}]}],
"buffers":[{"byteLength":{LEN}{BUFFER}}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6},
 {"buffer":0,"byteOffset":44,"byteLength":12},{"buffer":0,"byteOffset":56,"byteLength":48}{VIEWS}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
 {"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"},
 {"bufferView":2,"componentType":5121,"count":3,"type":"VEC4"},
 {"bufferView":3,"componentType":5126,"count":3,"type":"VEC4"}{ACCESSORS}]{EXTRA}}"#;

struct Case {
    scene: &'static str,
    nodes: &'static str,
    attrs: &'static str,
    prim: &'static str,
    buffer: &'static str,
    views: &'static str,
    accessors: &'static str,
    extra: &'static str,
}

const PLAIN: Case = Case { scene: "0", nodes: r#"[{"mesh":0}]"#, attrs: "", prim: "", buffer: "", views: "", accessors: "", extra: "" };
/// A skinned mesh on node 0 whose skin has one joint, node 1.
const SKINNED: Case = Case { scene: "0,1", nodes: r#"[{"mesh":0,"skin":0},{}]"#, attrs: r#","JOINTS_0":2,"WEIGHTS_0":3"#, extra: r#","skins":[{"joints":[1]}]"#, ..PLAIN };

fn json(c: &Case, len: usize) -> String {
    MODEL
        .replace("{SCENE}", c.scene)
        .replace("{NODES}", c.nodes)
        .replace("{ATTRS}", c.attrs)
        .replace("{PRIM}", c.prim)
        .replace("{LEN}", &len.to_string())
        .replace("{BUFFER}", c.buffer)
        .replace("{VIEWS}", c.views)
        .replace("{ACCESSORS}", c.accessors)
        .replace("{EXTRA}", c.extra)
}

fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
    let pad = |mut v: Vec<u8>, with: u8| {
        while v.len() % 4 != 0 {
            v.push(with);
        }
        v
    };
    let (j, b) = (pad(json.as_bytes().to_vec(), b' '), pad(bin.to_vec(), 0));
    let mut out = b"glTF".to_vec();
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((12 + 8 + j.len() + 8 + b.len()) as u32).to_le_bytes());
    out.extend_from_slice(&(j.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&j);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&b);
    out
}

fn load(c: &Case, data: &[u8]) -> Result<(), String> {
    CharacterAsset::load_bytes(&glb(&json(c, data.len()), data), 64).map(|_| ())
}

fn refused(c: &Case, data: &[u8], why: &str) {
    let e = load(c, data).expect_err("a bad file must be refused");
    assert!(e.contains(why), "expected {why:?} in {e:?}");
}

#[test]
fn the_control_models_load() {
    load(&PLAIN, &good_bin()).unwrap();
    load(&SKINNED, &good_bin()).unwrap();
}

#[test]
fn an_attribute_shorter_than_position_is_refused() {
    // NORMAL (accessor 4) has two elements, POSITION three.
    let c = Case { attrs: r#","NORMAL":4"#, accessors: r#",{"bufferView":0,"componentType":5126,"count":2,"type":"VEC3"}"#, ..PLAIN };
    refused(&c, &good_bin(), "NORMAL has 2 elements");
}

#[test]
fn an_accessor_of_the_wrong_type_is_refused() {
    // NORMAL as a SCALAR would trip the reader's size assertions.
    let c = Case { attrs: r#","NORMAL":4"#, accessors: r#",{"bufferView":0,"componentType":5126,"count":3,"type":"SCALAR"}"#, ..PLAIN };
    refused(&c, &good_bin(), "NORMAL");
}

#[test]
fn an_accessor_past_the_end_of_its_view_is_refused() {
    // Four normals are 48 bytes; the view (the 36 bytes of positions) is shorter.
    let c = Case { attrs: r#","NORMAL":4"#, accessors: r#",{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"}"#, ..PLAIN };
    assert!(load(&c, &good_bin()).is_err());
}

#[test]
fn an_empty_accessor_is_refused() {
    let c = Case { attrs: r#","NORMAL":4"#, accessors: r#",{"bufferView":0,"componentType":5126,"count":0,"type":"VEC3"}"#, ..PLAIN };
    assert!(load(&c, &good_bin()).is_err());
}

#[test]
fn an_index_past_the_last_vertex_is_refused() {
    refused(&PLAIN, &bin([0, 1, 3], [0; 12], &[]), "past the last vertex");
    refused(&PLAIN, &bin([0, 1, u16::MAX], [0; 12], &[]), "past the last vertex");
}

#[test]
fn a_joint_outside_the_skin_is_refused_unless_it_carries_no_weight() {
    // The skin has one joint. Vertex 1 names joint 5 with weight 1 on slot 0.
    let mut j = [0u8; 12];
    j[4] = 5;
    refused(&SKINNED, &bin([0, 1, 2], j, &[]), "joint 5 of a skin with 1");
    // Padding slots (weight 0) may hold anything: slot 1 of vertex 1.
    let mut pad = [0u8; 12];
    pad[5] = 200;
    load(&SKINNED, &bin([0, 1, 2], pad, &[])).unwrap();
}

#[test]
fn node_cycles_and_shared_children_are_refused() {
    let cycle = Case { nodes: r#"[{"mesh":0,"children":[1]},{"children":[0]}]"#, ..PLAIN };
    refused(&cycle, &good_bin(), "ancestor");
    let own = Case { nodes: r#"[{"mesh":0,"children":[0]}]"#, ..PLAIN };
    refused(&own, &good_bin(), "ancestor");
    // A cycle no scene reaches still has to go: node_transform would walk it for ever.
    let hidden = Case { nodes: r#"[{"mesh":0},{"children":[2]},{"children":[1]}]"#, ..PLAIN };
    refused(&hidden, &good_bin(), "ancestor");
    let shared = Case { nodes: r#"[{"mesh":0,"children":[1,2]},{"children":[3]},{"children":[3]},{}]"#, ..PLAIN };
    refused(&shared, &good_bin(), "more than one parent");
    // Each of these is fine as a tree.
    let tree = Case { nodes: r#"[{"mesh":0,"children":[1,2]},{"children":[3]},{},{}]"#, ..PLAIN };
    load(&tree, &good_bin()).unwrap();
}

#[test]
fn an_oversized_image_is_refused_before_it_is_decoded() {
    // Only a PNG header that claims 20000 x 20000: decoding it would ask for 1.6 GB.
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    png.extend_from_slice(&20000u32.to_be_bytes());
    png.extend_from_slice(&20000u32.to_be_bytes());
    png.extend_from_slice(&[8, 6, 0, 0, 0]);
    let c = Case {
        views: r#",{"buffer":0,"byteOffset":104,"byteLength":29}"#,
        prim: r#","material":0"#,
        extra: r#","images":[{"bufferView":4,"mimeType":"image/png"}],"textures":[{"source":0}],"materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}]"#,
        ..PLAIN
    };
    let e = load(&c, &bin([0, 1, 2], [0; 12], &png)).expect_err("oversized");
    assert!(e.contains("20000 x 20000") && e.contains(&MAX_SOURCE_IMAGE_PX.to_string()), "{e}");
}

#[test]
fn an_image_that_is_not_png_or_jpeg_is_refused() {
    let c = Case {
        views: r#",{"buffer":0,"byteOffset":104,"byteLength":8}"#,
        prim: r#","material":0"#,
        extra: r#","images":[{"bufferView":4,"mimeType":"image/png"}],"textures":[{"source":0}],"materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}]"#,
        ..PLAIN
    };
    refused(&c, &bin([0, 1, 2], [0; 12], b"GIF89a\0\0"), "PNG or JPEG");
}

struct Dir(std::path::PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("character-render-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("model")).unwrap();
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `load(path)` follows a buffer URI only inside the model's own directory.
#[test]
fn load_refuses_files_outside_the_models_directory() {
    let dir = Dir::new("uri");
    let (model, outside) = (dir.0.join("model"), dir.0.join("outside.bin"));
    std::fs::write(model.join("ok.bin"), good_bin()).unwrap();
    std::fs::create_dir_all(model.join("sub")).unwrap();
    std::fs::write(model.join("sub/deeper.bin"), good_bin()).unwrap();
    std::fs::write(&outside, good_bin()).unwrap();
    let try_uri = |uri: &str| {
        let buffer: &'static str = Box::leak(format!(r#","uri":"{uri}""#).into_boxed_str());
        std::fs::write(model.join("m.gltf"), json(&Case { buffer, ..PLAIN }, 104)).unwrap();
        CharacterAsset::load(&model.join("m.gltf"), 64).map(|_| ())
    };
    try_uri("ok.bin").unwrap();
    try_uri("sub/deeper.bin").unwrap();
    for bad in ["../outside.bin", "sub/../../outside.bin", "%2e%2e/outside.bin"] {
        let e = try_uri(bad).expect_err(bad);
        assert!(e.contains("leaves the model"), "{bad}: {e}");
    }
    let abs = outside.to_str().unwrap().to_string();
    assert!(try_uri(&abs).is_err() && try_uri(&format!("file://{abs}")).is_err());
    assert!(try_uri("file:///etc/hostname").unwrap_err().contains("refused"));
    assert!(try_uri("http://example.com/a.bin").unwrap_err().contains("refused"));
    assert!(try_uri("%ff.bin").is_err(), "invalid UTF-8 in a URI must not panic");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, model.join("link.bin")).unwrap();
        assert!(try_uri("link.bin").unwrap_err().contains("leaves the model"));
    }
    // A data URI is read in place, so a short one is the usual buffer-length error.
    assert!(try_uri("data:application/octet-stream;base64,AAAA").is_err());
}

/// What is `Send + Sync` is part of the API: a game may keep these behind an `Arc` or in a framework resource.
#[test]
fn the_asset_and_the_renderer_are_send_and_sync() {
    fn both<T: Send + Sync>() {}
    both::<CharacterAsset>();
    both::<CharacterRenderer>();
}
