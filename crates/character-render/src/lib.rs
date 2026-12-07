//! Rigged glTF characters, drawn with wgpu. See the crate README.
//!
//! CPU side: [`CharacterAsset::load`] reads meshes, base colour (factor and
//! texture), skins and animation clips; [`CharacterAsset::pose`] samples a clip
//! and returns the joint palette (one matrix per joint, model space).
//! GPU side: [`CharacterRenderer`] draws many instances of loaded assets with
//! vertex-shader skinning, toon (banded) or plain shading and an inverted-hull
//! outline, either inside a pass another renderer owns (sharing its colour and
//! depth targets) or on its own.
//!
//! Nothing here knows about any game: the caller places the characters, picks
//! the clip and time, and supplies the camera and light. The crate only draws.
//!
//! GLES 3 rules kept: no storage buffers, no `instance_index`, no dynamic
//! offsets. Joint palettes live in an `Rgba32Float` texture (one row per
//! instance, four texels per joint) read with `textureLoad`; the row is a
//! per-instance vertex attribute, so all instances of one primitive are one draw.
//!
//! Static meshes (no skin) get one rigid joint per mesh node, so there is a
//! single code path for both.

use glam::{Mat4, Quat, Vec3, Vec4};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

mod load;
pub use load::MAX_SOURCE_IMAGE_PX;
use gltf::accessor::{DataType as Ty, Dimensions as Dim};
use load::check_accessor;

// ------------------------------------------------------------------ CPU ----

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinVertex {
    pub pos: [f32; 3],
    pub nrm: [f32; 3],
    /// Normal averaged over every vertex at the same position: the outline
    /// extrudes along it so hard edges and UV seams do not open gaps.
    pub onrm: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    /// glTF `COLOR_0` (linear RGBA), multiplied into the base colour; white when absent.
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct Prim {
    pub first: u32,
    pub count: u32,
    pub material: usize,
    /// Index into [`CharacterAsset::parts`]: the mesh node this primitive belongs to.
    pub part: usize,
}

/// glTF `alphaMode`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlphaMode {
    /// Alpha ignored (the default).
    Opaque,
    /// Fragments with alpha under the cutoff are discarded; no outline.
    Mask(f32),
    /// Blended after every opaque draw, back to front by instance, without
    /// depth writes or outline.
    Blend,
}

#[derive(Clone, Debug)]
pub struct Material {
    /// The glTF material name, if any (tint slots are assigned by name).
    pub name: Option<String>,
    pub base: [f32; 4],
    pub texture: Option<usize>,
    pub double_sided: bool,
    pub alpha: AlphaMode,
    /// Which of a draw's [`CharDraw::tints`] replaces this material's base-colour
    /// factor (RGB; alpha is kept), or `None` to keep the factor. Set it with
    /// [`CharacterAsset::assign_tint_slots`] before [`CharacterRenderer::load`].
    pub tint_slot: Option<usize>,
}

/// A mesh node: the unit [`CharDraw::parts`] selects. A kit file holds one per piece.
#[derive(Clone, Debug)]
pub struct Part {
    /// The node's name (else the mesh's, else `part<k>`).
    pub name: String,
    /// The node index (for [`CharacterAsset::node_name`] and the like).
    pub node: usize,
    /// Skinned (deformed by joints) or rigid (moved by its own palette entry).
    pub skinned: bool,
}

/// How many tint slots a draw carries.
pub const TINT_SLOTS: usize = 2;

/// [`CharDraw::parts`] that selects every part.
pub const ALL_PARTS: u64 = !0;

#[derive(Clone)]
pub struct Image {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Debug)]
struct Node {
    name: Option<String>,
    parent: Option<usize>,
    t: Vec3,
    r: Quat,
    s: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Prop {
    T,
    R,
    S,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Interp {
    Step,
    Linear,
    /// Only the key values are used (tangents ignored): a shortcut.
    Cubic,
}

#[derive(Clone, Debug)]
struct Channel {
    node: usize,
    prop: Prop,
    interp: Interp,
    times: Vec<f32>,
    values: Vec<Vec4>,
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    pub duration: f32,
    channels: Vec<Channel>,
}

#[derive(Clone)]
pub struct CharacterAsset {
    pub vertices: Vec<SkinVertex>,
    pub indices: Vec<u32>,
    pub prims: Vec<Prim>,
    pub materials: Vec<Material>,
    /// Mesh nodes in draw order; a primitive's `part` indexes this.
    pub parts: Vec<Part>,
    pub images: Vec<Image>,
    nodes: Vec<Node>,
    /// Parents before children.
    order: Vec<usize>,
    /// Palette entry: (node, inverse bind). Rigid mesh nodes use identity.
    palette: Vec<(usize, Mat4)>,
    pub clips: Vec<Clip>,
    pub skinned: bool,
    /// Maps the rest pose to unit height, feet on y = 0, centred on x/z.
    pub fit: Mat4,
    /// Rest-pose extents after `fit` (x, y = 1, z).
    pub extent: Vec3,
    /// Raw rest-pose bounds before fitting (for the matrix-order check).
    pub rest_bounds: (Vec3, Vec3),
    pub raw_bounds: (Vec3, Vec3),
}

pub struct LoadStats {
    pub triangles: usize,
    pub vertices: usize,
    pub joints: usize,
    pub texture_bytes: usize,
}

fn box_down(img: &Image) -> Image {
    let (w, h) = ((img.w / 2).max(1), (img.h / 2).max(1));
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            for c in 0..4 {
                let mut s = 0u32;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let sx = (x * 2 + dx).min(img.w - 1);
                    let sy = (y * 2 + dy).min(img.h - 1);
                    s += img.rgba[((sy * img.w + sx) * 4 + c) as usize] as u32;
                }
                out[((y * w + x) * 4 + c) as usize] = ((s + 2) / 4) as u8;
            }
        }
    }
    Image { w, h, rgba: out }
}

fn to_rgba(d: &gltf::image::Data) -> Image {
    use gltf::image::Format as F;
    let n = (d.width * d.height) as usize;
    let mut rgba = Vec::with_capacity(n * 4);
    match d.format {
        F::R8G8B8A8 => rgba.extend_from_slice(&d.pixels),
        F::R8G8B8 => {
            for p in d.pixels.chunks_exact(3) {
                rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
            }
        }
        F::R8 => {
            for &p in &d.pixels {
                rgba.extend_from_slice(&[p, p, p, 255]);
            }
        }
        F::R8G8 => {
            for p in d.pixels.chunks_exact(2) {
                rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]]);
            }
        }
        _ => rgba.resize(n * 4, 255), // 16/32-bit formats: not supported
    }
    Image { w: d.width, h: d.height, rgba }
}

fn smooth_normals(pos: &[[f32; 3]], idx: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; pos.len()];
    for t in idx.chunks_exact(3) {
        let (a, b, c) = (Vec3::from(pos[t[0] as usize]), Vec3::from(pos[t[1] as usize]), Vec3::from(pos[t[2] as usize]));
        let n = (b - a).cross(c - a); // area weighted
        for &i in t {
            acc[i as usize] += n;
        }
    }
    acc.iter().map(|n| n.normalize_or(Vec3::Y).to_array()).collect()
}

impl CharacterAsset {
    /// Load a `.glb`/`.gltf`. Textures larger than `max_tex` are box-filtered down.
    ///
    /// The file is checked, not trusted: a malformed model is an `Err`, never a panic or an
    /// unbounded allocation. Buffers and images it names by URI must lie inside the file's own
    /// directory (no `..`, absolute paths, symlinks out of it, `file:` or network URIs), a
    /// base-colour image over [`MAX_SOURCE_IMAGE_PX`] a side is refused before it is decoded,
    /// accessors must fit their buffers, joint indices their skins, and the node tree must be a
    /// tree. That is validation, not authentication: a game that loads files from untrusted
    /// sources should still check a hash it already knows (see the README).
    pub fn load(path: &std::path::Path, max_tex: u32) -> Result<(CharacterAsset, LoadStats), String> {
        let (doc, buffers, images) = load::import_path(path)?;
        Self::from_gltf(doc, buffers, images, max_tex)
    }

    /// As [`load`](Self::load), from a self-contained `.glb` in memory (an Android asset): the
    /// same checks, and nothing is read from disk.
    pub fn load_bytes(glb: &[u8], max_tex: u32) -> Result<(CharacterAsset, LoadStats), String> {
        let (doc, buffers, images) = load::import_bytes(glb)?;
        Self::from_gltf(doc, buffers, images, max_tex)
    }

    fn from_gltf(doc: gltf::Document, buffers: Vec<gltf::buffer::Data>, images: Vec<gltf::image::Data>, max_tex: u32) -> Result<(CharacterAsset, LoadStats), String> {
        let get = |b: gltf::Buffer<'_>| Some(&buffers[b.index()].0[..]);

        let nodes_g: Vec<gltf::Node> = doc.nodes().collect();
        let mut nodes: Vec<Node> = nodes_g
            .iter()
            .map(|n| {
                let (t, r, s) = n.transform().decomposed();
                Node { name: n.name().map(str::to_string), parent: None, t: Vec3::from(t), r: Quat::from_array(r), s: Vec3::from(s) }
            })
            .collect();
        for n in &nodes_g {
            for c in n.children() {
                if nodes[c.index()].parent.replace(n.index()).is_some() {
                    return Err(format!("node {} has more than one parent", c.index()));
                }
            }
        }
        // No node is its own ancestor, even in a part of the file no scene reaches.
        let mut state = vec![0u8; nodes.len()]; // 0 new, 1 on the walk, 2 cleared
        for start in 0..nodes.len() {
            let (mut path, mut i) = (Vec::new(), start);
            let cycle = loop {
                match state[i] {
                    2 => break false,
                    1 => break true, // back on this walk
                    _ => {}
                }
                state[i] = 1;
                path.push(i);
                match nodes[i].parent {
                    Some(p) => i = p,
                    None => break false,
                }
            };
            if cycle {
                return Err(format!("node {i} is its own ancestor"));
            }
            path.iter().for_each(|&j| state[j] = 2);
        }
        let scene = doc.default_scene().or_else(|| doc.scenes().next()).ok_or("no scene")?;
        let mut order = Vec::new();
        let mut seen = vec![false; nodes.len()];
        let mut stack: Vec<usize> = scene.nodes().map(|n| n.index()).collect();
        while let Some(i) = stack.pop() {
            // A cycle, a node under two parents or a root that is also a child would revisit one.
            if std::mem::replace(&mut seen[i], true) {
                return Err(format!("node {i} is reached twice: the scene is not a tree"));
            }
            order.push(i);
            stack.extend(nodes_g[i].children().map(|c| c.index()));
        }

        // Palette: every skin's joints, then one rigid joint per unskinned mesh node.
        let mut palette: Vec<(usize, Mat4)> = Vec::new();
        let mut skin_base = HashMap::new();
        let mut skin_joints = HashMap::new();
        for skin in doc.skins() {
            skin_base.insert(skin.index(), palette.len());
            skin_joints.insert(skin.index(), skin.joints().count());
            if let Some(acc) = skin.inverse_bind_matrices() {
                check_accessor(&format!("skin {}: inverse bind matrices", skin.index()), &acc, &[Dim::Mat4], &[Ty::F32])?;
            }
            let ibm: Vec<Mat4> = skin
                .reader(get)
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_default();
            for (k, j) in skin.joints().enumerate() {
                palette.push((j.index(), ibm.get(k).copied().unwrap_or(Mat4::IDENTITY)));
            }
        }

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut prims = Vec::new();
        let mut parts = Vec::new();
        let mut raw_min = Vec3::splat(f32::MAX);
        let mut raw_max = Vec3::splat(f32::MIN);
        for &ni in &order {
            let node = &nodes_g[ni];
            let Some(mesh) = node.mesh() else { continue };
            let (base_joint, skinned) = match node.skin() {
                Some(s) => (skin_base[&s.index()], true),
                None => {
                    palette.push((ni, Mat4::IDENTITY));
                    (palette.len() - 1, false)
                }
            };
            // Vertices name their joint with a u16.
            if palette.len() > u16::MAX as usize {
                return Err(format!("more than {} joints", u16::MAX));
            }
            let joint_count = node.skin().map_or(1, |s| skin_joints[&s.index()]);
            let part = parts.len();
            let name = node.name().or(mesh.name()).map(str::to_string).unwrap_or_else(|| format!("part{part}"));
            parts.push(Part { name, node: ni, skinned });
            for p in mesh.primitives() {
                if p.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                // Each attribute is checked against its buffer and read at its expected type; a
                // present attribute must have as many elements as POSITION.
                let what = |a: &str| format!("mesh {} primitive {}: {a}", mesh.index(), p.index());
                let Some(pos_acc) = p.get(&gltf::Semantic::Positions) else { continue };
                check_accessor(&what("POSITION"), &pos_acc, &[Dim::Vec3], &[Ty::F32])?;
                let r = p.reader(get);
                let pos: Vec<[f32; 3]> = r.read_positions().ok_or_else(|| what("POSITION cannot be read"))?.collect();
                if pos.iter().any(|q| !q.iter().all(|c| c.is_finite())) {
                    return Err(what("POSITION is not finite"));
                }
                let same = |a: &str, n: usize| if n == pos.len() { Ok(()) } else { Err(what(&format!("{a} has {n} elements, POSITION has {}", pos.len()))) };
                let local_idx: Vec<u32> = match p.indices() {
                    Some(acc) => {
                        check_accessor(&what("indices"), &acc, &[Dim::Scalar], &[Ty::U8, Ty::U16, Ty::U32])?;
                        let mut idx: Vec<u32> = r.read_indices().ok_or_else(|| what("indices cannot be read"))?.into_u32().collect();
                        idx.truncate(idx.len() / 3 * 3);
                        if idx.iter().any(|&i| i as usize >= pos.len()) {
                            return Err(what("an index is past the last vertex"));
                        }
                        idx
                    }
                    None => (0..(pos.len() / 3 * 3) as u32).collect(),
                };
                let nrm: Vec<[f32; 3]> = match p.get(&gltf::Semantic::Normals) {
                    Some(acc) => {
                        check_accessor(&what("NORMAL"), &acc, &[Dim::Vec3], &[Ty::F32])?;
                        let n: Vec<[f32; 3]> = r.read_normals().ok_or_else(|| what("NORMAL cannot be read"))?.collect();
                        same("NORMAL", n.len())?;
                        n
                    }
                    None => smooth_normals(&pos, &local_idx),
                };
                let uv: Vec<[f32; 2]> = match p.get(&gltf::Semantic::TexCoords(0)) {
                    Some(acc) => {
                        check_accessor(&what("TEXCOORD_0"), &acc, &[Dim::Vec2], &[Ty::F32, Ty::U8, Ty::U16])?;
                        let t: Vec<[f32; 2]> = r.read_tex_coords(0).ok_or_else(|| what("TEXCOORD_0 cannot be read"))?.into_f32().collect();
                        same("TEXCOORD_0", t.len())?;
                        t
                    }
                    None => vec![[0.0; 2]; pos.len()],
                };
                let col: Vec<[f32; 4]> = match p.get(&gltf::Semantic::Colors(0)) {
                    Some(acc) => {
                        check_accessor(&what("COLOR_0"), &acc, &[Dim::Vec3, Dim::Vec4], &[Ty::F32, Ty::U8, Ty::U16])?;
                        let c: Vec<[f32; 4]> = r.read_colors(0).ok_or_else(|| what("COLOR_0 cannot be read"))?.into_rgba_f32().collect();
                        same("COLOR_0", c.len())?;
                        c
                    }
                    None => vec![[1.0; 4]; pos.len()],
                };
                let (jn, wt): (Vec<[u16; 4]>, Vec<[f32; 4]>) = if skinned {
                    let jn = match p.get(&gltf::Semantic::Joints(0)) {
                        Some(acc) => {
                            check_accessor(&what("JOINTS_0"), &acc, &[Dim::Vec4], &[Ty::U8, Ty::U16])?;
                            let j: Vec<[u16; 4]> = r.read_joints(0).ok_or_else(|| what("JOINTS_0 cannot be read"))?.into_u16().collect();
                            same("JOINTS_0", j.len())?;
                            j
                        }
                        None => vec![[0; 4]; pos.len()],
                    };
                    let wt = match p.get(&gltf::Semantic::Weights(0)) {
                        Some(acc) => {
                            check_accessor(&what("WEIGHTS_0"), &acc, &[Dim::Vec4], &[Ty::F32, Ty::U8, Ty::U16])?;
                            let w: Vec<[f32; 4]> = r.read_weights(0).ok_or_else(|| what("WEIGHTS_0 cannot be read"))?.into_f32().collect();
                            same("WEIGHTS_0", w.len())?;
                            w
                        }
                        None => vec![[1.0, 0.0, 0.0, 0.0]; pos.len()],
                    };
                    (jn, wt)
                } else {
                    (vec![[0; 4]; pos.len()], vec![[1.0, 0.0, 0.0, 0.0]; pos.len()])
                };
                // A joint index must lie inside the skin. Past it is harmless only where the weight is
                // zero (padding), and then it is pointed at the skin's first joint.
                let mut jn = jn;
                for (j, w) in jn.iter_mut().zip(&wt) {
                    for k in 0..4 {
                        if j[k] as usize >= joint_count {
                            if w[k] > 0.0 {
                                return Err(what(&format!("a vertex uses joint {} of a skin with {joint_count}", j[k])));
                            }
                            j[k] = 0;
                        }
                    }
                }
                for q in &pos {
                    raw_min = raw_min.min(Vec3::from(*q));
                    raw_max = raw_max.max(Vec3::from(*q));
                }
                let v0 = vertices.len() as u32;
                for i in 0..pos.len() {
                    let j = jn[i].map(|x| (x as usize + base_joint) as u16);
                    let w = wt[i];
                    let sum = (w[0] + w[1] + w[2] + w[3]).max(1e-6);
                    vertices.push(SkinVertex {
                        pos: pos[i],
                        nrm: nrm[i],
                        onrm: nrm[i],
                        uv: uv[i],
                        joints: j,
                        weights: w.map(|x| x / sum),
                        color: col[i],
                    });
                }
                let first = indices.len() as u32;
                indices.extend(local_idx.iter().map(|i| i + v0));
                prims.push(Prim { first, count: local_idx.len() as u32, material: p.material().index().unwrap_or(0), part });
            }
        }
        if vertices.is_empty() {
            return Err("no triangle meshes".into());
        }

        // Outline normals: average over vertices sharing a position.
        let ext = (raw_max - raw_min).max_element().max(1e-6);
        let q = |p: [f32; 3]| -> [i64; 3] { p.map(|c| (c / ext * 20000.0).round() as i64) };
        let mut weld: HashMap<[i64; 3], Vec3> = HashMap::new();
        for v in &vertices {
            *weld.entry(q(v.pos)).or_insert(Vec3::ZERO) += Vec3::from(v.nrm);
        }
        for v in &mut vertices {
            v.onrm = weld[&q(v.pos)].normalize_or(Vec3::from(v.nrm)).to_array();
        }

        let mut materials: Vec<Material> = doc
            .materials()
            .map(|m| {
                let pbr = m.pbr_metallic_roughness();
                let alpha = match m.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                    gltf::material::AlphaMode::Mask => AlphaMode::Mask(m.alpha_cutoff().unwrap_or(0.5)),
                    gltf::material::AlphaMode::Blend => AlphaMode::Blend,
                };
                Material {
                    name: m.name().map(str::to_string),
                    base: pbr.base_color_factor(),
                    texture: pbr.base_color_texture().map(|t| t.texture().source().index()),
                    double_sided: m.double_sided(),
                    alpha,
                    tint_slot: None,
                }
            })
            .collect();
        if materials.is_empty() {
            materials.push(Material { name: None, base: [0.8, 0.8, 0.8, 1.0], texture: None, double_sided: false, alpha: AlphaMode::Opaque, tint_slot: None });
        }
        // Only base-colour images are decoded into RGBA and uploaded; the others
        // (normal, metal/rough, emissive) are unused.
        let used: Vec<bool> = (0..images.len()).map(|i| materials.iter().any(|m| m.texture == Some(i))).collect();
        let mut texture_bytes = 0;
        let mut imgs = Vec::new();
        for (i, d) in images.iter().enumerate() {
            if !used[i] {
                imgs.push(Image { w: 1, h: 1, rgba: vec![255; 4] });
                continue;
            }
            let mut im = to_rgba(d);
            while im.w > max_tex.max(1) || im.h > max_tex {
                im = box_down(&im);
            }
            texture_bytes += im.rgba.len() * 4 / 3; // with mips
            imgs.push(im);
        }

        let clips = doc
            .animations()
            .enumerate()
            .map(|(k, a)| {
                let mut channels = Vec::new();
                let mut duration: f32 = 0.0;
                for ch in a.channels() {
                    // Morph weights are unsupported; the rest are checked before they are read.
                    let rotation = match ch.target().property() {
                        gltf::animation::Property::Rotation => true,
                        gltf::animation::Property::Translation | gltf::animation::Property::Scale => false,
                        _ => continue,
                    };
                    let what = |s: &str| format!("animation {k} channel {}: {s}", ch.index());
                    check_accessor(&what("times"), &ch.sampler().input(), &[Dim::Scalar], &[Ty::F32])?;
                    if rotation {
                        check_accessor(&what("rotations"), &ch.sampler().output(), &[Dim::Vec4], &[Ty::F32, Ty::I8, Ty::U8, Ty::I16, Ty::U16])?;
                    } else {
                        check_accessor(&what("values"), &ch.sampler().output(), &[Dim::Vec3], &[Ty::F32])?;
                    }
                    let r = ch.reader(get);
                    let times: Vec<f32> = match r.read_inputs() {
                        Some(it) => it.collect(),
                        None => continue,
                    };
                    if times.iter().any(|t| !t.is_finite()) {
                        return Err(what("a keyframe time is not finite"));
                    }
                    use gltf::animation::util::ReadOutputs as O;
                    let (prop, values): (Prop, Vec<Vec4>) = match r.read_outputs() {
                        Some(O::Translations(it)) => (Prop::T, it.map(|v| Vec3::from(v).extend(0.0)).collect()),
                        Some(O::Scales(it)) => (Prop::S, it.map(|v| Vec3::from(v).extend(0.0)).collect()),
                        Some(O::Rotations(it)) => (Prop::R, it.into_f32().map(Vec4::from).collect()),
                        _ => continue, // morph weights: unsupported
                    };
                    let interp = match ch.sampler().interpolation() {
                        gltf::animation::Interpolation::Step => Interp::Step,
                        gltf::animation::Interpolation::Linear => Interp::Linear,
                        gltf::animation::Interpolation::CubicSpline => Interp::Cubic,
                    };
                    let values = if interp == Interp::Cubic { values.chunks_exact(3).map(|c| c[1]).collect() } else { values };
                    duration = duration.max(times.last().copied().unwrap_or(0.0));
                    channels.push(Channel { node: ch.target().node().index(), prop, interp, times, values });
                }
                Ok(Clip { name: a.name().map(str::to_string).unwrap_or_else(|| format!("clip{k}")), duration: duration.max(1e-3), channels })
            })
            .collect::<Result<Vec<_>, String>>()?;

        let skinned = doc.skins().next().is_some();
        let mut asset = CharacterAsset {
            vertices,
            indices,
            prims,
            materials,
            parts,
            images: imgs,
            nodes,
            order,
            palette,
            clips,
            skinned,
            fit: Mat4::IDENTITY,
            extent: Vec3::ONE,
            rest_bounds: (Vec3::ZERO, Vec3::ZERO),
            raw_bounds: (raw_min, raw_max),
        };
        asset.compute_fit();
        let stats = LoadStats { triangles: asset.indices.len() / 3, vertices: asset.vertices.len(), joints: asset.palette.len(), texture_bytes };
        Ok((asset, stats))
    }

    /// Skin the vertices on the CPU with the rest pose and fit the result.
    fn compute_fit(&mut self) {
        let mut pal = Vec::new();
        self.pose(None, 0.0, &mut pal);
        let mut mn = Vec3::splat(f32::MAX);
        let mut mx = Vec3::splat(f32::MIN);
        for v in &self.vertices {
            let mut m = Mat4::ZERO;
            for k in 0..4 {
                m += pal[v.joints[k] as usize] * v.weights[k];
            }
            let p = m.transform_point3(Vec3::from(v.pos));
            mn = mn.min(p);
            mx = mx.max(p);
        }
        self.rest_bounds = (mn, mx);
        let h = (mx.y - mn.y).max(1e-6);
        let c = (mn + mx) * 0.5;
        self.fit = Mat4::from_scale(Vec3::splat(1.0 / h)) * Mat4::from_translation(Vec3::new(-c.x, -mn.y, -c.z));
        self.extent = (mx - mn) / h;
    }

    pub fn joint_count(&self) -> usize {
        self.palette.len()
    }

    pub fn clip_index(&self, sel: &str) -> Option<usize> {
        sel.parse::<usize>().ok().filter(|&i| i < self.clips.len()).or_else(|| self.clips.iter().position(|c| c.name.eq_ignore_ascii_case(sel)))
    }

    /// Model-space position of the node called `name` in the authored rest
    /// pose (for a joint: where its bone starts), the space [`Self::rest_bounds`] is in.
    pub fn node_rest_position(&self, name: &str) -> Option<Vec3> {
        let target = self.nodes.iter().position(|n| n.name.as_deref() == Some(name))?;
        let mut global = vec![Mat4::IDENTITY; self.nodes.len()];
        for &i in &self.order {
            let n = &self.nodes[i];
            let m = Mat4::from_scale_rotation_translation(n.s, n.r, n.t);
            global[i] = match n.parent {
                Some(p) => global[p] * m,
                None => m,
            };
        }
        Some(global[target].w_axis.truncate())
    }

    /// Joint palette for `clip` at time `t` (looped). `None` = the authored rest pose.
    /// The whole chain in one call: [`sample`](Self::sample), [`model_space`](Self::model_space),
    /// [`palette_from`](Self::palette_from).
    pub fn pose(&self, clip: Option<usize>, t: f32, out: &mut Vec<Mat4>) {
        let mut local = Pose::default();
        self.sample(clip, t, &mut local);
        let mut global = Vec::new();
        self.model_space(&local, &mut global);
        self.palette_from(&global, out);
    }

    /// Copy `other`'s clips into this asset, matching each channel's node by
    /// name; channels on nodes this asset lacks (or unnamed ones) are dropped.
    /// For clips exported in a second file with the same skeleton (that file
    /// must still hold a mesh to load). Returns how many clips were added.
    pub fn add_clips_from(&mut self, other: &CharacterAsset) -> usize {
        let map: Vec<Option<usize>> = other.nodes.iter().map(|n| n.name.as_deref().and_then(|nm| self.node_index(nm))).collect();
        let before = self.clips.len();
        for c in &other.clips {
            let channels = c.channels.iter().filter_map(|ch| map[ch.node].map(|node| Channel { node, ..ch.clone() })).collect();
            self.clips.push(Clip { name: c.name.clone(), duration: c.duration, channels });
        }
        self.clips.len() - before
    }

    /// The authored rest pose: every node's own translation, rotation and scale.
    pub fn rest_pose(&self) -> Pose {
        Pose { local: self.nodes.iter().map(|n| (n.t, n.r, n.s)).collect() }
    }

    /// Local transforms of every node for `clip` at time `t` seconds (looped);
    /// `None` is the rest pose. Nodes the clip does not animate keep their rest values.
    pub fn sample(&self, clip: Option<usize>, t: f32, out: &mut Pose) {
        out.local.clear();
        out.local.extend(self.nodes.iter().map(|n| (n.t, n.r, n.s)));
        if let Some(c) = clip.and_then(|c| self.clips.get(c)) {
            let t = t.rem_euclid(c.duration);
            for ch in &c.channels {
                let v = sample(ch, t);
                let l = &mut out.local[ch.node];
                match ch.prop {
                    Prop::T => l.0 = v.truncate(),
                    Prop::S => l.2 = v.truncate(),
                    Prop::R => l.1 = Quat::from_vec4(v).normalize(),
                }
            }
        }
    }

    /// Model-space transform of every node (indexed by node) under `pose`:
    /// the asset's own glTF space, before [`fit`](Self::fit) and any instance matrix.
    pub fn model_space(&self, pose: &Pose, out: &mut Vec<Mat4>) {
        out.clear();
        out.resize(self.nodes.len(), Mat4::IDENTITY);
        for &i in &self.order {
            let (t, r, s) = pose.local.get(i).copied().unwrap_or((self.nodes[i].t, self.nodes[i].r, self.nodes[i].s));
            let m = Mat4::from_scale_rotation_translation(s, r, t);
            out[i] = match self.nodes[i].parent {
                Some(p) => out[p] * m,
                None => m,
            };
        }
    }

    /// The joint palette (what [`CharDraw::palette`] takes) from the model-space
    /// node transforms of [`model_space`](Self::model_space).
    pub fn palette_from(&self, model_space: &[Mat4], out: &mut Vec<Mat4>) {
        out.clear();
        out.extend(self.palette.iter().map(|(n, ibm)| model_space[*n] * *ibm));
    }

    /// Model-space transform of one node under `pose`. For many nodes, or a node
    /// and the palette, call [`model_space`](Self::model_space) once instead.
    pub fn node_transform(&self, pose: &Pose, node: usize) -> Mat4 {
        let mut chain = Vec::new();
        let mut n = Some(node);
        while let Some(i) = n {
            chain.push(i);
            n = self.nodes[i].parent;
        }
        let mut m = Mat4::IDENTITY;
        for (k, &i) in chain.iter().rev().enumerate() {
            let (t, r, s) = pose.local[i];
            let l = Mat4::from_scale_rotation_translation(s, r, t);
            m = if k == 0 { l } else { m * l };
        }
        m
    }

    /// The node called `name`, for [`Pose`] overrides and [`node_transform`](Self::node_transform).
    pub fn node_index(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.name.as_deref() == Some(name))
    }

    pub fn node_name(&self, node: usize) -> Option<&str> {
        self.nodes.get(node).and_then(|n| n.name.as_deref())
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// The node's parent, if it has one.
    pub fn node_parent(&self, node: usize) -> Option<usize> {
        self.nodes.get(node).and_then(|n| n.parent)
    }

    /// The part (mesh node) called `name`.
    pub fn part_index(&self, name: &str) -> Option<usize> {
        self.parts.iter().position(|p| p.name == name)
    }

    /// A [`CharDraw::parts`] mask selecting the named parts. Unknown names are
    /// skipped; check with [`part_index`](Self::part_index) if that matters. Only
    /// the first 64 parts can be left out: any part past 64 is always drawn.
    pub fn part_mask(&self, names: &[&str]) -> u64 {
        names.iter().filter_map(|n| self.part_index(n)).filter(|&i| i < 64).fold(0, |m, i| m | 1 << i)
    }

    /// Give materials a tint slot by name: `slot(name)` returns the slot
    /// (below [`TINT_SLOTS`]) or `None` to leave the material untinted. Materials
    /// without a name are never tinted. Call before [`CharacterRenderer::load`];
    /// returns how many materials got a slot.
    pub fn assign_tint_slots(&mut self, slot: impl Fn(&str) -> Option<usize>) -> usize {
        let mut n = 0;
        for m in &mut self.materials {
            m.tint_slot = m.name.as_deref().and_then(&slot).filter(|&s| s < TINT_SLOTS);
            n += m.tint_slot.is_some() as usize;
        }
        n
    }

    /// Drive this asset (a kit: rigid pieces and skinned pieces such as a scarf)
    /// from `host`'s pose, so one draw of it with the host's instance matrix
    /// follows the host's animated bones. See [`Attachment`] for the matching rules.
    /// `anchors` names a host node for rigid parts: (part name, host node name).
    pub fn attach_to(&self, host: &CharacterAsset, anchors: &[(&str, &str)]) -> Attachment {
        let mut src = Vec::with_capacity(self.palette.len());
        let mut unmatched = Vec::new();
        let mut rest = Vec::new();
        self.model_space(&self.rest_pose(), &mut rest);
        let rigid: HashMap<usize, &Part> = self.parts.iter().filter(|p| !p.skinned).map(|p| (p.node, p)).collect();
        for &(n, ibm) in &self.palette {
            let name = self.nodes[n].name.as_deref();
            let own = AttachSrc::Own(rest[n] * ibm);
            let s = match rigid.get(&n) {
                // A rigid piece: its own transform, in its anchor's (or parent's) space.
                Some(part) => {
                    let nd = &self.nodes[n];
                    let local = Mat4::from_scale_rotation_translation(nd.s, nd.r, nd.t);
                    let anchor = anchors.iter().find(|(p, _)| *p == part.name).map(|(_, a)| *a).or_else(|| nd.parent.and_then(|p| self.nodes[p].name.as_deref()));
                    match anchor.and_then(|a| host.node_index(a)) {
                        Some(h) => AttachSrc::Host(h, local),
                        None => {
                            unmatched.push(part.name.clone());
                            own
                        }
                    }
                }
                // A skin joint: the host's node of the same name, this asset's inverse bind.
                None => match name.and_then(|nm| host.node_index(nm)) {
                    Some(h) => AttachSrc::Host(h, ibm),
                    None => {
                        unmatched.push(name.unwrap_or("?").to_string());
                        own
                    }
                },
            };
            src.push(s);
        }
        Attachment { src, unmatched }
    }

    /// A flat disc on y = 0 (one rigid joint, untextured): the ground plane.
    pub fn ground_disc(radius: f32, color: [f32; 3]) -> CharacterAsset {
        let seg = 48;
        let mut vertices = vec![SkinVertex { pos: [0.0; 3], nrm: [0.0, 1.0, 0.0], onrm: [0.0, 1.0, 0.0], uv: [0.0; 2], joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0], color: [1.0; 4] }];
        let mut indices = Vec::new();
        for i in 0..seg {
            let a = i as f32 / seg as f32 * std::f32::consts::TAU;
            vertices.push(SkinVertex { pos: [radius * a.cos(), 0.0, radius * a.sin()], ..vertices[0] });
            let (b, c) = (1 + i, 1 + (i + 1) % seg);
            indices.extend_from_slice(&[0, c, b]);
        }
        let count = indices.len() as u32;
        CharacterAsset {
            vertices,
            indices,
            prims: vec![Prim { first: 0, count, material: 0, part: 0 }],
            materials: vec![Material { name: None, base: [color[0], color[1], color[2], 1.0], texture: None, double_sided: false, alpha: AlphaMode::Opaque, tint_slot: None }],
            parts: vec![Part { name: "ground".into(), node: 0, skinned: false }],
            images: Vec::new(),
            nodes: vec![Node { name: None, parent: None, t: Vec3::ZERO, r: Quat::IDENTITY, s: Vec3::ONE }],
            order: vec![0],
            palette: vec![(0, Mat4::IDENTITY)],
            clips: Vec::new(),
            skinned: false,
            fit: Mat4::IDENTITY,
            extent: Vec3::new(2.0 * radius, 0.0, 2.0 * radius),
            rest_bounds: (Vec3::ZERO, Vec3::ZERO),
            raw_bounds: (Vec3::ZERO, Vec3::ZERO),
        }
    }
}

/// Local (parent-relative) translation, rotation and scale of every node of
/// one asset: a clip sampled at a time ([`CharacterAsset::sample`]), then
/// optionally blended with another and given game-driven rotations, then turned
/// into a palette ([`CharacterAsset::model_space`], [`CharacterAsset::palette_from`]).
/// Indexed by node ([`CharacterAsset::node_index`]).
#[derive(Clone, Debug, Default)]
pub struct Pose {
    local: Vec<(Vec3, Quat, Vec3)>,
}

impl Pose {
    pub fn len(&self) -> usize {
        self.local.len()
    }

    pub fn is_empty(&self) -> bool {
        self.local.is_empty()
    }

    /// Move this pose towards `other` by `w` (0 keeps this pose, 1 gives `other`):
    /// translation and scale linearly, rotation by the shorter slerp. For a
    /// crossfade, sample the outgoing and incoming clips and blend by the fade.
    /// Both must come from the same asset.
    pub fn blend(&mut self, other: &Pose, w: f32) {
        let w = w.clamp(0.0, 1.0);
        for (a, b) in self.local.iter_mut().zip(&other.local) {
            a.0 = a.0.lerp(b.0, w);
            a.2 = a.2.lerp(b.2, w);
            let rb = if a.1.dot(b.1) < 0.0 { -b.1 } else { b.1 };
            a.1 = a.1.slerp(rb, w).normalize();
        }
    }

    /// Add a rotation to `node` on top of what the clip gave it, in the node's
    /// own local axes (applied after the clip's rotation): the game's neck and
    /// head turns. Repeated calls accumulate.
    pub fn rotate(&mut self, node: usize, q: Quat) {
        if let Some(l) = self.local.get_mut(node) {
            l.1 = (l.1 * q).normalize();
        }
    }

    /// Exaggerate `node`'s turn away from `rest` by `k` (1 leaves it as it is, 2 doubles the
    /// angle between the rest rotation and the posed one): a longer swing for the same clip.
    pub fn exaggerate(&mut self, rest: &Pose, node: usize, k: f32) {
        if let (Some(l), Some(r)) = (self.local.get_mut(node), rest.local.get(node)) {
            let delta = r.1.inverse() * l.1;
            let (axis, mut angle) = delta.to_axis_angle();
            if angle > std::f32::consts::PI {
                angle -= std::f32::consts::TAU;
            }
            l.1 = (r.1 * Quat::from_axis_angle(axis, angle * k)).normalize();
        }
    }

    /// Replace `node`'s local rotation outright.
    pub fn set_rotation(&mut self, node: usize, q: Quat) {
        if let Some(l) = self.local.get_mut(node) {
            l.1 = q.normalize();
        }
    }

    /// Replace `node`'s local translation.
    pub fn set_translation(&mut self, node: usize, t: Vec3) {
        if let Some(l) = self.local.get_mut(node) {
            l.0 = t;
        }
    }

    /// `node`'s local (translation, rotation, scale).
    pub fn local(&self, node: usize) -> Option<(Vec3, Quat, Vec3)> {
        self.local.get(node).copied()
    }
}

#[derive(Clone, Debug)]
enum AttachSrc {
    /// host model-space node transform times this matrix
    Host(usize, Mat4),
    /// a fixed matrix (unmatched: the attached asset's own rest pose)
    Own(Mat4),
}

/// Built once by [`CharacterAsset::attach_to`]: how an attached asset's palette
/// is made from its host's pose. Per palette entry of the attached asset:
///
/// - a **skin joint** takes the host node with the same name, times the
///   attached asset's own inverse bind matrix. So a skinned piece (a scarf)
///   must be bound to a skeleton with the host's joint names and rest pose
///   (the same bind), including any parents above the root joint;
/// - a **rigid part** (an unskinned mesh node) takes a host node times the
///   part's own local transform: the anchor named for the part in `anchors`,
///   else the host node named like the part's parent in its own file. So a
///   rigid piece is authored in its anchor's local space, either at the file's
///   root (and named in `anchors`) or under an empty named like the anchor;
/// - anything unmatched keeps the attached asset's own rest pose and is listed
///   in [`unmatched`](Self::unmatched).
#[derive(Clone, Debug)]
pub struct Attachment {
    src: Vec<AttachSrc>,
    /// Joints and rigid parts that found no host node.
    pub unmatched: Vec<String>,
}

impl Attachment {
    /// The attached asset's palette for a host pose, from the host's
    /// [`CharacterAsset::model_space`]. Draw it with the host's instance matrix.
    pub fn palette(&self, host_model_space: &[Mat4], out: &mut Vec<Mat4>) {
        out.clear();
        out.extend(self.src.iter().map(|s| match *s {
            AttachSrc::Host(h, m) => host_model_space.get(h).map_or(m, |g| *g * m),
            AttachSrc::Own(m) => m,
        }));
    }
}

fn sample(ch: &Channel, t: f32) -> Vec4 {
    let n = ch.times.len().min(ch.values.len());
    if n == 0 {
        return Vec4::ZERO;
    }
    let k = ch.times[..n].partition_point(|&x| x <= t);
    if k == 0 {
        return ch.values[0];
    }
    if k >= n {
        return ch.values[n - 1];
    }
    let (a, b) = (ch.values[k - 1], ch.values[k]);
    if ch.interp == Interp::Step {
        return a;
    }
    let f = ((t - ch.times[k - 1]) / (ch.times[k] - ch.times[k - 1]).max(1e-6)).clamp(0.0, 1.0);
    if ch.prop == Prop::R {
        Vec4::from(Quat::from_vec4(a).slerp(Quat::from_vec4(b), f))
    } else {
        a.lerp(b, f)
    }
}

// ------------------------------------------------------------------ GPU ----

const JOINT_TEX_W: u32 = 4 * 256; // up to 256 joints per character
const MAX_INST: u32 = 256; // default rows of the joint texture

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    amb_sky: [f32; 4],
    amb_ground: [f32; 4],
    /// x: 1 toon, 0 plain; y: outline width in px; z, w: target size.
    params: [f32; 4],
    outline: [f32; 4],
    /// rgb fog colour (linear), w fog density (0: none).
    fog: [f32; 4],
    /// x: 1 = write gamma-encoded colour (a Unorm target), 0 = linear (an sRGB target);
    /// y: sky rim strength (toon).
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Inst {
    m: [[f32; 4]; 4],
    /// rgb tint slot 0 (linear), w = joint texture row.
    tint: [f32; 4],
    /// rgb tint slot 1 (linear), w unused.
    tint1: [f32; 4],
}

/// A material's uniform: base-colour factor (RGB 1 when a tint slot replaces
/// it) and x = tint slot (-1: none), y = alpha cutoff.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MatU {
    base: [f32; 4],
    info: [f32; 4],
}

/// Look settings.
#[derive(Clone, Copy, Debug)]
pub struct CharLook {
    pub toon: bool,
    /// Outline width in pixels at a 720 px tall target (scaled with the target
    /// height, never under 1 px so it holds in the mirror and at distance).
    pub outline_px: f32,
    pub outline_color: [f32; 3],
    /// Toon only: strength of a sky-lit rim on the shaded side of the
    /// silhouette (0: none), so a figure separates from a dark or busy
    /// backdrop at range. It fades in from 8 to 25 m from the camera.
    pub sky_rim: f32,
}

impl Default for CharLook {
    fn default() -> Self {
        CharLook { toon: true, outline_px: 2.0, outline_color: [0.004, 0.003, 0.005], sky_rim: 0.0 }
    }
}

/// One view of the frame (a camera and the light it sees). Colours are linear RGB.
#[derive(Clone, Copy, Debug)]
pub struct CharView {
    pub view_proj: Mat4,
    pub cam_pos: Vec3,
    /// Towards the sun.
    pub sun_dir: Vec3,
    pub sun_color: [f32; 3],
    pub amb_sky: [f32; 3],
    pub amb_ground: [f32; 3],
    pub fog_color: [f32; 3],
    /// Exponential fog density per metre (0: no fog).
    pub fog_density: f32,
    /// Size of the target in pixels (the outline width follows its height).
    pub target_px: (u32, u32),
    /// The target stores gamma-encoded values in a Unorm format: encode in the shader.
    pub encode_gamma: bool,
}

impl CharView {
    /// The viewer's light: a warm sun, cool sky, no fog, linear output.
    pub fn studio(view_proj: Mat4, cam_pos: Vec3, sun_dir: Vec3, target_px: (u32, u32)) -> CharView {
        CharView {
            view_proj,
            cam_pos,
            sun_dir,
            sun_color: [1.25, 1.15, 1.0],
            amb_sky: [0.42, 0.48, 0.62],
            amb_ground: [0.30, 0.26, 0.20],
            fog_color: [0.0; 3],
            fog_density: 0.0,
            target_px,
            encode_gamma: false,
        }
    }
}

/// One instance to draw this frame.
pub struct CharDraw<'a> {
    pub asset: usize,
    /// Asset model space to world (usually your placement times [`CharacterAsset::fit`]).
    pub model: Mat4,
    /// Linear RGB per tint slot. A material with a slot
    /// ([`CharacterAsset::assign_tint_slots`]) uses its slot's colour in place
    /// of its base-colour factor; other materials ignore these.
    pub tints: [[f32; 3]; TINT_SLOTS],
    /// Joint palette, from [`CharacterAsset::pose`] or [`CharacterAsset::palette_from`]
    /// (or [`Attachment::palette`] for a kit).
    pub palette: &'a [Mat4],
    pub outline: bool,
    /// Which parts to draw: bit k is [`CharacterAsset::parts`]`[k]` ([`CharacterAsset::part_mask`]).
    /// [`ALL_PARTS`] draws everything.
    pub parts: u64,
}

impl<'a> CharDraw<'a> {
    /// Every part, outlined, white tints.
    pub fn new(asset: usize, model: Mat4, palette: &'a [Mat4]) -> CharDraw<'a> {
        CharDraw { asset, model, tints: [[1.0; 3]; TINT_SLOTS], palette, outline: true, parts: ALL_PARTS }
    }
}

struct GpuPrim {
    first: u32,
    count: u32,
    double_sided: bool,
    alpha: AlphaMode,
    part: usize,
    bg: wgpu::BindGroup,
}

impl GpuPrim {
    fn selected(&self, parts: u64) -> bool {
        self.part >= 64 || parts >> self.part & 1 == 1
    }
}

struct GpuAsset {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    prims: Vec<GpuPrim>,
}

struct Pipes {
    samples: u32,
    lit: wgpu::RenderPipeline,
    lit_ds: wgpu::RenderPipeline,
    mask: wgpu::RenderPipeline,
    mask_ds: wgpu::RenderPipeline,
    blend: wgpu::RenderPipeline,
    blend_ds: wgpu::RenderPipeline,
    outline: wgpu::RenderPipeline,
}

/// A run of adjacent instances of one asset with the same outline and parts:
/// one draw per primitive.
struct Run {
    asset: usize,
    outline: bool,
    parts: u64,
    first: u32,
    end: u32,
}

/// Offscreen targets for [`CharacterRenderer::render`] (the standalone path).
struct Targets {
    size: (u32, u32),
    samples: u32,
    msaa: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
}

/// Draws skinned characters, either into a render pass someone else owns
/// ([`prepare`](Self::prepare), [`set_view`](Self::set_view), [`draw`](Self::draw)),
/// sharing its colour and depth targets, or on its own ([`render`](Self::render)).
pub struct CharacterRenderer {
    format: wgpu::TextureFormat,
    depth_format: wgpu::TextureFormat,
    /// Depth runs 1 at the near plane to 0 at the far plane (see
    /// [`set_reversed_depth`](Self::set_reversed_depth)).
    reversed_depth: bool,
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
    pipes: Vec<Pipes>,
    /// One uniform buffer and bind group per view: every `write_buffer` lands
    /// before any pass of the submit runs, so views cannot share one.
    globals: Vec<wgpu::Buffer>,
    bg0: Vec<wgpu::BindGroup>,
    joint_tex: wgpu::Texture,
    mat_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white: wgpu::TextureView,
    inst: wgpu::Buffer,
    /// Joint texture rows and instance slots: the most instances per frame.
    capacity: u32,
    assets: Vec<GpuAsset>,
    runs: Vec<Run>,
    /// This frame's instance origins (for sorting blended primitives).
    inst_pos: Vec<Vec3>,
    /// Each view's camera position, kept for the back-to-front sort.
    view_cam: Vec<Vec3>,
    targets: Option<Targets>,
    pub look: CharLook,
    joint_scratch: Vec<f32>,
    /// Draw calls and triangles of the last [`render`](Self::render).
    pub last_stats: (u32, u64),
}

fn vlayout() -> [wgpu::VertexBufferLayout<'static>; 2] {
    // 13 of the 16 attributes GLES 3 guarantees.
    const V: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2, 4 => Uint16x4, 5 => Float32x4, 11 => Float32x4];
    const I: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4, 12 => Float32x4];
    [
        wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<SkinVertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &V },
        wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Inst>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &I },
    ]
}

fn mips(img: &Image) -> Vec<Image> {
    let mut v = vec![img.clone()];
    while v.last().unwrap().w > 1 || v.last().unwrap().h > 1 {
        let n = box_down(v.last().unwrap());
        v.push(n);
    }
    v
}

impl CharacterRenderer {
    /// `format` and `depth_format` are those of the passes it will draw into;
    /// `views` is how many differently-placed cameras a frame may use (main, mirror, ...).
    /// Room for [`Self::MAX_INSTANCES`] instances a frame.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, depth_format: wgpu::TextureFormat, views: usize) -> CharacterRenderer {
        Self::with_capacity(device, queue, format, depth_format, views, MAX_INST as usize)
    }

    /// As [`new`](Self::new), with room for `instances` instances a frame (one
    /// joint-texture row of 16 KB each; capped by the device's largest 2D texture).
    /// A rider, a bird and its kit are three instances.
    /// Use reversed depth: the passes this renderer shares clear depth to 0
    /// and their projections put the near plane at 1 and the far plane at 0.
    /// That spreads a float depth buffer's precision evenly over the view.
    /// [`render`](Self::render) then clears its own depth to 0, so its
    /// `view_proj` must be reversed too. Off by default.
    pub fn set_reversed_depth(&mut self, reversed: bool) {
        if self.reversed_depth != reversed {
            self.reversed_depth = reversed;
            // Pipelines are built on demand with the depth test baked in.
            self.pipes.clear();
        }
    }

    pub fn with_capacity(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, depth_format: wgpu::TextureFormat, views: usize, instances: usize) -> CharacterRenderer {
        let capacity = (instances.max(1) as u32).min(device.limits().max_texture_dimension_2d);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("char_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/character.wgsl").into()),
        });
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char_bgl0"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char_mat_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("char_layout"),
            bind_group_layouts: &[Some(&bgl0), Some(&mat_bgl)],
            immediate_size: 0,
        });
        let joint_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("char_joints"),
            size: wgpu::Extent3d { width: JOINT_TEX_W, height: capacity, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let jv = joint_tex.create_view(&Default::default());
        let globals: Vec<wgpu::Buffer> = (0..views.max(1))
            .map(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("char_globals{i}")),
                    size: std::mem::size_of::<Globals>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let bg0 = globals
            .iter()
            .map(|g| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("char_bg0"),
                    layout: &bgl0,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: g.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&jv) },
                    ],
                })
            })
            .collect();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("char_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let inst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("char_inst"),
            size: (std::mem::size_of::<Inst>() as u32 * capacity) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let white_tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("char_white"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[255, 255, 255, 255],
        );
        let white = white_tex.create_view(&Default::default());
        CharacterRenderer {
            format,
            depth_format,
            reversed_depth: false,
            module,
            layout,
            pipes: Vec::new(),
            globals,
            bg0,
            joint_tex,
            mat_bgl,
            sampler,
            white,
            inst,
            capacity,
            assets: Vec::new(),
            runs: Vec::new(),
            inst_pos: Vec::new(),
            view_cam: vec![Vec3::ZERO; views.max(1)],
            targets: None,
            look: CharLook::default(),
            joint_scratch: Vec::new(),
            last_stats: (0, 0),
        }
    }

    /// Build the pipelines for passes with `samples` MSAA samples (1 or 4), once.
    pub fn ensure_samples(&mut self, device: &wgpu::Device, samples: u32) {
        if self.pipes.iter().any(|p| p.samples == samples) {
            return;
        }
        let mk = |label: &str, vs: &str, fs: &str, cull: Option<wgpu::Face>, blend: bool| {
            let buffers = vlayout();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState { module: &self.module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &buffers },
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: self.format,
                        blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: cull, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(!blend),
                    depth_compare: Some(if self.reversed_depth {
                        wgpu::CompareFunction::Greater
                    } else {
                        wgpu::CompareFunction::Less
                    }),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false },
                multiview_mask: None,
                cache: None,
            })
        };
        let p = Pipes {
            samples,
            lit: mk("char_lit", "vs_main", "fs_main", Some(wgpu::Face::Back), false),
            lit_ds: mk("char_lit_ds", "vs_main", "fs_main", None, false),
            mask: mk("char_mask", "vs_main", "fs_mask", Some(wgpu::Face::Back), false),
            mask_ds: mk("char_mask_ds", "vs_main", "fs_mask", None, false),
            blend: mk("char_blend", "vs_main", "fs_blend", Some(wgpu::Face::Back), true),
            blend_ds: mk("char_blend_ds", "vs_main", "fs_blend", None, true),
            outline: mk("char_outline", "vs_outline", "fs_outline", Some(wgpu::Face::Front), false),
        };
        self.pipes.push(p);
    }

    /// Upload an asset; returns its handle for [`CharDraw::asset`].
    pub fn load(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, a: &CharacterAsset) -> usize {
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("char_vb"),
            contents: bytemuck::cast_slice(&a.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("char_ib"),
            contents: bytemuck::cast_slice(&a.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let views: Vec<wgpu::TextureView> = a
            .images
            .iter()
            .map(|img| {
                let chain = mips(img);
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("char_base"),
                    size: wgpu::Extent3d { width: img.w, height: img.h, depth_or_array_layers: 1 },
                    mip_level_count: chain.len() as u32,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                for (lvl, m) in chain.iter().enumerate() {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: lvl as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        &m.rgba,
                        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(m.w * 4), rows_per_image: Some(m.h) },
                        wgpu::Extent3d { width: m.w, height: m.h, depth_or_array_layers: 1 },
                    );
                }
                tex.create_view(&Default::default())
            })
            .collect();
        let prims = a
            .prims
            .iter()
            .map(|p| {
                let m = &a.materials[p.material.min(a.materials.len() - 1)];
                let slot = m.tint_slot.filter(|&s| s < TINT_SLOTS);
                let mut base = m.base;
                if slot.is_some() {
                    base[..3].copy_from_slice(&[1.0; 3]);
                }
                let cutoff = if let AlphaMode::Mask(c) = m.alpha { c } else { 0.0 };
                let u = MatU { base, info: [slot.map_or(-1.0, |s| s as f32), cutoff, 0.0, 0.0] };
                let ub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("char_mat"),
                    contents: bytemuck::bytes_of(&u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let view = m.texture.and_then(|t| views.get(t)).unwrap_or(&self.white);
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("char_mat_bg"),
                    layout: &self.mat_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        wgpu::BindGroupEntry { binding: 2, resource: ub.as_entire_binding() },
                    ],
                });
                GpuPrim { first: p.first, count: p.count, double_sided: m.double_sided, alpha: m.alpha, part: p.part, bg }
            })
            .collect();
        assert!(a.joint_count() * 4 <= JOINT_TEX_W as usize, "too many joints");
        self.assets.push(GpuAsset { vb, ib, prims });
        self.assets.len() - 1
    }

    /// The most instances one frame can draw with [`new`](Self::new).
    pub const MAX_INSTANCES: usize = MAX_INST as usize;

    /// The most instances one frame can draw with this renderer.
    pub fn capacity(&self) -> usize {
        self.capacity as usize
    }

    /// Upload this frame's instances and joint palettes (once per frame, for
    /// every view). Instances of the same asset, outline and parts that are
    /// adjacent in `draws` share one draw per primitive. Extra draws past
    /// [`capacity`](Self::capacity) are dropped.
    pub fn prepare(&mut self, queue: &wgpu::Queue, draws: &[CharDraw<'_>]) {
        let draws = &draws[..draws.len().min(self.capacity as usize)];
        self.runs.clear();
        self.inst_pos.clear();
        if draws.is_empty() {
            return;
        }
        // Joint palettes: one texture row per draw, four texels (columns) per joint.
        let width = draws.iter().map(|d| d.palette.len() * 4).max().unwrap_or(4).clamp(4, JOINT_TEX_W as usize) as u32;
        self.joint_scratch.clear();
        self.joint_scratch.resize((width * 4) as usize * draws.len(), 0.0);
        let mut insts = Vec::with_capacity(draws.len());
        for (row, d) in draws.iter().enumerate() {
            let o = row * (width * 4) as usize;
            for (j, m) in d.palette.iter().take(width as usize / 4).enumerate() {
                self.joint_scratch[o + j * 16..o + j * 16 + 16].copy_from_slice(&m.to_cols_array());
            }
            let [t0, t1] = d.tints;
            insts.push(Inst { m: d.model.to_cols_array_2d(), tint: [t0[0], t0[1], t0[2], row as f32], tint1: [t1[0], t1[1], t1[2], 0.0] });
            self.inst_pos.push(d.model.w_axis.truncate());
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.joint_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&self.joint_scratch),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 16), rows_per_image: Some(draws.len() as u32) },
            wgpu::Extent3d { width, height: draws.len() as u32, depth_or_array_layers: 1 },
        );
        queue.write_buffer(&self.inst, 0, bytemuck::cast_slice(&insts));
        let mut i = 0;
        while i < draws.len() {
            let mut j = i + 1;
            while j < draws.len() && draws[j].asset == draws[i].asset && draws[j].outline == draws[i].outline && draws[j].parts == draws[i].parts {
                j += 1;
            }
            self.runs.push(Run { asset: draws[i].asset, outline: draws[i].outline, parts: draws[i].parts, first: i as u32, end: j as u32 });
            i = j;
        }
    }

    /// Set view `view`'s camera and light for this frame.
    pub fn set_view(&mut self, queue: &wgpu::Queue, view: usize, v: &CharView) {
        let (w, h) = (v.target_px.0.max(1) as f32, v.target_px.1.max(1) as f32);
        let c3 = |c: [f32; 3]| [c[0], c[1], c[2], 0.0];
        let g = Globals {
            view_proj: v.view_proj.to_cols_array_2d(),
            cam_pos: v.cam_pos.extend(1.0).to_array(),
            sun_dir: v.sun_dir.normalize_or_zero().extend(0.0).to_array(),
            sun_color: c3(v.sun_color),
            amb_sky: c3(v.amb_sky),
            amb_ground: c3(v.amb_ground),
            params: [if self.look.toon { 1.0 } else { 0.0 }, (self.look.outline_px * h / 720.0).max(1.0), w, h],
            outline: c3(self.look.outline_color),
            fog: [v.fog_color[0], v.fog_color[1], v.fog_color[2], v.fog_density.max(0.0)],
            misc: [if v.encode_gamma { 1.0 } else { 0.0 }, self.look.sky_rim.max(0.0), 0.0, 0.0],
        };
        let view = view.min(self.globals.len() - 1);
        queue.write_buffer(&self.globals[view], 0, bytemuck::bytes_of(&g));
        self.view_cam[view] = v.cam_pos;
    }

    /// Record the prepared instances into `pass` as seen from `view`: the
    /// opaque and masked primitives ([`draw_opaque`](Self::draw_opaque)), then
    /// the blended ones ([`draw_blended`](Self::draw_blended)). The pass must have
    /// `samples` samples ([`ensure_samples`](Self::ensure_samples) first) and this
    /// renderer's colour and depth formats. Returns (draw calls, triangles).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, samples: u32) -> (u32, u64) {
        let (c0, t0) = self.draw_opaque(pass, view, samples);
        let (c1, t1) = self.draw_blended(pass, view, samples);
        (c0 + c1, t0 + t1)
    }

    /// Opaque and masked primitives and the outlines: depth tested and written,
    /// one draw per primitive per run of instances.
    pub fn draw_opaque(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, samples: u32) -> (u32, u64) {
        let Some(pipes) = self.pipes.iter().find(|p| p.samples == samples) else { return (0, 0) };
        if self.runs.is_empty() {
            return (0, 0);
        }
        pass.set_bind_group(0, &self.bg0[view.min(self.bg0.len() - 1)], &[]);
        let isz = std::mem::size_of::<Inst>() as u64;
        let (mut calls, mut tris) = (0u32, 0u64);
        for run in &self.runs {
            let ga = &self.assets[run.asset];
            pass.set_vertex_buffer(0, ga.vb.slice(..));
            pass.set_vertex_buffer(1, self.inst.slice(run.first as u64 * isz..run.end as u64 * isz));
            pass.set_index_buffer(ga.ib.slice(..), wgpu::IndexFormat::Uint32);
            let n = run.end - run.first;
            for p in ga.prims.iter().filter(|p| p.selected(run.parts)) {
                let pipe = match (p.alpha, p.double_sided) {
                    (AlphaMode::Blend, _) => continue,
                    (AlphaMode::Opaque, false) => &pipes.lit,
                    (AlphaMode::Opaque, true) => &pipes.lit_ds,
                    (AlphaMode::Mask(_), false) => &pipes.mask,
                    (AlphaMode::Mask(_), true) => &pipes.mask_ds,
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(1, &p.bg, &[]);
                pass.draw_indexed(p.first..p.first + p.count, 0, 0..n);
                calls += 1;
                tris += (p.count / 3) as u64 * n as u64;
            }
            if run.outline && self.look.outline_px > 0.0 && self.look.toon {
                pass.set_pipeline(&pipes.outline);
                for p in ga.prims.iter().filter(|p| p.alpha == AlphaMode::Opaque && p.selected(run.parts)) {
                    pass.set_bind_group(1, &p.bg, &[]);
                    pass.draw_indexed(p.first..p.first + p.count, 0, 0..n);
                    calls += 1;
                    tris += (p.count / 3) as u64 * n as u64;
                }
            }
        }
        (calls, tris)
    }

    /// Blended primitives (glTF `BLEND`), after everything opaque in the pass:
    /// depth tested, no depth writes, no outline, instances sorted back to front
    /// from `view`'s camera (one draw per blended primitive per instance). Draw
    /// it after [`draw_opaque`](Self::draw_opaque) and your own opaque geometry.
    pub fn draw_blended(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, samples: u32) -> (u32, u64) {
        let Some(pipes) = self.pipes.iter().find(|p| p.samples == samples) else { return (0, 0) };
        let view = view.min(self.bg0.len() - 1);
        let cam = self.view_cam[view];
        let mut order: Vec<(f32, usize, u32)> = Vec::new();
        for (r, run) in self.runs.iter().enumerate() {
            if self.assets[run.asset].prims.iter().any(|p| p.alpha == AlphaMode::Blend && p.selected(run.parts)) {
                order.extend((run.first..run.end).map(|i| (self.inst_pos[i as usize].distance_squared(cam), r, i)));
            }
        }
        if order.is_empty() {
            return (0, 0);
        }
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        pass.set_bind_group(0, &self.bg0[view], &[]);
        let isz = std::mem::size_of::<Inst>() as u64;
        let (mut calls, mut tris) = (0u32, 0u64);
        for (_, r, i) in order {
            let run = &self.runs[r];
            let ga = &self.assets[run.asset];
            pass.set_vertex_buffer(0, ga.vb.slice(..));
            pass.set_vertex_buffer(1, self.inst.slice(i as u64 * isz..(i as u64 + 1) * isz));
            pass.set_index_buffer(ga.ib.slice(..), wgpu::IndexFormat::Uint32);
            for p in ga.prims.iter().filter(|p| p.alpha == AlphaMode::Blend && p.selected(run.parts)) {
                pass.set_pipeline(if p.double_sided { &pipes.blend_ds } else { &pipes.blend });
                pass.set_bind_group(1, &p.bg, &[]);
                pass.draw_indexed(p.first..p.first + p.count, 0, 0..1);
                calls += 1;
                tris += (p.count / 3) as u64;
            }
        }
        (calls, tris)
    }

    fn ensure_targets(&mut self, device: &wgpu::Device, size: (u32, u32), samples: u32) {
        if self.targets.as_ref().is_some_and(|t| t.size == size && t.samples == samples) {
            return;
        }
        let mk = |format, samples, label| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let msaa = (samples > 1).then(|| mk(self.format, samples, "char_msaa"));
        let depth = mk(self.depth_format, samples, "char_depth");
        self.targets = Some(Targets { size, samples, msaa, depth });
    }

    /// Standalone: draw `draws` from `view` into `target` (cleared to `clear`,
    /// linear RGB) with its own depth buffer, `samples` 1 or 4 (resolved into the target).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        samples: u32,
        view: &CharView,
        clear: [f32; 3],
        draws: &[CharDraw<'_>],
    ) {
        self.ensure_samples(device, samples);
        self.ensure_targets(device, view.target_px, samples);
        self.prepare(queue, draws);
        self.set_view(queue, 0, view);
        let t = self.targets.as_ref().unwrap();
        let (color, resolve) = match &t.msaa {
            Some(m) => (m, Some(target)),
            None => (target, None),
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("char_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
                depth_slice: None,
                resolve_target: resolve,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: clear[0] as f64, g: clear[1] as f64, b: clear[2] as f64, a: 1.0 }),
                    store: if resolve.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store },
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &t.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(if self.reversed_depth { 0.0 } else { 1.0 }),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        let stats = self.draw(&mut pass, 0, samples);
        drop(pass);
        self.last_stats = stats;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig() -> CharacterAsset {
        CharacterAsset::load_bytes(include_bytes!("../tests/data/tiny_rig.glb"), 64).expect("tiny rig").0
    }

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-5
    }

    /// `pose` as it was before the sample / blend / palette split.
    fn pose_reference(a: &CharacterAsset, clip: Option<usize>, t: f32, out: &mut Vec<Mat4>) {
        let mut local: Vec<(Vec3, Quat, Vec3)> = a.nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
        if let Some(c) = clip.and_then(|c| a.clips.get(c)) {
            let t = t.rem_euclid(c.duration);
            for ch in &c.channels {
                let v = sample(ch, t);
                let l = &mut local[ch.node];
                match ch.prop {
                    Prop::T => l.0 = v.truncate(),
                    Prop::S => l.2 = v.truncate(),
                    Prop::R => l.1 = Quat::from_vec4(v).normalize(),
                }
            }
        }
        let mut global = vec![Mat4::IDENTITY; a.nodes.len()];
        for &i in &a.order {
            let (t, r, s) = local[i];
            let m = Mat4::from_scale_rotation_translation(s, r, t);
            global[i] = match a.nodes[i].parent {
                Some(p) => global[p] * m,
                None => m,
            };
        }
        out.clear();
        out.extend(a.palette.iter().map(|(n, ibm)| global[*n] * *ibm));
    }

    #[test]
    fn loads_parts_materials_and_vertex_colour() {
        let a = rig();
        assert_eq!(a.parts.len(), 2);
        let body = a.part_index("body").unwrap();
        let kit = a.part_index("kit_box").unwrap();
        assert!(a.parts[body].skinned && !a.parts[kit].skinned);
        assert_eq!(a.part_mask(&["kit_box", "nonesuch"]), 1 << kit);
        let m = |n: &str| a.materials.iter().find(|m| m.name.as_deref() == Some(n)).unwrap();
        assert_eq!(m("tint_body").alpha, AlphaMode::Opaque);
        assert_eq!(m("glass").alpha, AlphaMode::Blend);
        assert_eq!(m("tint_kit").alpha, AlphaMode::Mask(0.4));
        // COLOR_0 is read where present (the top rings are 0.5) and white elsewhere.
        assert!(a.vertices.iter().any(|v| v.color == [0.5, 0.5, 0.5, 1.0]));
        let kp = a.prims.iter().find(|p| p.part == kit).unwrap();
        let kv = a.indices[kp.first as usize] as usize;
        assert_eq!(a.vertices[kv].color, [1.0; 4]);
        // 3 skin joints and one rigid entry for kit_box.
        assert_eq!(a.joint_count(), 4);
    }

    #[test]
    fn tint_slots_by_name() {
        let mut a = rig();
        let n = a.assign_tint_slots(|name| match name {
            "tint_body" => Some(0),
            "tint_kit" => Some(1),
            "glass" => Some(TINT_SLOTS), // out of range: ignored
            _ => None,
        });
        assert_eq!(n, 2);
        let slot = |nm: &str| a.materials.iter().find(|m| m.name.as_deref() == Some(nm)).unwrap().tint_slot;
        assert_eq!((slot("tint_body"), slot("tint_kit"), slot("glass")), (Some(0), Some(1), None));
    }

    #[test]
    fn pose_matches_the_reference_bit_for_bit() {
        let a = rig();
        let (mut p, mut q) = (Vec::new(), Vec::new());
        for clip in [None, Some(0), Some(1)] {
            for t in [0.0, 0.13, 0.5, 0.99, 1.7, -0.3] {
                a.pose(clip, t, &mut p);
                pose_reference(&a, clip, t, &mut q);
                assert_eq!(p, q, "clip {clip:?} t {t}");
            }
        }
    }

    #[test]
    fn sample_and_node_transform() {
        let a = rig();
        let bend = a.clip_index("Bend").unwrap();
        let (b, tip) = (a.node_index("bone_b").unwrap(), a.node_index("anchor_tip").unwrap());
        let mut pose = Pose::default();
        a.sample(Some(bend), 0.5, &mut pose);
        let r = pose.local(b).unwrap().1;
        assert!(r.angle_between(Quat::from_rotation_z(std::f32::consts::FRAC_PI_4)) < 1e-4);
        a.sample(Some(bend), 1.0 - 1e-6, &mut pose);
        // bone_b at (0, 2, 0) turned 90 degrees about +Z: the tip's (0, 0.5, 0) points to -X.
        assert!(close(a.node_transform(&pose, tip).w_axis.truncate(), Vec3::new(-0.5, 2.0, 0.0)));
        // Rest pose: the authored positions.
        let rest = a.rest_pose();
        assert!(close(a.node_transform(&rest, tip).w_axis.truncate(), Vec3::new(0.0, 2.5, 0.0)));
        assert_eq!(a.node_rest_position("anchor_tip"), Some(a.node_transform(&rest, tip).w_axis.truncate()));
        // node_transform agrees exactly with model_space for every node.
        let mut world = Vec::new();
        a.model_space(&pose, &mut world);
        for (n, w) in world.iter().enumerate() {
            assert_eq!(*w, a.node_transform(&pose, n), "node {n}");
        }
    }

    #[test]
    fn blend_two_poses() {
        let a = rig();
        let (bend, lift) = (a.clip_index("Bend").unwrap(), a.clip_index("Lift").unwrap());
        let (root, b) = (a.node_index("root").unwrap(), a.node_index("bone_b").unwrap());
        let mut x = a.rest_pose();
        let mut y = Pose::default();
        a.sample(Some(bend), 1.0 - 1e-6, &mut y);
        x.blend(&y, 0.5);
        assert!(x.local(b).unwrap().1.angle_between(Quat::from_rotation_z(std::f32::consts::FRAC_PI_4)) < 1e-3);
        // Translation: Lift at t 1 has root at y 0.5; half way to rest is 0.25.
        let mut l = Pose::default();
        a.sample(Some(lift), 1.0, &mut l);
        let mut r = a.rest_pose();
        r.blend(&l, 0.5);
        assert!(close(r.local(root).unwrap().0, Vec3::new(0.0, 0.25, 0.0)));
        // Weights 0 and 1 give the ends; a sign-flipped quaternion blends the short way.
        let mut e = a.rest_pose();
        e.blend(&y, 1.0);
        assert!(e.local(b).unwrap().1.angle_between(y.local(b).unwrap().1) < 1e-4);
        let mut flip = y.clone();
        flip.set_rotation(b, -y.local(b).unwrap().1);
        let mut mid = y.clone();
        mid.blend(&flip, 0.5);
        assert!(mid.local(b).unwrap().1.angle_between(y.local(b).unwrap().1) < 1e-3);
    }

    #[test]
    fn rotation_overrides_add_to_the_clip() {
        let a = rig();
        let bend = a.clip_index("Bend").unwrap();
        let (bone_a, b, tip) = (a.node_index("bone_a").unwrap(), a.node_index("bone_b").unwrap(), a.node_index("anchor_tip").unwrap());
        let mut pose = a.rest_pose();
        pose.rotate(bone_a, Quat::from_rotation_z(std::f32::consts::FRAC_PI_2));
        assert!(close(a.node_transform(&pose, tip).w_axis.truncate(), Vec3::new(-1.5, 1.0, 0.0)));
        // On top of Bend's 90 degrees, -90 more about bone_b's own Z straightens it.
        a.sample(Some(bend), 1.0 - 1e-6, &mut pose);
        pose.rotate(b, Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2));
        assert!(close(a.node_transform(&pose, tip).w_axis.truncate(), Vec3::new(0.0, 2.5, 0.0)));
        // And the palette follows the override.
        let (mut world, mut pal, mut rest) = (Vec::new(), Vec::new(), Vec::new());
        a.model_space(&pose, &mut world);
        a.palette_from(&world, &mut pal);
        a.pose(None, 0.0, &mut rest);
        for (m, r) in pal.iter().zip(&rest) {
            assert!(m.abs_diff_eq(*r, 1e-5));
        }
    }

    #[test]
    fn clips_from_another_file_by_node_name() {
        let mut a = rig();
        let other = rig();
        assert_eq!(a.add_clips_from(&other), 2);
        assert_eq!(a.clips.len(), 4);
        let (mut p, mut q) = (Pose::default(), Pose::default());
        a.sample(Some(0), 0.4, &mut p);
        a.sample(Some(2), 0.4, &mut q);
        for n in 0..a.node_count() {
            assert_eq!(p.local(n), q.local(n));
        }
    }

    #[test]
    fn attachment_follows_the_host() {
        let a = rig();
        let bend = a.clip_index("Bend").unwrap();
        let mut pose = Pose::default();
        a.sample(Some(bend), 0.7, &mut pose);
        let (mut world, mut own, mut att) = (Vec::new(), Vec::new(), Vec::new());
        a.model_space(&pose, &mut world);
        a.palette_from(&world, &mut own);
        // Attached to itself: skin joints by name, kit_box by its parent's name.
        let at = a.attach_to(&a, &[]);
        assert!(at.unmatched.is_empty(), "{:?}", at.unmatched);
        at.palette(&world, &mut att);
        assert_eq!(att, own);
        // An explicit anchor wins: kit_box on bone_a.
        let at = a.attach_to(&a, &[("kit_box", "bone_a")]);
        at.palette(&world, &mut att);
        let k = a.palette.iter().position(|(n, _)| *n == a.parts[a.part_index("kit_box").unwrap()].node).unwrap();
        assert_eq!(att[k], world[a.node_index("bone_a").unwrap()]);
        // A missing anchor keeps the kit's own rest pose and is reported.
        let at = a.attach_to(&a, &[("kit_box", "nonesuch")]);
        assert_eq!(at.unmatched, vec!["kit_box".to_string()]);
    }
}
