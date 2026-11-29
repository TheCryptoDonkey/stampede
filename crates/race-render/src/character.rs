//! Rich characters loaded from glTF binary files (feature `characters`).
//!
//! CPU side: [`CharacterAsset::load`] reads meshes, base colour (factor and
//! texture), skins and animation clips; [`CharacterAsset::pose`] samples a clip
//! and returns the joint palette (one matrix per joint, model space).
//! GPU side: [`CharacterRenderer`] draws many instances of loaded assets with
//! vertex-shader skinning, toon (banded) or plain shading and an inverted-hull
//! outline, either inside a pass another renderer owns (sharing its colour and
//! depth targets) or on its own.
//!
//! Nothing here knows about races, tracks or ostriches: the game's glue
//! (`rich_rider.rs`) places the characters.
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
}

#[derive(Clone, Debug)]
pub struct Prim {
    pub first: u32,
    pub count: u32,
    pub material: usize,
}

#[derive(Clone, Debug)]
pub struct Material {
    pub base: [f32; 4],
    pub texture: Option<usize>,
    pub double_sided: bool,
}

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
    /// Only the key values are used (tangents ignored): a spike shortcut.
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
        _ => rgba.resize(n * 4, 255), // 16/32-bit formats: not needed for the spike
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
    pub fn load(path: &std::path::Path, max_tex: u32) -> Result<(CharacterAsset, LoadStats), String> {
        let (doc, buffers, images) = gltf::import(path).map_err(|e| e.to_string())?;
        Self::from_gltf(doc, buffers, images, max_tex)
    }

    /// As [`load`](Self::load), from a self-contained `.glb` in memory (an Android asset).
    pub fn load_bytes(glb: &[u8], max_tex: u32) -> Result<(CharacterAsset, LoadStats), String> {
        let (doc, buffers, images) = gltf::import_slice(glb).map_err(|e| e.to_string())?;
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
                nodes[c.index()].parent = Some(n.index());
            }
        }
        let scene = doc.default_scene().or_else(|| doc.scenes().next()).ok_or("no scene")?;
        let mut order = Vec::new();
        let mut stack: Vec<usize> = scene.nodes().map(|n| n.index()).collect();
        while let Some(i) = stack.pop() {
            order.push(i);
            stack.extend(nodes_g[i].children().map(|c| c.index()));
        }

        // Palette: every skin's joints, then one rigid joint per unskinned mesh node.
        let mut palette: Vec<(usize, Mat4)> = Vec::new();
        let mut skin_base = HashMap::new();
        for skin in doc.skins() {
            skin_base.insert(skin.index(), palette.len());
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
            for p in mesh.primitives() {
                if p.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let r = p.reader(get);
                let pos: Vec<[f32; 3]> = match r.read_positions() {
                    Some(it) => it.collect(),
                    None => continue,
                };
                for q in &pos {
                    raw_min = raw_min.min(Vec3::from(*q));
                    raw_max = raw_max.max(Vec3::from(*q));
                }
                let local_idx: Vec<u32> = match r.read_indices() {
                    Some(it) => it.into_u32().collect(),
                    None => (0..pos.len() as u32).collect(),
                };
                let nrm: Vec<[f32; 3]> = match r.read_normals() {
                    Some(it) => it.collect(),
                    None => smooth_normals(&pos, &local_idx),
                };
                let uv: Vec<[f32; 2]> = r.read_tex_coords(0).map(|t| t.into_f32().collect()).unwrap_or_else(|| vec![[0.0; 2]; pos.len()]);
                let (jn, wt): (Vec<[u16; 4]>, Vec<[f32; 4]>) = if skinned {
                    (
                        r.read_joints(0).map(|j| j.into_u16().collect()).unwrap_or_else(|| vec![[0; 4]; pos.len()]),
                        r.read_weights(0).map(|w| w.into_f32().collect()).unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; pos.len()]),
                    )
                } else {
                    (vec![[0; 4]; pos.len()], vec![[1.0, 0.0, 0.0, 0.0]; pos.len()])
                };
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
                    });
                }
                let first = indices.len() as u32;
                indices.extend(local_idx.iter().map(|i| i + v0));
                prims.push(Prim { first, count: local_idx.len() as u32, material: p.material().index().unwrap_or(0) });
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
                Material { base: pbr.base_color_factor(), texture: pbr.base_color_texture().map(|t| t.texture().source().index()), double_sided: m.double_sided() }
            })
            .collect();
        if materials.is_empty() {
            materials.push(Material { base: [0.8, 0.8, 0.8, 1.0], texture: None, double_sided: false });
        }
        // Only base-colour images are decoded into RGBA and uploaded; the others
        // (normal, metal/rough, emissive) are unused by this spike.
        let used: Vec<bool> = (0..images.len()).map(|i| materials.iter().any(|m| m.texture == Some(i))).collect();
        let mut texture_bytes = 0;
        let mut imgs = Vec::new();
        for (i, d) in images.iter().enumerate() {
            if !used[i] {
                imgs.push(Image { w: 1, h: 1, rgba: vec![255; 4] });
                continue;
            }
            let mut im = to_rgba(d);
            while im.w > max_tex || im.h > max_tex {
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
                    let r = ch.reader(get);
                    let times: Vec<f32> = match r.read_inputs() {
                        Some(it) => it.collect(),
                        None => continue,
                    };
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
                Clip { name: a.name().map(str::to_string).unwrap_or_else(|| format!("clip{k}")), duration: duration.max(1e-3), channels }
            })
            .collect();

        let skinned = doc.skins().next().is_some();
        let mut asset = CharacterAsset {
            vertices,
            indices,
            prims,
            materials,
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
    pub fn pose(&self, clip: Option<usize>, t: f32, out: &mut Vec<Mat4>) {
        let mut local: Vec<(Vec3, Quat, Vec3)> = self.nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
        if let Some(c) = clip.and_then(|c| self.clips.get(c)) {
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
        let mut global = vec![Mat4::IDENTITY; self.nodes.len()];
        for &i in &self.order {
            let (t, r, s) = local[i];
            let m = Mat4::from_scale_rotation_translation(s, r, t);
            global[i] = match self.nodes[i].parent {
                Some(p) => global[p] * m,
                None => m,
            };
        }
        out.clear();
        out.extend(self.palette.iter().map(|(n, ibm)| global[*n] * *ibm));
    }

    /// A flat disc on y = 0 (one rigid joint, untextured): the ground plane.
    pub fn ground_disc(radius: f32, color: [f32; 3]) -> CharacterAsset {
        let seg = 48;
        let mut vertices = vec![SkinVertex { pos: [0.0; 3], nrm: [0.0, 1.0, 0.0], onrm: [0.0, 1.0, 0.0], uv: [0.0; 2], joints: [0; 4], weights: [1.0, 0.0, 0.0, 0.0] }];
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
            prims: vec![Prim { first: 0, count, material: 0 }],
            materials: vec![Material { base: [color[0], color[1], color[2], 1.0], texture: None, double_sided: false }],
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
const MAX_INST: u32 = 256; // rows of the joint texture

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
    /// x: 1 = write gamma-encoded colour (a Unorm target), 0 = linear (an sRGB target).
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Inst {
    m: [[f32; 4]; 4],
    /// rgb tint (sRGB multiplier), w = joint texture row.
    tint: [f32; 4],
}

/// Look settings.
#[derive(Clone, Copy, Debug)]
pub struct CharLook {
    pub toon: bool,
    /// Outline width in pixels at a 720 px tall target (scaled with the target
    /// height, never under 1 px so it holds in the mirror and at distance).
    pub outline_px: f32,
    pub outline_color: [f32; 3],
}

impl Default for CharLook {
    fn default() -> Self {
        CharLook { toon: true, outline_px: 2.0, outline_color: [0.004, 0.003, 0.005] }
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
    /// The spike viewer's light: a warm sun, cool sky, no fog, linear output.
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
    pub model: Mat4,
    pub tint: [f32; 3],
    pub palette: &'a [Mat4],
    pub outline: bool,
}

struct GpuPrim {
    first: u32,
    count: u32,
    double_sided: bool,
    bg: wgpu::BindGroup,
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
    outline: wgpu::RenderPipeline,
}

/// A run of adjacent instances of one asset: one draw per primitive.
struct Run {
    asset: usize,
    outline: bool,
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
    assets: Vec<GpuAsset>,
    runs: Vec<Run>,
    targets: Option<Targets>,
    pub look: CharLook,
    joint_scratch: Vec<f32>,
    /// Draw calls and triangles of the last [`render`](Self::render).
    pub last_stats: (u32, u64),
}

fn vlayout() -> [wgpu::VertexBufferLayout<'static>; 2] {
    const V: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2, 4 => Uint16x4, 5 => Float32x4];
    const I: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4];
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
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, depth_format: wgpu::TextureFormat, views: usize) -> CharacterRenderer {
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
                    visibility: wgpu::ShaderStages::FRAGMENT,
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
            size: wgpu::Extent3d { width: JOINT_TEX_W, height: MAX_INST, depth_or_array_layers: 1 },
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
            size: (std::mem::size_of::<Inst>() as u32 * MAX_INST) as u64,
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
            assets: Vec::new(),
            runs: Vec::new(),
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
        let mk = |label: &str, vs: &str, fs: &str, cull: Option<wgpu::Face>| {
            let buffers = vlayout();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState { module: &self.module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &buffers },
                fragment: Some(wgpu::FragmentState {
                    module: &self.module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: self.format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: cull, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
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
            lit: mk("char_lit", "vs_main", "fs_main", Some(wgpu::Face::Back)),
            lit_ds: mk("char_lit_ds", "vs_main", "fs_main", None),
            outline: mk("char_outline", "vs_outline", "fs_outline", Some(wgpu::Face::Front)),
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
                let ub = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("char_mat"),
                    contents: bytemuck::cast_slice(&m.base),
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
                GpuPrim { first: p.first, count: p.count, double_sided: m.double_sided, bg }
            })
            .collect();
        assert!(a.joint_count() * 4 <= JOINT_TEX_W as usize, "too many joints");
        self.assets.push(GpuAsset { vb, ib, prims });
        self.assets.len() - 1
    }

    /// The most instances one frame can draw.
    pub const MAX_INSTANCES: usize = MAX_INST as usize;

    /// Upload this frame's instances and joint palettes (once per frame, for
    /// every view). Instances of the same asset that are adjacent in `draws`
    /// share one draw per primitive. Extra draws past [`Self::MAX_INSTANCES`] are dropped.
    pub fn prepare(&mut self, queue: &wgpu::Queue, draws: &[CharDraw<'_>]) {
        let draws = &draws[..draws.len().min(MAX_INST as usize)];
        self.runs.clear();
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
            let t = d.tint;
            insts.push(Inst { m: d.model.to_cols_array_2d(), tint: [t[0], t[1], t[2], row as f32] });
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
            while j < draws.len() && draws[j].asset == draws[i].asset && draws[j].outline == draws[i].outline {
                j += 1;
            }
            self.runs.push(Run { asset: draws[i].asset, outline: draws[i].outline, first: i as u32, end: j as u32 });
            i = j;
        }
    }

    /// Set view `view`'s camera and light for this frame.
    pub fn set_view(&self, queue: &wgpu::Queue, view: usize, v: &CharView) {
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
            misc: [if v.encode_gamma { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.globals[view.min(self.globals.len() - 1)], 0, bytemuck::bytes_of(&g));
    }

    /// Record the prepared instances into `pass` as seen from `view`. The pass
    /// must have `samples` samples ([`ensure_samples`](Self::ensure_samples) first)
    /// and this renderer's colour and depth formats. Returns (draw calls, triangles).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, samples: u32) -> (u32, u64) {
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
            for p in &ga.prims {
                pass.set_pipeline(if p.double_sided { &pipes.lit_ds } else { &pipes.lit });
                pass.set_bind_group(1, &p.bg, &[]);
                pass.draw_indexed(p.first..p.first + p.count, 0, 0..n);
                calls += 1;
                tris += (p.count / 3) as u64 * n as u64;
            }
            if run.outline && self.look.outline_px > 0.0 && self.look.toon {
                pass.set_pipeline(&pipes.outline);
                for p in &ga.prims {
                    pass.set_bind_group(1, &p.bg, &[]);
                    pass.draw_indexed(p.first..p.first + p.count, 0, 0..n);
                    calls += 1;
                    tris += (p.count / 3) as u64 * n as u64;
                }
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
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        let stats = self.draw(&mut pass, 0, samples);
        drop(pass);
        self.last_stats = stats;
    }
}
