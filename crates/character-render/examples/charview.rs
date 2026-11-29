//! Viewer for rigged characters: no window, renders offscreen, writes PNGs
//! and prints timing.
//!
//! cargo run -p character-render --example charview --release -- \
//!     <file.glb> <out_dir> <prefix> [--anim <name|index>] [--plain] [--height m]
//!     [--max-tex px] [--msaa 1|4] [--frames n] [--count n (default 1, 8, 16)]
//!     [--tint-slot <material|prefix*>=<slot>]... [--tint <slot>=<#rrggbb[/div]|r,g,b>]...
//!     [--parts a,b,..] [--kit <kit.glb> [--kit-parts a,b,..] [--anchor <part>=<node>]...]
//!     [--turn <node>=<x>,<y>,<z> (degrees, local, on top of the clip)]...
//!     [--from <clip> (crossfade from this clip to --anim)] [--focus <node>] [--zoom k]
//!     [--view deg] [--strip-frames n]
//!     <turntable|strip|crossfade|crowd|timing|info>...
//! Env: WGPU_BACKEND=gl to force the GL backend.
//!
//! `--tint` colours: `#rrggbb` is sRGB, turned linear and divided by `div`
//! (the Nostrich's feather rule is `#rrggbb/0.824`); `r,g,b` is linear as given.

use glam::{EulerRot, Mat4, Quat, Vec3};
use character_render::{Attachment, CharDraw, CharView, CharacterAsset, CharacterRenderer, Pose, ALL_PARTS, TINT_SLOTS};
use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::time::Instant;


/// Offscreen output format: sRGB so the read-back bytes are display-ready.
const SHOT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

struct Camera {
    eye: Vec3,
    target: Vec3,
    up: Vec3,
    fov_y: f32,
    near: f32,
    far: f32,
}

impl Camera {
    fn view_proj(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y, aspect.max(0.01), self.near, self.far) * Mat4::look_at_rh(self.eye, self.target, self.up)
    }
}

struct Offscreen {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: (u32, u32),
}

impl Offscreen {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Offscreen {
        Offscreen::with_format(device, w, h, SHOT_FORMAT)
    }

    /// Any 4-byte colour format (use a non-sRGB one to test that path).
    fn with_format(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> Offscreen {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("charview_offscreen"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Offscreen { texture, view, size: (w, h) }
    }

    /// Copy the texture back as tightly packed RGBA8 rows.
    fn read_rgba(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<u8>, String> {
        let (w, h) = self.size;
        let bpr = (w * 4).div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("charview_readback"),
            size: (bpr * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("charview_readback") });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &self.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit(std::iter::once(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("map failed: {e}"))?;
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            let o = (y * bpr) as usize;
            out.extend_from_slice(&data[o..o + (w * 4) as usize]);
        }
        drop(data);
        staging.unmap();
        Ok(out)
    }
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: String,
}

fn headless() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all()),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no adapter");
    let info = adapter.get_info();
    let adapter_s = format!("{} ({:?}, {:?}, driver {} {})", info.name, info.backend, info.device_type, info.driver, info.driver_info);
    eprintln!("adapter: {adapter_s}");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("charview"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .expect("device");
    Gpu { device, queue, adapter: adapter_s }
}

fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().unwrap();
    wr.write_image_data(rgba).unwrap();
    wr.finish().unwrap();
}

/// Half-size copy (2x2 box) for contact sheets.
fn half(w: u32, h: u32, src: &[u8]) -> Vec<u8> {
    let (hw, hh) = (w / 2, h / 2);
    let mut out = vec![0u8; (hw * hh * 4) as usize];
    for y in 0..hh {
        for x in 0..hw {
            for c in 0..4 {
                let mut s = 0u32;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    s += src[(((y * 2 + dy) * w + x * 2 + dx) * 4 + c) as usize] as u32;
                }
                out[((y * hw + x) * 4 + c) as usize] = (s / 4) as u8;
            }
        }
    }
    out
}

fn sheet(path: &Path, w: u32, h: u32, cols: u32, frames: &[Vec<u8>]) {
    let (tw, th) = (w / 2, h / 2);
    let rows = (frames.len() as u32).div_ceil(cols);
    let (sw, sh) = (tw * cols, th * rows);
    let mut out = vec![0u8; (sw * sh * 4) as usize];
    for (k, f) in frames.iter().enumerate() {
        let t = half(w, h, f);
        let (ox, oy) = ((k as u32 % cols) * tw, (k as u32 / cols) * th);
        for y in 0..th {
            let d = (((oy + y) * sw + ox) * 4) as usize;
            out[d..d + (tw * 4) as usize].copy_from_slice(&t[(y * tw * 4) as usize..((y + 1) * tw * 4) as usize]);
        }
    }
    write_png(path, sw, sh, &out);
}

const SKY: [f32; 3] = [0.55, 0.72, 0.95];
const TINTS: [[f32; 3]; 8] = [
    [1.0, 1.0, 1.0],
    [1.0, 0.78, 0.74],
    [0.78, 0.9, 1.0],
    [1.0, 1.0, 0.72],
    [0.8, 1.0, 0.8],
    [1.0, 0.86, 1.0],
    [0.92, 0.82, 0.7],
    [0.75, 0.75, 0.9],
];

type Tints = [[f32; 3]; TINT_SLOTS];
type Placed = (Mat4, Tints);

/// A kit drawn on the character: its renderer handle, how it follows the
/// character's pose, and which of its parts to draw.
struct Kit {
    handle: usize,
    attach: Attachment,
    parts: u64,
}

/// One posed instance: the character's palette and, with a kit, the kit's.
struct Posed {
    pal: Vec<Mat4>,
    kit: Vec<Mat4>,
}

struct Ctx {
    gpu: Gpu,
    cr: CharacterRenderer,
    msaa: u32,
    asset: CharacterAsset,
    ground: usize,
    clip: Option<usize>,
    /// Crossfade source clip (`--from`).
    from: Option<usize>,
    /// Local rotations added on top of the clip (`--turn`).
    turns: Vec<(usize, Quat)>,
    parts: u64,
    tints: Tints,
    kit: Option<Kit>,
    focus: Option<usize>,
    zoom: f32,
    view_deg: Option<f32>,
    strip_frames: usize,
    height: f32,
    out: PathBuf,
    prefix: String,
    look_tag: &'static str,
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// `#rrggbb[/div]` (sRGB, made linear, divided) or `r,g,b` (linear).
fn parse_colour(v: &str) -> [f32; 3] {
    if let Some(hex) = v.strip_prefix('#') {
        let (hex, div) = hex.split_once('/').map_or((hex, 1.0), |(h, d)| (h, d.parse::<f32>().expect("tint divisor")));
        let n = u32::from_str_radix(hex, 16).expect("tint #rrggbb");
        let ch = |k: u32| srgb_to_linear(((n >> k) & 255) as f32 / 255.0) / div;
        [ch(16), ch(8), ch(0)]
    } else {
        let c: Vec<f32> = v.split(',').map(|x| x.trim().parse().expect("tint r,g,b")).collect();
        [c[0], c[1], c[2]]
    }
}

/// `name=value`.
fn split_eq(v: &str) -> (&str, &str) {
    v.split_once('=').unwrap_or_else(|| panic!("expected name=value, got {v}"))
}

/// Tint slot rules: exact material names, or prefixes ending in `*`.
fn slot_of(rules: &[(String, usize)], name: &str) -> Option<usize> {
    rules.iter().find(|(r, _)| r.strip_suffix('*').map_or(r == name, |p| name.starts_with(p))).map(|&(_, s)| s)
}

fn parts_of(asset: &CharacterAsset, list: &Option<String>, what: &str) -> u64 {
    let Some(list) = list else { return ALL_PARTS };
    let names: Vec<&str> = list.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    for n in &names {
        if asset.part_index(n).is_none() {
            panic!("{what} has no part {n}; parts: {:?}", asset.parts.iter().map(|p| &p.name).collect::<Vec<_>>());
        }
    }
    asset.part_mask(&names)
}

impl Ctx {
    /// The character (and kit) posed at `t`: the clip, crossfaded from `--from`
    /// by `fade` when given, with the `--turn` rotations on top.
    fn posed(&self, t: f32, fade: Option<f32>) -> Posed {
        let mut pose = Pose::default();
        self.asset.sample(self.clip, t, &mut pose);
        if let (Some(from), Some(w)) = (self.from, fade) {
            let mut src = Pose::default();
            self.asset.sample(Some(from), t, &mut src);
            src.blend(&pose, w);
            pose = src;
        }
        for &(n, q) in &self.turns {
            pose.rotate(n, q);
        }
        let mut world = Vec::new();
        self.asset.model_space(&pose, &mut world);
        let mut pal = Vec::new();
        self.asset.palette_from(&world, &mut pal);
        let mut kit = Vec::new();
        if let Some(k) = &self.kit {
            k.attach.palette(&world, &mut kit);
        }
        Posed { pal, kit }
    }

    /// Where the camera aims: the `--focus` node at rest, else half height.
    fn aim(&self) -> Vec3 {
        match self.focus {
            Some(n) => (self.model(Vec3::ZERO, 0.0) * self.asset.node_transform(&self.asset.rest_pose(), n)).w_axis.truncate(),
            None => Vec3::new(0.0, self.height * 0.5, 0.0),
        }
    }

    fn model(&self, pos: Vec3, yaw: f32) -> Mat4 {
        Mat4::from_translation(pos) * Mat4::from_rotation_y(yaw) * Mat4::from_scale(Vec3::splat(self.height)) * self.asset.fit
    }

    fn duration(&self) -> f32 {
        self.clip.map(|c| self.asset.clips[c].duration).unwrap_or(1.0)
    }

    /// Instances on a grid, each at its own animation phase: (poses, placements, radius).
    fn crowd(&self, n: usize, t: f32) -> (Vec<Posed>, Vec<Placed>, f32) {
        let foot = self.asset.extent.x.max(self.asset.extent.z) * self.height;
        // Spacing allows for the yaw jitter (up to 0.45 rad) on long bodies.
        let (ex, ez) = (self.asset.extent.x * self.height, self.asset.extent.z * self.height);
        let (sx, sz) = (((ex + ez * 0.45) * 1.3).max(self.height * 0.5), ((ez + ex * 0.45) * 1.15).max(self.height * 0.5));
        let cols = (n as f32).sqrt().ceil() as usize;
        let rows = n.div_ceil(cols);
        let mut pals = Vec::new();
        let mut models = Vec::new();
        for i in 0..n {
            let (cx, cz) = ((i % cols) as f32 - (cols - 1) as f32 * 0.5, (i / cols) as f32 - (rows - 1) as f32 * 0.5);
            let pos = Vec3::new(cx * sx, 0.0, cz * sz);
            let yaw = (i as f32 * 2.399).sin() * 0.45;
            let phase = i as f32 / n as f32 * self.duration();
            pals.push(self.posed(t + phase, None));
            // Slot 0 varies per instance, as a multiplier on the chosen tint.
            let mut tints = self.tints;
            tints[0] = std::array::from_fn(|c| tints[0][c] * TINTS[i % TINTS.len()][c]);
            models.push((self.model(pos, yaw), tints));
        }
        let r = 0.5 * ((cols as f32 * sx).powi(2) + (rows as f32 * sz).powi(2)).sqrt() + foot * 0.25;
        (pals, models, r)
    }

    fn frame(&mut self, off: &Offscreen, cam: &Camera, pals: &[Posed], models: &[Placed], ground_r: f32) {
        let gm = Mat4::from_scale(Vec3::new(ground_r, 1.0, ground_r));
        let ident = [Mat4::IDENTITY];
        let mut draws = vec![CharDraw { outline: false, ..CharDraw::new(self.ground, gm, &ident) }];
        // Characters first, then their kits: adjacent instances of one asset share draws.
        for (p, (m, tints)) in pals.iter().zip(models) {
            draws.push(CharDraw { tints: *tints, parts: self.parts, ..CharDraw::new(0, *m, &p.pal) });
        }
        if let Some(k) = &self.kit {
            for (p, (m, tints)) in pals.iter().zip(models) {
                draws.push(CharDraw { tints: *tints, parts: k.parts, ..CharDraw::new(k.handle, *m, &p.kit) });
            }
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let sun = Vec3::new(0.45, 0.8, 0.55);
        let view = CharView::studio(cam.view_proj(off.size.0 as f32 / off.size.1 as f32), cam.eye, sun, off.size);
        self.cr.render(&self.gpu.device, &self.gpu.queue, &mut enc, &off.view, self.msaa, &view, SKY, &draws);
        self.gpu.queue.submit(std::iter::once(enc.finish()));
    }

    #[allow(clippy::too_many_arguments)]
    fn shot(&mut self, name: &str, off: &Offscreen, cam: &Camera, pals: &[Posed], models: &[Placed], ground_r: f32) -> Vec<u8> {
        self.frame(off, cam, pals, models, ground_r);
        let rgba = off.read_rgba(&self.gpu.device, &self.gpu.queue).expect("readback");
        let path = self.out.join(format!("{}_{}_{}.png", self.prefix, self.look_tag, name));
        write_png(&path, off.size.0, off.size.1, &rgba);
        eprintln!("wrote {}", path.display());
        rgba
    }

    fn orbit(&self, angle: f32, radius: f32, target: Vec3, elev: f32, aspect: f32) -> Camera {
        let fov = 35f32.to_radians();
        let hfov = 2.0 * ((fov * 0.5).tan() * aspect).atan();
        let d = radius / (fov.min(hfov) * 0.5).tan() * 1.05;
        let dir = Vec3::new(angle.sin(), elev, angle.cos()).normalize();
        Camera { eye: target + dir * d, target, up: Vec3::Y, fov_y: fov, near: 0.05, far: d * 4.0 + 50.0 }
    }

    fn single_radius(&self) -> f32 {
        0.5 * (self.asset.extent * self.height).length() * self.zoom
    }

    fn one(&self) -> Vec<Placed> {
        vec![(self.model(Vec3::ZERO, 0.0), self.tints)]
    }
}

fn pctl(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * p).round() as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!("usage: charview <file.glb> <out_dir> <prefix> [opts] <turntable|strip|crowd|timing|info>...");
        std::process::exit(2);
    }
    let (file, out, prefix) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]), args[2].clone());
    let (mut anim, mut plain, mut height, mut max_tex, mut msaa, mut frames) = (None, false, 1.8f32, 2048u32, 4u32, 600usize);
    let mut counts = vec![1usize, 8, 16];
    let mut cmds = Vec::new();
    let (mut slot_rules, mut tints): (Vec<(String, usize)>, Tints) = (Vec::new(), [[1.0; 3]; TINT_SLOTS]);
    let (mut parts, mut kit_file, mut kit_parts, mut anchors, mut turns) = (None, None, None, Vec::<(String, String)>::new(), Vec::<(String, Vec3)>::new());
    let (mut from, mut focus, mut zoom, mut view_deg, mut strip_frames) = (None, None, 1.0f32, None, 6usize);
    let mut it = args[3..].iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().expect("missing value").clone();
        match a.as_str() {
            "--anim" => anim = Some(val()),
            "--plain" => plain = true,
            "--height" => height = val().parse().unwrap(),
            "--max-tex" => max_tex = val().parse().unwrap(),
            "--msaa" => msaa = val().parse().unwrap(),
            "--frames" => frames = val().parse().unwrap(),
            "--count" => counts = vec![val().parse().unwrap()],
            "--tint-slot" => {
                let v = val();
                let (m, k) = split_eq(&v);
                slot_rules.push((m.to_string(), k.parse().expect("slot")));
            }
            "--tint" => {
                let v = val();
                let (k, c) = split_eq(&v);
                tints[k.parse::<usize>().expect("slot").min(TINT_SLOTS - 1)] = parse_colour(c);
            }
            "--parts" => parts = Some(val()),
            "--kit" => kit_file = Some(PathBuf::from(val())),
            "--kit-parts" => kit_parts = Some(val()),
            "--anchor" => {
                let v = val();
                let (p, n) = split_eq(&v);
                anchors.push((p.to_string(), n.to_string()));
            }
            "--turn" => {
                let v = val();
                let (n, d) = split_eq(&v);
                let d: Vec<f32> = d.split(',').map(|x| x.trim().parse().expect("degrees")).collect();
                turns.push((n.to_string(), Vec3::new(d[0], d[1], d[2])));
            }
            "--from" => from = Some(val()),
            "--focus" => focus = Some(val()),
            "--zoom" => zoom = val().parse().unwrap(),
            "--view" => view_deg = Some(val().parse().unwrap()),
            "--strip-frames" => strip_frames = val().parse().unwrap(),
            c => cmds.push(c.to_string()),
        }
    }

    let gpu = headless();
    let t0 = Instant::now();
    let (mut asset, st) = CharacterAsset::load(&file, max_tex).unwrap_or_else(|e| panic!("load {}: {e}", file.display()));
    let slotted = asset.assign_tint_slots(|m| slot_of(&slot_rules, m));
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "loaded {} in {load_ms:.0} ms: {} triangles, {} vertices, {} joints, skinned {}, {} materials, {} textures ({:.1} MB RGBA8 with mips), clips {:?}",
        file.file_name().unwrap().to_string_lossy(),
        st.triangles,
        st.vertices,
        st.joints,
        asset.skinned,
        asset.materials.len(),
        asset.images.len(),
        st.texture_bytes as f64 / 1e6,
        asset.clips.iter().map(|c| format!("{} {:.2}s", c.name, c.duration)).collect::<Vec<_>>()
    );
    println!("raw position bounds {:?}  rest-pose skinned bounds {:?}  fitted extent {:?}", asset.raw_bounds, asset.rest_bounds, asset.extent);
    println!(
        "parts {:?}; materials {:?}; {slotted} with a tint slot",
        asset.parts.iter().map(|p| &p.name).collect::<Vec<_>>(),
        asset.materials.iter().map(|m| format!("{} {:?}{}", m.name.as_deref().unwrap_or("?"), m.alpha, m.tint_slot.map_or(String::new(), |s| format!(" slot {s}")))).collect::<Vec<_>>()
    );
    let clip = anim.as_deref().map(|a| asset.clip_index(a).unwrap_or_else(|| panic!("no clip {a}")));
    let from = from.as_deref().map(|a| asset.clip_index(a).unwrap_or_else(|| panic!("no clip {a}")));
    let node = |n: &str| asset.node_index(n).unwrap_or_else(|| panic!("no node {n}"));
    let turns: Vec<(usize, Quat)> =
        turns.iter().map(|(n, d)| (node(n), Quat::from_euler(EulerRot::XYZ, d.x.to_radians(), d.y.to_radians(), d.z.to_radians()))).collect();
    let focus = focus.as_deref().map(node);
    let parts = parts_of(&asset, &parts, "the character");

    let mut cr = CharacterRenderer::new(&gpu.device, &gpu.queue, SHOT_FORMAT, wgpu::TextureFormat::Depth24Plus, 1);
    cr.look.toon = !plain;
    let t1 = Instant::now();
    cr.load(&gpu.device, &gpu.queue, &asset);
    let ground = cr.load(&gpu.device, &gpu.queue, &CharacterAsset::ground_disc(1.0, [0.80, 0.70, 0.50]));
    let kit = kit_file.map(|f| {
        let (mut k, ks) = CharacterAsset::load(&f, max_tex).unwrap_or_else(|e| panic!("load {}: {e}", f.display()));
        let slotted = k.assign_tint_slots(|m| slot_of(&slot_rules, m));
        let pairs: Vec<(&str, &str)> = anchors.iter().map(|(p, n)| (p.as_str(), n.as_str())).collect();
        let attach = k.attach_to(&asset, &pairs);
        println!(
            "kit {}: {} triangles, {} joints, parts {:?}, {slotted} materials with a tint slot, unmatched {:?}",
            f.display(),
            ks.triangles,
            ks.joints,
            k.parts.iter().map(|p| &p.name).collect::<Vec<_>>(),
            attach.unmatched
        );
        let parts = parts_of(&k, &kit_parts, "the kit");
        let handle = cr.load(&gpu.device, &gpu.queue, &k);
        Kit { handle, attach, parts }
    });
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    println!("upload {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
    let adapter = gpu.adapter.clone();
    let mut cx = Ctx {
        gpu,
        cr,
        msaa,
        asset,
        ground,
        clip,
        from,
        turns,
        parts,
        tints,
        kit,
        focus,
        zoom,
        view_deg,
        strip_frames,
        height,
        out,
        prefix,
        look_tag: if plain { "plain" } else { "toon" },
    };

    let (w, h) = (1280u32, 720u32);
    let aspect = w as f32 / h as f32;
    for cmd in &cmds {
        match cmd.as_str() {
            "info" => {}
            "turntable" => {
                let off = Offscreen::new(&cx.gpu.device, w, h);
                let p = cx.posed(cx.duration() * 0.25, Some(1.0));
                let models = cx.one();
                let r = cx.single_radius();
                let aim = cx.aim();
                let ground_r = 0.5 * (cx.asset.extent * cx.height).length() * 1.6;
                let start = cx.view_deg.unwrap_or(0.0).to_radians();
                let mut shots = Vec::new();
                for k in 0..8 {
                    let cam = cx.orbit(start + k as f32 * TAU / 8.0, r, aim, 0.22, aspect);
                    shots.push(cx.shot(&format!("turntable_{k}"), &off, &cam, std::slice::from_ref(&p), &models, ground_r));
                }
                sheet(&cx.out.join(format!("{}_{}_turntable_sheet.png", cx.prefix, cx.look_tag)), w, h, 4, &shots);
            }
            "strip" | "crossfade" => {
                // crossfade: the fade from --from to --anim runs from 0 to 1 over
                // the frames, while time runs over one loop of --anim.
                let fade = cmd == "crossfade";
                let off = Offscreen::new(&cx.gpu.device, w, h);
                let models = cx.one();
                let r = cx.single_radius();
                let ground_r = 0.5 * (cx.asset.extent * cx.height).length() * 1.6;
                let cam = cx.orbit(cx.view_deg.map_or(PI * 0.3, f32::to_radians), r, cx.aim(), 0.18, aspect);
                let n = cx.strip_frames.max(2);
                let mut shots = Vec::new();
                for k in 0..n {
                    let w = k as f32 / (n - 1) as f32;
                    let p = if fade { cx.posed(w * cx.duration(), Some(w)) } else { cx.posed(k as f32 * cx.duration() / n as f32, Some(1.0)) };
                    shots.push(cx.shot(&format!("{cmd}_{k}"), &off, &cam, std::slice::from_ref(&p), &models, ground_r));
                }
                sheet(&cx.out.join(format!("{}_{}_{cmd}_sheet.png", cx.prefix, cx.look_tag)), w, h, if n.is_multiple_of(4) { 4 } else { 3 }, &shots);
            }
            "crowd" => {
                let off = Offscreen::new(&cx.gpu.device, w, h);
                for &n in &counts {
                    let (pals, models, r) = cx.crowd(n, 0.3);
                    let cam = cx.orbit(0.35, r * 0.8, Vec3::new(0.0, cx.height * 0.4, 0.0), 0.42, aspect);
                    cx.shot(&format!("crowd_{n:02}"), &off, &cam, &pals, &models, r * 2.5);
                    println!("crowd {n}: {} draws, {} triangles", cx.cr.last_stats.0, cx.cr.last_stats.1);
                }
            }
            "timing" => {
                println!("timing on {adapter}, MSAA {msaa}x, look {}, {frames} frames after 30 warm-up", cx.look_tag);
                println!("| instances | size | draws | triangles | avg ms | p99 ms | max ms | CPU pose avg ms |");
                println!("|---|---|---|---|---|---|---|---|");
                for (w, h) in [(1280u32, 720u32), (1920, 1080)] {
                    let off = Offscreen::new(&cx.gpu.device, w, h);
                    let aspect = w as f32 / h as f32;
                    for &n in &counts {
                        let (_, _, r) = cx.crowd(n, 0.0);
                        let cam = cx.orbit(0.35, r * 0.8, Vec3::new(0.0, cx.height * 0.4, 0.0), 0.42, aspect);
                        let mut times = Vec::with_capacity(frames);
                        let mut pose_ms = 0.0;
                        for f in 0..frames + 30 {
                            let t = f as f32 / 60.0;
                            let s = Instant::now();
                            let (pals, models, r) = cx.crowd(n, t);
                            let pose = s.elapsed().as_secs_f64() * 1e3;
                            cx.frame(&off, &cam, &pals, &models, r * 2.5);
                            let _ = cx.gpu.device.poll(wgpu::PollType::wait_indefinitely());
                            if f >= 30 {
                                times.push(s.elapsed().as_secs_f64() * 1e3);
                                pose_ms += pose;
                            }
                        }
                        let avg = times.iter().sum::<f64>() / times.len() as f64;
                        let p99 = pctl(&mut times, 0.99);
                        let mx = times.last().copied().unwrap_or(0.0);
                        println!(
                            "| {n} | {w}x{h} | {} | {} | {avg:.2} | {p99:.2} | {mx:.2} | {:.3} |",
                            cx.cr.last_stats.0,
                            cx.cr.last_stats.1,
                            pose_ms / frames as f64
                        );
                    }
                }
            }
            other => eprintln!("unknown command {other}"),
        }
    }
}
