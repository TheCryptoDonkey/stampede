//! Viewer for rigged characters: no window, renders offscreen, writes PNGs
//! and prints timing.
//!
//! cargo run -p character-render --example charview --release -- \
//!     <file.glb> <out_dir> <prefix> [--anim <name|index>] [--plain] [--height m]
//!     [--max-tex px] [--msaa 1|4] [--frames n] [--count n (default 1, 8, 16)] <turntable|strip|crowd|timing|info>...
//! Env: WGPU_BACKEND=gl to force the GL backend.

use glam::{Mat4, Vec3};
use character_render::{CharDraw, CharView, CharacterAsset, CharacterRenderer};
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

type Placed = (Mat4, [f32; 3]);

struct Ctx {
    gpu: Gpu,
    cr: CharacterRenderer,
    msaa: u32,
    asset: CharacterAsset,
    ground: usize,
    clip: Option<usize>,
    height: f32,
    out: PathBuf,
    prefix: String,
    look_tag: &'static str,
}

impl Ctx {
    fn model(&self, pos: Vec3, yaw: f32) -> Mat4 {
        Mat4::from_translation(pos) * Mat4::from_rotation_y(yaw) * Mat4::from_scale(Vec3::splat(self.height)) * self.asset.fit
    }

    fn duration(&self) -> f32 {
        self.clip.map(|c| self.asset.clips[c].duration).unwrap_or(1.0)
    }

    /// Instances on a grid, each at its own animation phase: (palettes, placements, radius).
    fn crowd(&self, n: usize, t: f32) -> (Vec<Vec<glam::Mat4>>, Vec<Placed>, f32) {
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
            let mut p = Vec::new();
            self.asset.pose(self.clip, t + phase, &mut p);
            pals.push(p);
            models.push((self.model(pos, yaw), TINTS[i % TINTS.len()]));
        }
        let r = 0.5 * ((cols as f32 * sx).powi(2) + (rows as f32 * sz).powi(2)).sqrt() + foot * 0.25;
        (pals, models, r)
    }

    fn frame(&mut self, off: &Offscreen, cam: &Camera, pals: &[Vec<Mat4>], models: &[Placed], ground_r: f32) {
        let gm = Mat4::from_scale(Vec3::new(ground_r, 1.0, ground_r));
        let ident = [Mat4::IDENTITY];
        let mut draws = vec![CharDraw { asset: self.ground, model: gm, tint: [1.0; 3], palette: &ident, outline: false }];
        for (p, (m, tint)) in pals.iter().zip(models) {
            draws.push(CharDraw { asset: 0, model: *m, tint: *tint, palette: p, outline: true });
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        let sun = Vec3::new(0.45, 0.8, 0.55);
        let view = CharView::studio(cam.view_proj(off.size.0 as f32 / off.size.1 as f32), cam.eye, sun, off.size);
        self.cr.render(&self.gpu.device, &self.gpu.queue, &mut enc, &off.view, self.msaa, &view, SKY, &draws);
        self.gpu.queue.submit(std::iter::once(enc.finish()));
    }

    #[allow(clippy::too_many_arguments)]
    fn shot(&mut self, name: &str, off: &Offscreen, cam: &Camera, pals: &[Vec<Mat4>], models: &[Placed], ground_r: f32) -> Vec<u8> {
        self.frame(off, cam, pals, models, ground_r);
        let rgba = off.read_rgba(&self.gpu.device, &self.gpu.queue).expect("readback");
        let path = self.out.join(format!("{}_{}_{}.png", self.prefix, self.look_tag, name));
        write_png(&path, off.size.0, off.size.1, &rgba);
        eprintln!("wrote {}", path.display());
        rgba
    }

    fn orbit(&self, angle: f32, radius: f32, aim_y: f32, elev: f32, aspect: f32) -> Camera {
        let fov = 35f32.to_radians();
        let hfov = 2.0 * ((fov * 0.5).tan() * aspect).atan();
        let d = radius / (fov.min(hfov) * 0.5).tan() * 1.05;
        let dir = Vec3::new(angle.sin(), elev, angle.cos()).normalize();
        let target = Vec3::new(0.0, aim_y, 0.0);
        Camera { eye: target + dir * d, target, up: Vec3::Y, fov_y: fov, near: 0.05, far: d * 4.0 + 50.0 }
    }

    fn single_radius(&self) -> f32 {
        0.5 * (self.asset.extent * self.height).length()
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
            c => cmds.push(c.to_string()),
        }
    }

    let gpu = headless();
    let t0 = Instant::now();
    let (asset, st) = CharacterAsset::load(&file, max_tex).unwrap_or_else(|e| panic!("load {}: {e}", file.display()));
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
    let clip = anim.as_deref().map(|a| asset.clip_index(a).unwrap_or_else(|| panic!("no clip {a}")));

    let mut cr = CharacterRenderer::new(&gpu.device, &gpu.queue, SHOT_FORMAT, wgpu::TextureFormat::Depth24Plus, 1);
    cr.look.toon = !plain;
    let t1 = Instant::now();
    cr.load(&gpu.device, &gpu.queue, &asset);
    let ground = cr.load(&gpu.device, &gpu.queue, &CharacterAsset::ground_disc(1.0, [0.80, 0.70, 0.50]));
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    println!("upload {:.0} ms", t1.elapsed().as_secs_f64() * 1e3);
    let adapter = gpu.adapter.clone();
    let mut cx = Ctx { gpu, cr, msaa, asset, ground, clip, height, out, prefix, look_tag: if plain { "plain" } else { "toon" } };

    let (w, h) = (1280u32, 720u32);
    let aspect = w as f32 / h as f32;
    for cmd in &cmds {
        match cmd.as_str() {
            "info" => {}
            "turntable" => {
                let off = Offscreen::new(&cx.gpu.device, w, h);
                let mut p = Vec::new();
                cx.asset.pose(cx.clip, cx.duration() * 0.25, &mut p);
                let models = vec![(cx.model(Vec3::ZERO, 0.0), [1.0; 3])];
                let r = cx.single_radius();
                let aim = cx.height * 0.5;
                let mut shots = Vec::new();
                for k in 0..8 {
                    let cam = cx.orbit(k as f32 * TAU / 8.0, r, aim, 0.22, aspect);
                    shots.push(cx.shot(&format!("turntable_{k}"), &off, &cam, std::slice::from_ref(&p), &models, r * 1.6));
                }
                sheet(&cx.out.join(format!("{}_{}_turntable_sheet.png", cx.prefix, cx.look_tag)), w, h, 4, &shots);
            }
            "strip" => {
                let off = Offscreen::new(&cx.gpu.device, w, h);
                let models = vec![(cx.model(Vec3::ZERO, 0.0), [1.0; 3])];
                let r = cx.single_radius();
                let cam = cx.orbit(PI * 0.3, r, cx.height * 0.5, 0.18, aspect);
                let mut shots = Vec::new();
                for k in 0..6 {
                    let mut p = Vec::new();
                    cx.asset.pose(cx.clip, k as f32 * cx.duration() / 6.0, &mut p);
                    shots.push(cx.shot(&format!("strip_{k}"), &off, &cam, std::slice::from_ref(&p), &models, r * 1.6));
                }
                sheet(&cx.out.join(format!("{}_{}_strip_sheet.png", cx.prefix, cx.look_tag)), w, h, 3, &shots);
            }
            "crowd" => {
                let off = Offscreen::new(&cx.gpu.device, w, h);
                for &n in &counts {
                    let (pals, models, r) = cx.crowd(n, 0.3);
                    let cam = cx.orbit(0.35, r * 0.8, cx.height * 0.4, 0.42, aspect);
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
                        let cam = cx.orbit(0.35, r * 0.8, cx.height * 0.4, 0.42, aspect);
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
