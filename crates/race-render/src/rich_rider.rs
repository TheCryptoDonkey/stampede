//! Rich riders (feature `characters`): the race-side glue that seats a loaded
//! [`CharacterAsset`] on an ostrich in place of the built-in jockey's body.
//!
//! The rider rides in the built-in jockey's frame (so it follows the bird's
//! hip bob, pitch, lean, knock-offs, tumbles and remount leaps), anchored by
//! its hip joint on top of the bird's back. Its clip is sampled by the bird's
//! gait phase: one loop of the clip is one gait cycle (two steps). The saddle
//! and any held prop (laptop, printer, cake) stay the built-in meshes. A jockey
//! on foot keeps the built-in running figure.

use crate::character::{CharDraw, CharView, CharacterAsset, CharacterRenderer};
use crate::types::OstrichPose;
use glam::{Mat4, Vec3};

/// Where the rider's hip joint sits in the jockey frame: on top of the bird's
/// back (the body's top is at about 0.76 there), a little forward of the
/// built-in jockey's seat so the shins hang in front of the wings. The asset's
/// `Ride` clip (`ride.py`) places hands and feet for exactly this seat.
const HIP_Y: f32 = 1.02;
const SEAT_Z: f32 = 0.32;
/// Standing height of the rich rider in jockey units.
const HEIGHT: f32 = 2.1;
/// In a tucked jump the bird pitches forward and pulls its head back: the
/// rider sits back by this much (radians, times the tuck) about its hips.
const LEAN_BACK: f32 = 0.22;
/// The clip a rider plays; without it, the rest pose.
const CLIP: &str = "Ride";
/// The joint the rider is anchored by.
const HIP_JOINT: &str = "hips";

/// What was loaded, for the log.
#[derive(Clone, Debug)]
pub struct RichRiderInfo {
    pub triangles: usize,
    pub joints: usize,
    /// The clip played, if the asset has one called "Ride".
    pub clip: Option<String>,
    /// Largest base-colour texture side, in pixels.
    pub texture_px: u32,
    /// Whether the asset had a "hips" joint to anchor by (else the middle of its rest bounds).
    pub hip_joint: bool,
}

pub(crate) struct RichRiders {
    gpu: CharacterRenderer,
    asset: CharacterAsset,
    handle: usize,
    clip: Option<usize>,
    /// Character model space to the jockey frame.
    anchor: Mat4,
    /// This frame's riders: model matrix and clip time.
    pending: Vec<(Mat4, f32)>,
    palettes: Vec<Vec<Mat4>>,
}

impl RichRiders {
    /// `views`: how many cameras a frame uses (main and mirror).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, depth_format: wgpu::TextureFormat, views: usize, asset: &CharacterAsset) -> (RichRiders, RichRiderInfo) {
        let mut gpu = CharacterRenderer::new(device, queue, format, depth_format, views);
        let handle = gpu.load(device, queue, asset);
        let clip = asset.clip_index(CLIP);
        let (lo, hi) = asset.rest_bounds;
        let hip = asset.node_rest_position(HIP_JOINT);
        let hip_pt = hip.unwrap_or(Vec3::new((lo.x + hi.x) * 0.5, lo.y + (hi.y - lo.y) * 0.5, (lo.z + hi.z) * 0.5));
        let k = HEIGHT / (hi.y - lo.y).max(1e-6);
        // The character faces +Z (glTF's front), as the jockey frame does.
        let anchor = Mat4::from_translation(Vec3::new(0.0, HIP_Y, SEAT_Z)) * Mat4::from_scale(Vec3::splat(k)) * Mat4::from_translation(-hip_pt);
        let info = RichRiderInfo {
            triangles: asset.indices.len() / 3,
            joints: asset.joint_count(),
            clip: clip.map(|c| asset.clips[c].name.clone()),
            texture_px: asset.images.iter().map(|i| i.w.max(i.h)).max().unwrap_or(0),
            hip_joint: hip.is_some(),
        };
        (RichRiders { gpu, asset: asset.clone(), handle, clip, anchor, pending: Vec::new(), palettes: Vec::new() }, info)
    }

    /// Is `p`'s rider drawn rich? Only a mounted jockey asked for it.
    pub fn wants(p: &OstrichPose) -> bool {
        p.rich_rider && p.jockey && !p.dismounted
    }

    pub fn begin_frame(&mut self) {
        self.pending.clear();
    }

    /// Seat a rich rider on `p` this frame.
    pub fn push(&mut self, p: &OstrichPose) {
        if self.pending.len() >= CharacterRenderer::MAX_INSTANCES {
            return;
        }
        let frame = crate::riders::jockey_frame(p, crate::ostrich::seat(p));
        let t = self.clip.map_or(0.0, |c| p.gait_phase.rem_euclid(1.0) * self.asset.clips[c].duration);
        let tuck = if p.airborne { p.tuck } else { p.tuck * 0.5 }.clamp(0.0, 1.0);
        let hip = Vec3::new(0.0, HIP_Y, SEAT_Z);
        let sit_back = Mat4::from_translation(hip) * Mat4::from_rotation_x(-LEAN_BACK * tuck) * Mat4::from_translation(-hip);
        self.pending.push((frame * sit_back * self.anchor, t));
    }

    pub fn count(&self) -> usize {
        self.pending.len()
    }

    /// Pose this frame's riders and upload them, with pipelines for `samples`.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, samples: &[u32]) {
        for &s in samples {
            self.gpu.ensure_samples(device, s);
        }
        self.palettes.resize_with(self.pending.len(), Vec::new);
        for (pal, &(_, t)) in self.palettes.iter_mut().zip(&self.pending) {
            self.asset.pose(self.clip, t, pal);
        }
        let draws: Vec<CharDraw<'_>> = self
            .pending
            .iter()
            .zip(&self.palettes)
            .map(|(&(model, _), pal)| CharDraw { asset: self.handle, model, tint: [1.0; 3], palette: pal, outline: true })
            .collect();
        self.gpu.prepare(queue, &draws);
    }

    pub fn set_view(&self, queue: &wgpu::Queue, view: usize, v: &CharView) {
        self.gpu.set_view(queue, view, v);
    }

    /// Record the riders into `pass` (after the opaque meshes, before the sky).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, samples: u32) -> (u32, u64) {
        if self.pending.is_empty() {
            return (0, 0);
        }
        self.gpu.draw(pass, view, samples)
    }
}

#[cfg(test)]
mod tests {
    use crate::types::OstrichPose;
    use glam::Vec3;

    /// Seat check helper: `STAMPEDE_BIRD_OBJ=<dir> cargo test -p race-render --features characters
    /// dump_bird -- --ignored` writes the bird (no jockey body) in the rider's frame as OBJ files,
    /// one per gait state, in Blender's axes (x, -z, y), so a Blender script can test the seated
    /// rider for overlap with every part of the bird.
    #[test]
    #[ignore]
    fn dump_bird() {
        let Some(dir) = std::env::var_os("STAMPEDE_BIRD_OBJ") else { return };
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut states: Vec<(String, OstrichPose)> = Vec::new();
        for speed in [0.0f32, 6.0, 14.0, 24.0, 32.0, 40.0] {
            for k in 0..12 {
                let p = OstrichPose { speed, gait_phase: k as f32 / 12.0, ..OstrichPose::default() };
                states.push((format!("s{speed:02.0}_p{k:02}"), p));
            }
        }
        for (name, tuck, look, bash, wheel) in [("air0", 0.0, 0.0, 0.0, 0.0), ("air1", 1.0, 0.0, 0.0, 0.0), ("look", 0.0, 1.0, 0.0, 0.0), ("bash", 0.0, 0.0, 1.0, 0.0), ("wheel", 0.0, 0.0, 0.0, 1.0)] {
            for k in 0..4 {
                let p = OstrichPose { speed: 24.0, gait_phase: k as f32 / 4.0, airborne: name.starts_with("air"), tuck, look_back: look, bash, wheel, ..OstrichPose::default() };
                states.push((format!("{name}_p{k}"), p));
            }
        }
        for (acc, an) in [(crate::types::Accessory::Scarf, "scarf"), (crate::types::Accessory::ChainShades, "chain")] {
            for speed in [0.0f32, 24.0, 40.0] {
                for k in 0..4 {
                    let p = OstrichPose { speed, gait_phase: k as f32 / 4.0, accessory: acc, ..OstrichPose::default() };
                    states.push((format!("{an}{speed:02.0}_p{k}"), p));
                }
            }
        }
        for (name, p) in &states {
            let frame = crate::riders::jockey_frame(p, crate::ostrich::seat(p)).inverse();
            let mut obj = String::new();
            let mut base = 1;
            let time = p.gait_phase * 0.7;
            for (i, part) in crate::ostrich::ostrich_parts_without_jockey_body(p, time).iter().enumerate() {
                let m = crate::meshes::build_mesh(part.mesh);
                obj.push_str(&format!("o {:?}_{i}\n", part.mesh));
                let to = frame * part.model;
                for v in &m.verts {
                    let q = to.transform_point3(Vec3::from(v.pos));
                    obj.push_str(&format!("v {:.4} {:.4} {:.4}\n", q.x, -q.z, q.y));
                }
                for t in m.idx.chunks(3) {
                    obj.push_str(&format!("f {} {} {}\n", t[0] + base, t[1] + base, t[2] + base));
                }
                base += m.verts.len() as u32;
            }
            std::fs::write(dir.join(format!("{name}.obj")), obj).unwrap();
        }
    }
}
