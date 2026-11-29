//! Rich riders (feature `characters`): the race-side glue that seats a loaded
//! [`CharacterAsset`] on an ostrich in place of the built-in jockey's body.
//!
//! The rider rides in the built-in jockey's frame (so it follows the bird's
//! hip bob, pitch, lean, knock-offs, tumbles and remount leaps), anchored by
//! its hip joint on the jockey's hip point. Its clip is sampled by the bird's
//! gait phase: one loop of the clip is one gait cycle (two steps). The saddle
//! and any held prop (laptop, printer, cake) stay the built-in meshes. A jockey
//! on foot keeps the built-in running figure.

use crate::character::{CharDraw, CharView, CharacterAsset, CharacterRenderer};
use crate::types::OstrichPose;
use glam::{Mat4, Vec3};

/// The built-in jockey's hip height in its frame (`riders::jockey`).
const HIP_Y: f32 = 0.62;
/// Standing height of the rich rider in jockey units: seated, its head then
/// tops out about where the built-in jockey's helmet does.
const HEIGHT: f32 = 2.1;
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
        let anchor = Mat4::from_translation(Vec3::Y * HIP_Y) * Mat4::from_scale(Vec3::splat(k)) * Mat4::from_translation(-hip_pt);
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
        self.pending.push((frame * self.anchor, t));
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
