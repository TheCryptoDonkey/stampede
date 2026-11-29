//! The Nostrich (feature `characters`): the rigged bird that replaces the
//! procedural ostrich, its kit, and the rich rider on its saddle.
//!
//! - The whole-body motion (position, yaw, lean, slope pitch, knock-offs,
//!   tumbles, flips, near-camera scale) is the procedural rig's root; the
//!   speed lean is a pitch of the `body` bone. The legs come from the clips:
//!   `Run` sampled by the gait phase (one loop is one gait cycle), `Idle` when
//!   stopped and `Jump` by the tuck. The weights come from fields the game
//!   already eases (speed, tuck), so the crossfades need no state.
//! - Look-back, head-bash and the neck's reach at speed are turns of the neck
//!   and head bones on top of the clips.
//! - Tint slot 0 is the feather colour (`OstrichPose::body`), slot 1 the kit
//!   colour. The kit draws only the pieces in `OstrichPose::kit`.
//! - The rich rider sits on `anchor_saddle`, in the jockey's frame (so it is
//!   thrown, tumbles and leaps back on as the built-in jockey does); the
//!   built-in jockey sits on the same saddle.
//! - Both GLBs are our own art, compiled in.

use crate::character::{Attachment, CharDraw, CharView, CharacterAsset, CharacterRenderer, Pose};
use crate::color::srgb3_to_linear;
use crate::ostrich::OstrichPart;
use crate::types::{Kit, OstrichPose};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::PI;

const BIRD_GLB: &[u8] = include_bytes!("../../../assets/nostrich/nostrich.glb");
const KIT_GLB: &[u8] = include_bytes!("../../../assets/nostrich/nostrich_kit.glb");
/// Largest texture side kept from the GLBs.
const MAX_TEX: u32 = 1024;

/// Nostrich model units to game metres. The Nostrich is 3.73 units tall to the
/// top of its head; at 0.85 its eyes (2.85 m) and hips (1.19 m) sit where the
/// procedural bird's do at rest, so the chase camera frames it the same.
pub(crate) const SCALE: f32 = 0.85;
/// The rider's raw glTF space on the saddle, in Nostrich units: lifted from
/// `anchor_saddle` and scaled (the rider's own `ride_nostrich.py` seats it for
/// exactly this).
const RIDER_LIFT: f32 = 0.3189;
const RIDER_SCALE: f32 = 1.21;
/// The feather atlas's mean brightness: the feather slot is `linear(colour) / 0.824`.
const FEATHER_MEAN: f32 = 0.824;
/// The rider's clip, sampled by gait phase.
const RIDE_CLIP: &str = "Ride";
/// Where the built-in jockey's seat (y in its own frame) meets the top of the saddle.
const JOCKEY_SIT_Y: f32 = 0.50;
/// `jockey_frame` moves a seat 0.22 back; the seats below cancel that.
const JOCKEY_BACK: f32 = 0.22;
/// Look-back and bash turns, shared out from the neck's base to the head.
const TURN_SHARE: [f32; 7] = [0.22, 0.18, 0.15, 0.13, 0.12, 0.11, 0.09];

const KIT_HEAD_PARTS: [&str; 5] = ["", "kit_head_helmet", "kit_head_cap", "kit_head_crown", "kit_head_headphones"];
const KIT_EYE_PARTS: [&str; 3] = ["", "kit_eyes_goggles", "kit_eyes_shades"];
const KIT_NECK_PARTS: [&str; 4] = ["", "kit_neck_scarf", "kit_neck_bandana", "kit_neck_bowtie"];
const CLOTHS: [&str; 4] = ["plain", "stripes", "checks", "zap"];

/// How much longer than the clip's own the thighs swing at `speed` (1 = as authored). The Run
/// clip's stance sweep is 0.66 m whatever the speed, while the stride the game runs it at grows
/// to 6 m (the foot slid 2.7 times as far over the ground as it swept back at top speed); the
/// thighs swinging up to twice as far halves that, with the feet still reaching the ground.
fn leg_swing(speed: f32) -> f32 {
    1.0 + smooth(4.0, 28.0, speed)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Node indices looked up once.
struct Nodes {
    body: usize,
    /// `neck_1` … `neck_6`, then `head`.
    neck: [usize; 7],
    thigh: [usize; 2],
    /// The bend of each leg (the ostrich's "knee") and the toe.
    tarsus: [usize; 2],
    toe: [usize; 2],
    saddle: usize,
    eyes: usize,
}

/// The decoded bird and kit, shared by every renderer.
pub(crate) struct Assets {
    pub bird: CharacterAsset,
    pub kit: CharacterAsset,
    attach: Attachment,
    nodes: Nodes,
    run: Option<usize>,
    idle: Option<usize>,
    jump: Option<usize>,
    /// Rest rotation of every bird node in model space (to turn bones about model axes).
    rest_rot: Vec<Quat>,
    /// The bird's rest pose.
    rest: Pose,
    /// The bird's own mesh, without the kit pieces built into the rig file.
    bird_parts: u64,
    head_parts: [u64; 5],
    eye_parts: [u64; 3],
    neck_parts: [u64; 4],
    /// The saddle with each cloth pattern (copies of `kit_saddle`, see [`Assets::decode`]).
    cloth_parts: [u64; 4],
    /// Height of the top of the saddle above `anchor_saddle` (Nostrich units).
    saddle_top: f32,
}

impl Assets {
    fn decode() -> Result<Assets, String> {
        let (mut bird, _) = CharacterAsset::load_bytes(BIRD_GLB, MAX_TEX).map_err(|e| format!("nostrich.glb: {e}"))?;
        let (mut kit, _) = CharacterAsset::load_bytes(KIT_GLB, MAX_TEX).map_err(|e| format!("nostrich_kit.glb: {e}"))?;
        bird.assign_tint_slots(|m| match m {
            "tint_feather" => Some(0),
            _ if m.starts_with("tint_") => Some(1),
            _ => None,
        });
        kit.assign_tint_slots(|m| m.starts_with("tint_").then_some(1));

        // The saddle cloth: the file holds one saddle whose cloth uses
        // `tint_cloth_plain`, and the other patterns as unused materials. Add a
        // copy of the saddle's primitives per pattern, as its own part, so a
        // part mask picks the pattern.
        let saddle = kit.part_index("kit_saddle").ok_or("kit: no kit_saddle")?;
        let mat = |k: &CharacterAsset, n: &str| k.materials.iter().position(|m| m.name.as_deref() == Some(n));
        let plain = mat(&kit, "tint_cloth_plain").ok_or("kit: no tint_cloth_plain")?;
        let mut cloth_parts = [1u64 << saddle; 4];
        let saddle_prims: Vec<_> = kit.prims.iter().filter(|p| p.part == saddle).cloned().collect();
        for (k, name) in CLOTHS.iter().enumerate().skip(1) {
            let m = mat(&kit, &format!("tint_cloth_{name}")).ok_or_else(|| format!("kit: no tint_cloth_{name}"))?;
            let part = kit.parts.len();
            let mut copy = kit.parts[saddle].clone();
            copy.name = format!("kit_saddle_{name}");
            kit.parts.push(copy);
            for p in &saddle_prims {
                let mut q = p.clone();
                q.part = part;
                if q.material == plain {
                    q.material = m;
                }
                kit.prims.push(q);
            }
            cloth_parts[k] = 1 << part;
        }
        if kit.parts.len() > 64 {
            return Err("kit: more than 64 parts".into());
        }

        // Top of the saddle: its highest vertex near the middle, in anchor space.
        let mut saddle_top = f32::MIN;
        for p in kit.prims.iter().filter(|p| p.part == saddle) {
            for &i in &kit.indices[p.first as usize..(p.first + p.count) as usize] {
                let v = kit.vertices[i as usize].pos;
                if v[0].abs() < 0.12 && v[2].abs() < 0.12 {
                    saddle_top = saddle_top.max(v[1]);
                }
            }
        }

        let node = |n: &str| bird.node_index(n).ok_or_else(|| format!("nostrich: no node {n}"));
        let nodes = Nodes {
            body: node("body")?,
            neck: [node("neck_1")?, node("neck_2")?, node("neck_3")?, node("neck_4")?, node("neck_5")?, node("neck_6")?, node("head")?],
            thigh: [node("thigh_L")?, node("thigh_R")?],
            tarsus: [node("tarsus_L")?, node("tarsus_R")?],
            toe: [node("toe_L")?, node("toe_R")?],
            saddle: node("anchor_saddle")?,
            eyes: node("anchor_eyes")?,
        };
        let attach = kit.attach_to(&bird, &[]);
        if !attach.unmatched.is_empty() {
            log::warn!("nostrich kit: unmatched {:?}", attach.unmatched);
        }
        let mut rest = Vec::new();
        bird.model_space(&bird.rest_pose(), &mut rest);
        let rest_rot = rest.iter().map(|m| m.to_scale_rotation_translation().1).collect();
        let masks = |names: &[&str]| -> Vec<u64> { names.iter().map(|n| if n.is_empty() { 0 } else { kit.part_mask(&[n]) }).collect() };
        let (h, e, n) = (masks(&KIT_HEAD_PARTS), masks(&KIT_EYE_PARTS), masks(&KIT_NECK_PARTS));
        Ok(Assets {
            run: bird.clip_index("Run"),
            idle: bird.clip_index("Idle"),
            jump: bird.clip_index("Jump"),
            bird_parts: bird.part_mask(&["nostrich_body"]),
            head_parts: h.try_into().unwrap(),
            eye_parts: e.try_into().unwrap(),
            neck_parts: n.try_into().unwrap(),
            cloth_parts,
            saddle_top,
            rest_rot,
            rest: bird.rest_pose(),
            nodes,
            attach,
            bird,
            kit,
        })
    }

    /// The kit pieces `kit` asks for; the saddle only under a jockey.
    pub fn kit_mask(&self, kit: &Kit, saddle: bool) -> u64 {
        let pick = |m: &[u64], i: u8| m.get(i as usize).copied().unwrap_or(0);
        let cloth = if saddle { self.cloth_parts.get(kit.cloth as usize).copied().unwrap_or(self.cloth_parts[0]) } else { 0 };
        pick(&self.head_parts, kit.head) | pick(&self.eye_parts, kit.eyes) | pick(&self.neck_parts, kit.neck) | cloth
    }

    /// Turn `node` by `angle` about the model-space `axis`, through its own pivot.
    fn turn(&self, pose: &mut Pose, node: usize, axis: Vec3, angle: f32) {
        if angle != 0.0 {
            let local = (self.rest_rot[node].inverse() * axis).normalize_or_zero();
            pose.rotate(node, Quat::from_axis_angle(local, angle));
        }
    }

    /// The bird's pose for `p` at scene time `time`: node transforms in model
    /// space into `world`; returns the model matrix (Nostrich model space to world).
    pub fn pose(&self, p: &OstrichPose, time: f32, pose: &mut Pose, tmp: &mut Pose, world: &mut Vec<Mat4>) -> Mat4 {
        self.pose_swing(p, time, pose, tmp, world, None)
    }

    /// [`Self::pose`] with the leg swing factor given (`None`: from the speed).
    fn pose_swing(&self, p: &OstrichPose, time: f32, pose: &mut Pose, tmp: &mut Pose, world: &mut Vec<Mat4>, swing: Option<f32>) -> Mat4 {
        let b = crate::ostrich::body_motion(p);
        let model = b.root * Mat4::from_scale(Vec3::splat(SCALE));
        let dur = |c: Option<usize>| c.map_or(1.0, |c| self.bird.clips[c].duration.max(1e-3));
        // Idle, desynchronised per rider; Run over it by speed; Jump over both by the tuck.
        let idle_t = (time + p.rider as f32 * 0.61).rem_euclid(dur(self.idle));
        self.bird.sample(self.idle, idle_t, pose);
        let run_w = smooth(0.3, 2.5, p.speed);
        if run_w > 0.0 {
            self.bird.sample(self.run, p.gait_phase.rem_euclid(1.0) * dur(self.run), tmp);
            pose.blend(tmp, run_w);
        }
        let jump_w = p.tuck.clamp(0.0, 1.0);
        if jump_w > 0.0 && self.jump.is_some() {
            // From the push-off (frame 10) to the full tuck (frame 18).
            self.bird.sample(self.jump, 0.25 + 0.2 * jump_w, tmp);
            pose.blend(tmp, jump_w);
        }
        let n = &self.nodes;
        // A longer swing of the legs with speed, so the planted foot slides less on the ground.
        // Not in a tucked jump, where the legs fold up under the body.
        let k = 1.0 + (swing.unwrap_or_else(|| leg_swing(p.speed)) - 1.0) * (1.0 - jump_w);
        if k > 1.001 {
            for l in 0..2 {
                for node in [n.thigh[l]] {
                    pose.exaggerate(&self.rest, node, k);
                }
            }
        }
        // Speed lean: the body pitches about the hips; the thighs keep the legs where the clip put them.
        self.turn(pose, n.body, Vec3::X, b.pitch);
        for &t in &n.thigh {
            self.turn(pose, t, Vec3::X, -b.pitch);
        }
        // The neck reaches forward with speed above the rider's hands, and bows
        // from its base for a bash; the head stays level.
        let lb = p.look_back.clamp(0.0, 1.0);
        let lbe = lb * lb * (3.0 - 2.0 * lb);
        let bash = p.bash.clamp(-1.0, 1.0);
        let reach = 0.16 * b.sfp + 0.08 * b.tw;
        let bow = 0.12 * bash.abs();
        for &k in &n.neck[4..6] {
            self.turn(pose, k, Vec3::X, reach);
        }
        for &k in &n.neck[..3] {
            self.turn(pose, k, Vec3::X, bow);
        }
        self.turn(pose, n.neck[6], Vec3::X, -2.0 * reach - 3.0 * bow + 0.35 * bash.abs());
        // Look-back (towards the bird's left, +X) and bash (positive: to the racer's right).
        let yaw = PI * lbe - 1.35 * bash;
        // The neck leans out to that side first, so the head passes beside the rider, not through it.
        let side = -0.55 * lbe + 0.35 * bash;
        self.turn(pose, n.neck[0], Vec3::Z, 0.65 * side);
        self.turn(pose, n.neck[1], Vec3::Z, 0.35 * side);
        for (&k, &w) in n.neck.iter().zip(&TURN_SHARE) {
            self.turn(pose, k, Vec3::Y, yaw * w);
        }
        self.bird.model_space(pose, world);
        model
    }

    /// The head frame (world: at the eyes, +Z along the beak, scaled by the
    /// pose's scale) and the two eyes, from a posed bird.
    fn head_and_eyes(&self, model: Mat4, world: &[Mat4]) -> (Mat4, [Vec3; 2]) {
        let at = model * world[self.nodes.eyes];
        let eyes = [EYE_X, -EYE_X].map(|x| at.transform_point3(Vec3::new(x, 0.0, 0.0)));
        (at * Mat4::from_scale(Vec3::splat(1.0 / SCALE)), eyes)
    }
}

/// Half the distance between the eyes, from `anchor_eyes` (Nostrich units).
const EYE_X: f32 = 0.14;

/// Where `p`'s head and eyes are when it is drawn as the Nostrich (as
/// [`crate::head_transform`] and [`crate::eye_positions`] are for the
/// procedural bird): for cameras and laser beams. `time` is the scene time the
/// bird is drawn at (`FrameScene::time`), so the eyes bob where the drawn ones do.
/// `None` if it failed to load.
pub fn nostrich_head(p: &OstrichPose, time: f32) -> Option<(Mat4, [Vec3; 2])> {
    let a = assets()?;
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Pose, Pose, Vec<Mat4>)> = std::cell::RefCell::new((Pose::default(), Pose::default(), Vec::new()));
    }
    Some(SCRATCH.with(|s| {
        let (pose, tmp, world) = &mut *s.borrow_mut();
        let model = a.pose(p, time, pose, tmp, world);
        a.head_and_eyes(model, world)
    }))
}

/// The turbo and drift wheel effects of `p` drawn as the Nostrich: as [`crate::ostrich::turbo_fx`],
/// with the ghost legs and foot arcs taken from the Nostrich's own leg bones (the thigh, the
/// bend of the leg and the toe) at earlier moments of the run clip. Empty if the bird failed to load.
pub(crate) fn turbo_fx(p: &OstrichPose, time: f32, cam: Option<Vec3>) -> Vec<crate::ostrich::Fx> {
    let Some(a) = assets() else { return Vec::new() };
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Pose, Pose, Vec<Mat4>)> = std::cell::RefCell::new((Pose::default(), Pose::default(), Vec::new()));
    }
    let wk = crate::ostrich::wheel_turns(p);
    SCRATCH.with(|s| {
        let (pose, tmp, world) = &mut *s.borrow_mut();
        // Both legs share a lag: pose the bird once per lag, not once per leg.
        let mut last: Option<(f32, [[Vec3; 3]; 2])> = None;
        let mut legs = |k: usize, lag: f32| {
            if last.map_or(true, |l| l.0 != lag) {
                // The same moment as the legs one wheel-lag earlier in the cycle.
                let earlier = OstrichPose { gait_phase: p.gait_phase - lag / wk, ..*p };
                let model = a.pose(&earlier, time, pose, tmp, world);
                let at = |n: usize| (model * world[n]).w_axis.truncate();
                last = Some((lag, [0, 1].map(|k| [at(a.nodes.thigh[k]), at(a.nodes.tarsus[k]), at(a.nodes.toe[k])])));
            }
            last.unwrap().1[k]
        };
        crate::ostrich::turbo_fx_with(p, time, cam, &mut legs)
    })
}

/// Decoded once and shared by every renderer the game makes.
pub(crate) fn assets() -> Option<&'static Assets> {
    static ASSETS: std::sync::OnceLock<Option<Assets>> = std::sync::OnceLock::new();
    ASSETS
        .get_or_init(|| {
            let t0 = std::time::Instant::now();
            match Assets::decode() {
                Ok(a) => {
                    log::info!(
                        "nostrich: {} + {} triangles, {} joints, clips {:?}, decoded in {:.0} ms",
                        a.bird.indices.len() / 3,
                        a.kit.indices.len() / 3,
                        a.bird.joint_count(),
                        a.bird.clips.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
                        t0.elapsed().as_secs_f32() * 1000.0
                    );
                    Some(a)
                }
                Err(e) => {
                    log::warn!("nostrich: {e}; the procedural bird stays");
                    None
                }
            }
        })
        .as_ref()
}

/// What was loaded, for the log.
#[derive(Clone, Debug)]
pub struct RichRiderInfo {
    pub triangles: usize,
    pub joints: usize,
    /// The clip played, if the asset has one called "Ride".
    pub clip: Option<String>,
    /// Largest base-colour texture side, in pixels.
    pub texture_px: u32,
}

struct Rider {
    asset: CharacterAsset,
    handle: usize,
    clip: Option<usize>,
}

/// One bird this frame.
struct Bird {
    model: Mat4,
    feather: [f32; 3],
    kit: [f32; 3],
    kit_parts: u64,
}

/// Where a bird's procedural extras go, from [`Characters::push`].
pub(crate) struct Placed {
    /// The bird's world placement: the procedural rig's root.
    pub root: Mat4,
    /// Hips (body frame), head centre and the built-in jockey's seat, rig-local, game units.
    pub body: Mat4,
    pub head: Mat4,
    pub seat: Mat4,
    /// The two eyes in world space.
    pub eyes: [Vec3; 2],
}

/// The GPU side: birds, kits and riders, in the main and mirror views.
pub(crate) struct Characters {
    gpu: CharacterRenderer,
    a: &'static Assets,
    bird_id: usize,
    kit_id: usize,
    rider: Option<Rider>,
    birds: Vec<Bird>,
    worlds: Vec<Vec<Mat4>>,
    bird_pals: Vec<Vec<Mat4>>,
    kit_pals: Vec<Vec<Mat4>>,
    /// This frame's riders: model matrix and clip time.
    riders: Vec<(Mat4, f32)>,
    rider_pals: Vec<Vec<Mat4>>,
    pose: Pose,
    tmp: Pose,
}

impl Characters {
    /// `views`: how many cameras a frame uses (main and mirror). `None` if the
    /// Nostrich failed to decode.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat, depth_format: wgpu::TextureFormat, views: usize) -> Option<Characters> {
        let a = assets()?;
        let mut gpu = CharacterRenderer::new(device, queue, format, depth_format, views);
        let bird_id = gpu.load(device, queue, &a.bird);
        let kit_id = gpu.load(device, queue, &a.kit);
        Some(Characters {
            gpu,
            a,
            bird_id,
            kit_id,
            rider: None,
            birds: Vec::new(),
            worlds: Vec::new(),
            bird_pals: Vec::new(),
            kit_pals: Vec::new(),
            riders: Vec::new(),
            rider_pals: Vec::new(),
            pose: Pose::default(),
            tmp: Pose::default(),
        })
    }

    pub fn load_rider(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, asset: &CharacterAsset) -> RichRiderInfo {
        let handle = self.gpu.load(device, queue, asset);
        let clip = asset.clip_index(RIDE_CLIP);
        let info = RichRiderInfo {
            triangles: asset.indices.len() / 3,
            joints: asset.joint_count(),
            clip: clip.map(|c| asset.clips[c].name.clone()),
            texture_px: asset.images.iter().map(|i| i.w.max(i.h)).max().unwrap_or(0),
        };
        self.rider = Some(Rider { asset: asset.clone(), handle, clip });
        info
    }

    /// Is `p`'s rider drawn rich? A mounted jockey that asked for it, with a rider loaded.
    pub fn rich_rider(&self, p: &OstrichPose) -> bool {
        self.rider.is_some() && p.rich_rider && p.jockey && !p.dismounted
    }

    pub fn begin_frame(&mut self) {
        self.birds.clear();
        self.riders.clear();
    }

    /// Draw `p` as a Nostrich this frame (and its rich rider when `rich`).
    pub fn push(&mut self, p: &OstrichPose, time: f32, rich: bool) -> Placed {
        let k = self.birds.len();
        if self.worlds.len() <= k {
            self.worlds.resize_with(k + 1, Vec::new);
        }
        let a = self.a;
        let model = a.pose(p, time, &mut self.pose, &mut self.tmp, &mut self.worlds[k]);
        let world = &self.worlds[k];
        let lin = srgb3_to_linear(p.body);
        self.birds.push(Bird {
            model,
            feather: lin.map(|c| c / FEATHER_MEAN),
            kit: srgb3_to_linear(p.kit.colour_rgb()),
            kit_parts: a.kit_mask(&p.kit, p.jockey),
        });
        let root = crate::ostrich::body_motion(p).root;
        let to_game = Mat4::from_scale(Vec3::splat(SCALE));
        let unit = |m: Mat4| to_game * m * Mat4::from_scale(Vec3::splat(1.0 / SCALE));
        let saddle = unit(world[a.nodes.saddle]);
        let seat = saddle * Mat4::from_translation(Vec3::new(0.0, a.saddle_top * SCALE - JOCKEY_SIT_Y, JOCKEY_BACK));
        let (_, eyes) = a.head_and_eyes(model, world);
        let head = unit(world[a.nodes.eyes]) * Mat4::from_translation(Vec3::new(0.0, 0.0, -0.08));
        if rich && self.riders.len() < self.gpu.capacity() / 3 {
            let r = self.rider.as_ref().unwrap();
            let seat_r = saddle * Mat4::from_translation(Vec3::new(0.0, 0.0, JOCKEY_BACK));
            let m = crate::riders::jockey_frame(p, seat_r) * to_game * Mat4::from_translation(Vec3::Y * RIDER_LIFT) * Mat4::from_scale(Vec3::splat(RIDER_SCALE));
            let t = r.clip.map_or(0.0, |c| p.gait_phase.rem_euclid(1.0) * r.asset.clips[c].duration);
            self.riders.push((m, t));
        }
        // The body frame in the bird's own axes (the bone's are rolled), at the hips.
        let body = unit(world[a.nodes.body] * Mat4::from_quat(a.rest_rot[a.nodes.body].inverse()));
        Placed { root, body, head, seat, eyes }
    }

    pub fn count(&self) -> usize {
        self.birds.len()
    }

    /// Palettes for this frame's birds, kits and riders, uploaded, with pipelines for `samples`.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, samples: &[u32]) {
        for &s in samples {
            self.gpu.ensure_samples(device, s);
        }
        let n = self.birds.len();
        self.bird_pals.resize_with(n.max(self.bird_pals.len()), Vec::new);
        self.kit_pals.resize_with(n.max(self.kit_pals.len()), Vec::new);
        for k in 0..n {
            self.a.bird.palette_from(&self.worlds[k], &mut self.bird_pals[k]);
            self.a.attach.palette(&self.worlds[k], &mut self.kit_pals[k]);
        }
        self.rider_pals.resize_with(self.riders.len().max(self.rider_pals.len()), Vec::new);
        if let Some(r) = &self.rider {
            for (pal, &(_, t)) in self.rider_pals.iter_mut().zip(&self.riders) {
                r.asset.pose(r.clip, t, pal);
            }
        }
        let mut draws: Vec<CharDraw<'_>> = Vec::with_capacity(n * 2 + self.riders.len());
        for (b, pal) in self.birds.iter().zip(&self.bird_pals) {
            draws.push(CharDraw { tints: [b.feather, b.kit], parts: self.a.bird_parts, ..CharDraw::new(self.bird_id, b.model, pal) });
        }
        // Kits with the same pieces next to each other: they share draws.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&k| self.birds[k].kit_parts);
        for k in order {
            let b = &self.birds[k];
            draws.push(CharDraw { tints: [b.feather, b.kit], parts: b.kit_parts, ..CharDraw::new(self.kit_id, b.model, &self.kit_pals[k]) });
        }
        if let Some(r) = &self.rider {
            for (&(m, _), pal) in self.riders.iter().zip(&self.rider_pals) {
                draws.push(CharDraw::new(r.handle, m, pal));
            }
        }
        self.gpu.prepare(queue, &draws);
    }

    pub fn set_view(&mut self, queue: &wgpu::Queue, view: usize, v: &CharView) {
        self.gpu.set_view(queue, view, v);
    }

    /// Opaque birds, kits and riders (before the sky).
    pub fn draw_opaque(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, samples: u32) -> (u32, u64) {
        if self.birds.is_empty() {
            return (0, 0);
        }
        self.gpu.draw_opaque(pass, view, samples)
    }

    /// The see-through pieces (goggle lenses), after the sky.
    pub fn draw_blended(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, samples: u32) -> (u32, u64) {
        if self.birds.is_empty() {
            return (0, 0);
        }
        self.gpu.draw_blended(pass, view, samples)
    }
}

/// The procedural parts that go with a Nostrich: flames, shells, the jockey and props.
pub(crate) fn extras(p: &OstrichPose, time: f32, at: &Placed, jockey_body: bool) -> Vec<OstrichPart> {
    crate::ostrich::nostrich_extras(p, time, at.root, at.body, at.head, at.seat, jockey_body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nostrich_assets_resolve() {
        let a = assets().expect("the compiled-in Nostrich decodes");
        assert!(a.run.is_some() && a.idle.is_some() && a.jump.is_some(), "clips Run, Idle, Jump");
        assert!(a.attach.unmatched.is_empty(), "kit attaches with nothing unmatched: {:?}", a.attach.unmatched);
        assert_ne!(a.bird_parts, 0);
        for m in a.head_parts[1..].iter().chain(&a.eye_parts[1..]).chain(&a.neck_parts[1..]).chain(&a.cloth_parts) {
            assert_ne!(*m, 0, "every kit piece is a part");
        }
        assert!(a.bird.materials.iter().any(|m| m.name.as_deref() == Some("tint_feather") && m.tint_slot == Some(0)));
        assert!(a.kit.materials.iter().filter(|m| m.name.as_deref().is_some_and(|n| n.starts_with("tint_"))).all(|m| m.tint_slot == Some(1)));
        assert!(a.saddle_top > -0.1 && a.saddle_top < 0.3, "saddle top {}", a.saddle_top);
        // The anchors are level at rest: seats and pieces are authored in their space.
        for n in [a.nodes.saddle, a.nodes.eyes] {
            assert!(a.rest_rot[n].angle_between(Quat::IDENTITY) < 0.01, "anchor {n} is turned at rest");
        }
    }

    /// Feet on the ground: the lowest toe stays near the ground at every speed in the run.
    #[test]
    fn nostrich_feet_on_ground() {
        let a = assets().unwrap();
        let (mut pose, mut tmp, mut world) = (Pose::default(), Pose::default(), Vec::new());
        let toes: Vec<usize> = ["toe_L", "toe_R"].iter().map(|n| a.bird.node_index(n).unwrap()).collect();
        for speed in [0.0f32, 6.0, 14.0, 24.0, 32.0, 40.0] {
            let mut low = f32::MAX;
            let mut high = f32::MIN;
            for k in 0..24 {
                let p = OstrichPose { speed, gait_phase: k as f32 / 24.0, ..OstrichPose::default() };
                let model = a.pose(&p, 0.0, &mut pose, &mut tmp, &mut world);
                let y = toes.iter().map(|&t| (model * world[t]).w_axis.y).fold(f32::MAX, f32::min);
                low = low.min(y);
                high = high.max(y);
            }
            assert!(low > -0.12 && low < 0.15, "speed {speed}: lowest toe joint at {low}");
            let _ = high;
        }
    }

    /// Stance sweep of the planted foot against the ground it passes over, per speed: how far the
    /// toe moves back along the bird while it is down (m), the ground the bird covers in that
    /// time (m, from the sim's stride) and their ratio (1.0 is a planted foot).
    fn slide(a: &Assets, speed: f32, swing: Option<f32>) -> (f32, f32, f32, f32, f32) {
        let (mut pose, mut tmp, mut world) = (Pose::default(), Pose::default(), Vec::new());
        let toe = a.bird.node_index("toe_L").unwrap();
        const N: usize = 240;
        let mut feet = Vec::with_capacity(N);
        for k in 0..N {
            let p = OstrichPose { speed, gait_phase: k as f32 / N as f32, ..OstrichPose::default() };
            let model = a.pose_swing(&p, 0.0, &mut pose, &mut tmp, &mut world, swing);
            let t = (model * world[toe]).w_axis;
            feet.push((t.y, t.z));
        }
        let low = feet.iter().map(|f| f.0).fold(f32::MAX, f32::min);
        let down: Vec<f32> = feet.iter().filter(|f| f.0 < low + 0.04).map(|f| f.1).collect();
        let sweep = down.iter().cloned().fold(f32::MIN, f32::max) - down.iter().cloned().fold(f32::MAX, f32::min);
        let stride = 1.8 + 4.2 * (speed / 32.0).clamp(0.0, 1.0);
        let travel = stride * down.len() as f32 / N as f32;
        let high = feet.iter().map(|f| f.0).fold(f32::MIN, f32::max);
        (sweep, travel, travel / sweep.max(1e-3), low, high)
    }

    #[test]
    fn nostrich_foot_slide_is_held_down_at_speed() {
        let a = assets().unwrap();
        for speed in [6.0f32, 12.0, 20.0, 26.0, 32.0, 38.0] {
            let (_, _, was, _, _) = slide(a, speed, Some(1.0));
            let (sweep, travel, ratio, low, high) = slide(a, speed, None);
            eprintln!("speed {speed:4.1}: swing x{:.2}; sweep {sweep:.2} m over {travel:.2} m of ground, slide {ratio:.2}x (clip as authored {was:.2}x), toe y {low:.2}..{high:.2}", leg_swing(speed));
            // From 20 m/s up the slide is at most 1.5 times the sweep (it was 2.0 to 2.7), and the toes stay clear of the ground and of the hips.
            if speed >= 20.0 {
                assert!(ratio < 1.5 && ratio < was * 0.75, "speed {speed}: slide {ratio} (was {was})");
            }
            assert!(low > -0.12 && low < 0.15 && high < 0.7, "speed {speed}: toes {low}..{high}");
        }
        let (mut pose, mut tmp, mut world) = (Pose::default(), Pose::default(), Vec::new());
        let p = OstrichPose { speed: 40.0, gait_phase: 0.3, ..OstrichPose::default() };
        let model = a.pose(&p, 0.0, &mut pose, &mut tmp, &mut world);
        for n in ["body", "thigh_L", "shin_L", "tarsus_L", "toe_L"] {
            let v = (model * world[a.bird.node_index(n).unwrap()]).w_axis;
            eprintln!("{n}: y {:.2} z {:.2}", v.y, v.z);
        }
    }

    /// The wheel effects follow the Nostrich's own legs: with a forced wheel and a camera, the glow
    /// round each foot sits on that foot's toe, and the ghost legs start from the thigh.
    #[test]
    fn turbo_effects_follow_the_nostrich_legs() {
        let a = assets().unwrap();
        let (mut pose, mut tmp, mut world) = (Pose::default(), Pose::default(), Vec::new());
        for gait_phase in [0.0f32, 0.3, 0.77] {
            let p = OstrichPose { speed: 26.0, gait_phase, wheel: 1.0, ..OstrichPose::default() };
            let model = a.pose(&p, 0.0, &mut pose, &mut tmp, &mut world);
            let at = |n: usize| (model * world[n]).w_axis.truncate();
            let fx = turbo_fx(&p, 0.0, Some(Vec3::new(0.0, 3.0, -8.0)));
            assert!(!fx.is_empty());
            for k in 0..2 {
                let toe = at(a.nodes.toe[k]);
                let hip = at(a.nodes.thigh[k]);
                assert!(fx.iter().any(|f| matches!(f, crate::ostrich::Fx::Glow { pos, .. } if pos.distance(toe) < 1e-4)), "phase {gait_phase}: no foot glow on toe {k}");
                assert!(fx.iter().any(|f| matches!(f, crate::ostrich::Fx::Beam { from, .. } if from.distance(hip) < 0.15)), "phase {gait_phase}: ghost leg {k} not at the thigh");
            }
        }
        // Slow and unforced: no effect, as for the procedural bird.
        assert!(turbo_fx(&OstrichPose { speed: 10.0, ..OstrichPose::default() }, 0.0, None).is_empty());
    }
}
