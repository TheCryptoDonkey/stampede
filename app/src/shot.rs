//! Headless screenshot mode: run a real screen on a virtual 60 Hz clock (no
//! window, no input), render the last frame offscreen and write a PNG.
//!
//! `stampede --shot home --out home.png [--size 2400x1080] [--ppp 2.625] [--t 1.5]`
//!
//! With developer hooks on, `STAMPEDE_BENCH=N` paints the last 30 + N frames and prints
//! the average and p99 of encode + submit + GPU completion over the last N.
//!
//! The engine, router, egui and the render path are the ones the window uses,
//! so what the PNG shows is what the screen draws. Needs a GPU adapter
//! (Vulkan or GL); software Vulkan (lavapipe) is fine.

use crate::cli::Options;
use crate::engine::Engine;
use crate::haptics::NoHaptics;
use crate::platform::data_dir::Profile;
use crate::platform::os::RecordingPlatform;
use crate::render::capture::{write_png, Offscreen, SHOT_FORMAT};
use crate::render::{self, EguiPainter, Gpu};
use crate::ui::screens;

/// The virtual frame time.
pub const DT: f32 = 1.0 / 60.0;
/// Painted frames before a bench starts timing (pipeline compilation, uploads).
const BENCH_WARM: u32 = 30;

pub fn run(opts: Options) -> Result<(), String> {
    let name = opts.shot.clone().ok_or("no --shot screen")?;
    let path = opts.out.clone().ok_or("no --out file")?;
    let first = screens::by_name(&name).ok_or_else(|| format!("unknown screen {name:?}; screens: {}", screens::names().join(", ")))?;
    let (w, h) = opts.size;
    let ppp = opts.ppp;
    let frames = ((opts.t / DT).round() as u32).max(1);
    let data_dir = std::env::temp_dir().join(format!("stampede-shot-{}", std::process::id()));
    let mut platform = RecordingPlatform::default();
    if let Some(code) = &opts.join {
        platform.launch.push_back(format!("stampede://join#{code}"));
    }
    let mut profile = Profile::default();
    // Dev: `STAMPEDE_QUALITY=low|balanced|high` shoots at that graphics tier.
    if let Some(q) = crate::dev::var("STAMPEDE_QUALITY") {
        use crate::platform::data_dir::Quality;
        profile.quality = match q.as_str() {
            "low" => Quality::Low,
            "high" => Quality::High,
            _ => Quality::Balanced,
        };
    }
    // Dev: `STAMPEDE_ATTIRE=<owned ids>:<worn id>[:<sats>]`, e.g. `13:3:50`, buys ostrich
    // attire (1 scarf, 2 crown, 3 goggles) for the shot and wears one on the player's ostrich.
    if let Some(spec) = crate::dev::var("STAMPEDE_ATTIRE") {
        let mut it = spec.split(':');
        for d in it.next().unwrap_or("").chars().filter_map(|c| c.to_digit(10)).filter(|d| (1..=3).contains(d)) {
            profile.progress.attire_owned[0] |= 1 << d;
        }
        let worn = it.next().and_then(|w| w.parse::<u8>().ok()).unwrap_or(0);
        profile.progress.attire_equipped[profile.character.min(7) as usize][0] = worn;
        profile.progress.sats = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        profile.sanitize();
        profile.publish_look();
    }
    if matches!(name.as_str(), "settings_tilt" | "race_tilt") {
        profile.steer_mode = crate::platform::data_dir::SteerMode::Tilt;
        platform.tilt = crate::platform::tilt::Reading::Sample { gravity: [0.0, 0.0, 9.81], rotation: 1, generation: 1, age: 0.01 };
    }
    let mut engine = Engine::new(first, profile, data_dir.clone(), opts, Box::new(platform), Box::new(NoHaptics::default()));

    // Dev: `STAMPEDE_BENCH=N` paints (and times) the last BENCH_WARM + N frames instead of only the last one.
    let bench = crate::dev::var("STAMPEDE_BENCH").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
    let painted = if bench > 0 { BENCH_WARM + bench } else { 1 };
    let t0 = std::time::Instant::now();
    let mut textures = egui::TexturesDelta::default();
    for _ in 0..frames.saturating_sub(painted) {
        let mut out = engine.frame(DT, (w, h), ppp, egui::RawInput::default());
        textures.append(std::mem::take(&mut out.egui.textures_delta));
    }
    log::info!("simulated {:.2} s in {:.2} s ({frames} frames)", frames as f32 * DT, t0.elapsed().as_secs_f32());

    let gpu = Gpu::headless()?;
    let target = Offscreen::new(&gpu.device, w, h);
    let mut painter = EguiPainter::new(&gpu.device, SHOT_FORMAT);
    let mut times = Vec::with_capacity(bench as usize);
    let mut ui_ppp = ppp;
    for i in 0..painted {
        let mut out = engine.frame(DT, (w, h), ppp, egui::RawInput::default());
        textures.append(std::mem::take(&mut out.egui.textures_delta));
        out.egui.textures_delta = std::mem::take(&mut textures);
        ui_ppp = out.viewport.ppp;
        let f0 = std::time::Instant::now();
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shot") });
        render::encode_frame(&gpu, &mut painter, &mut engine, &mut enc, &target.view, (w, h), SHOT_FORMAT, out);
        gpu.queue.submit(std::iter::once(enc.finish()));
        if bench > 0 {
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            if i >= BENCH_WARM {
                times.push(f0.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }
    if !times.is_empty() {
        let avg = times.iter().sum::<f64>() / times.len() as f64;
        times.sort_by(|a, b| a.total_cmp(b));
        let p99 = times[((times.len() as f64 * 0.99).ceil() as usize).clamp(1, times.len()) - 1];
        println!("bench {}: {} frames, encode+submit+GPU avg {avg:.2} ms, p99 {p99:.2} ms, min {:.2}, max {:.2}", engine.screen_name(), times.len(), times[0], times[times.len() - 1]);
    }
    let screen_name = engine.screen_name();
    let rgba = target.read_rgba(&gpu)?;
    write_png(&path, w, h, &rgba)?;
    let _ = std::fs::remove_dir_all(&data_dir);
    println!("wrote {} ({w}x{h}, screen {screen_name}, t={:.2}s, ui scale {ui_ppp:.3})", path.display(), frames as f32 * DT);
    Ok(())
}
