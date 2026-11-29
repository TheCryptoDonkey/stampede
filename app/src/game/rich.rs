//! Rich riders: a rigged glTF character seated on an ostrich in place of the
//! built-in jockey's body (cargo feature `characters`, off by default).
//!
//! - `STAMPEDE_RICH_RIDER=off|player|all` (read once, default `player`): who
//!   rides rich. `off` is today's riders, for A/B timing; `all` gives every
//!   racer the rich rider (a debug option for the 8-on-screen cost). On a
//!   phone: `adb shell setprop debug.stampede.rich_rider off|player|all`, then
//!   restart the game (`am force-stop`); the property lasts until a reboot.
//! - The character is `rider.glb` with its sidecar `rider.json` (name, credit
//!   and the source SHA-256), in `STAMPEDE_CHARACTERS_DIR` or else
//!   `assets-local/characters/` under the working directory. That folder is
//!   git-ignored: third-party characters never go into the repository. Without
//!   the file, or without a readable sidecar, the game draws today's jockeys.
//!   On Android both come from the APK's `assets/characters/`, which
//!   `CHARACTERS=1 tools/build-apk.sh` packs from `assets-local/characters/`.
//! - Garage, podium and the attract race are left alone.

use race_render::OstrichPose;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Player,
    All,
}

fn parse(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("off" | "0" | "none") => Mode::Off,
        Some("all" | "8") => Mode::All,
        _ => Mode::Player,
    }
}

/// Who rides rich this run. Always [`Mode::Off`] without the feature.
pub fn mode() -> Mode {
    #[cfg(feature = "characters")]
    {
        static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            #[cfg(target_os = "android")]
            let v = Some(crate::platform::android::system_property("debug.stampede.rich_rider")).filter(|v| !v.is_empty());
            #[cfg(not(target_os = "android"))]
            let v = std::env::var("STAMPEDE_RICH_RIDER").ok();
            let m = parse(v.as_deref());
            log::info!("rich rider: mode {m:?} (switch {v:?})");
            m
        })
    }
    #[cfg(not(feature = "characters"))]
    {
        let _ = parse;
        Mode::Off
    }
}

/// Ask for rich riders on the racers that get one: the player's (`seat`), or
/// everyone's. The renderer ignores the flag unless a character is loaded.
pub fn flag(poses: &mut [OstrichPose], seat: usize) {
    match mode() {
        Mode::Off => {}
        Mode::Player => {
            if let Some(p) = poses.get_mut(seat) {
                p.rich_rider = true;
            }
        }
        Mode::All => poses.iter_mut().for_each(|p| p.rich_rider = true),
    }
}

/// Give a newly created renderer the rich rider, if one is wanted and present.
#[cfg(feature = "characters")]
pub fn attach(renderer: &mut race_render::Renderer, device: &wgpu::Device, queue: &wgpu::Queue) {
    if mode() == Mode::Off {
        return;
    }
    let Some(found) = loaded() else { return };
    let t0 = std::time::Instant::now();
    let info = renderer.load_rich_rider(device, queue, &found.asset);
    log::info!(
        "rich rider: {} ({}), source sha256 {}; {} triangles, {} joints, clip {:?}, base colour {} px, hip joint {}; uploaded in {:.1} ms; mode {:?}",
        found.credit.name,
        found.credit.credit,
        found.credit.source_sha256,
        info.triangles,
        info.joints,
        info.clip,
        info.texture_px,
        info.hip_joint,
        t0.elapsed().as_secs_f32() * 1000.0,
        mode()
    );
}

#[cfg(not(feature = "characters"))]
pub fn attach(_renderer: &mut race_render::Renderer, _device: &wgpu::Device, _queue: &wgpu::Queue) {}

/// The sidecar beside the character: who it is and where it came from.
#[cfg(feature = "characters")]
#[derive(Clone, Debug, serde::Deserialize)]
pub struct Credit {
    pub name: String,
    pub credit: String,
    pub source_sha256: String,
    #[serde(default)]
    pub source_url: String,
}

#[cfg(feature = "characters")]
struct Found {
    asset: race_render::character::CharacterAsset,
    credit: Credit,
}

/// The loaded character's credit, kept for as long as the game runs.
#[cfg(feature = "characters")]
pub fn credit() -> Option<Credit> {
    loaded().map(|f| f.credit.clone())
}

/// Decoded once and shared by every renderer the game creates.
#[cfg(feature = "characters")]
fn loaded() -> Option<&'static Found> {
    static FOUND: std::sync::OnceLock<Option<Found>> = std::sync::OnceLock::new();
    FOUND
        .get_or_init(|| {
            #[cfg(target_os = "android")]
            let (glb, glb_bytes, side, side_text) = {
                use crate::platform::android::asset;
                let glb = std::path::PathBuf::from("assets/characters/rider.glb");
                let Some(bytes) = asset("characters/rider.glb") else {
                    log::info!("rich rider: no {} in the APK; the built-in jockeys ride", glb.display());
                    return None;
                };
                let text = asset("characters/rider.json").ok_or_else(|| "missing".to_string()).and_then(|b| String::from_utf8(b).map_err(|e| e.to_string()));
                (glb, Some(bytes), std::path::PathBuf::from("assets/characters/rider.json"), text)
            };
            #[cfg(not(target_os = "android"))]
            let (glb, glb_bytes, side, side_text) = {
                let dir = std::env::var_os("STAMPEDE_CHARACTERS_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| "assets-local/characters".into());
                let glb = dir.join("rider.glb");
                if !glb.is_file() {
                    log::info!("rich rider: no {}; the built-in jockeys ride", glb.display());
                    return None;
                }
                let side = dir.join("rider.json");
                let text = std::fs::read_to_string(&side).map_err(|e| e.to_string());
                (glb, None::<Vec<u8>>, side, text)
            };
            let credit: Credit = match side_text.and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string())) {
                Ok(c) => c,
                Err(e) => {
                    log::warn!("rich rider: {} unreadable ({e}): a character is only used with its credit; the built-in jockeys ride", side.display());
                    return None;
                }
            };
            let t0 = std::time::Instant::now();
            let result = match &glb_bytes {
                Some(b) => race_render::character::CharacterAsset::load_bytes(b, 2048),
                None => race_render::character::CharacterAsset::load(&glb, 2048),
            };
            match result {
                Ok((asset, st)) => {
                    log::info!("rich rider: loaded {} in {:.0} ms ({:.1} MB of textures)", glb.display(), t0.elapsed().as_secs_f32() * 1000.0, st.texture_bytes as f64 / 1e6);
                    Some(Found { asset, credit })
                }
                Err(e) => {
                    log::warn!("rich rider: {} failed to load ({e}); the built-in jockeys ride", glb.display());
                    None
                }
            }
        })
        .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_defaults_to_the_player_and_reads_off_and_all() {
        assert_eq!(parse(None), Mode::Player);
        assert_eq!(parse(Some("player")), Mode::Player);
        assert_eq!(parse(Some("off")), Mode::Off);
        assert_eq!(parse(Some(" all ")), Mode::All);
    }

    #[test]
    fn without_the_feature_nobody_is_flagged() {
        let mut poses = vec![OstrichPose::default(); 3];
        flag(&mut poses, 0);
        if cfg!(feature = "characters") {
            return;
        }
        assert!(poses.iter().all(|p| !p.rich_rider));
    }
}
