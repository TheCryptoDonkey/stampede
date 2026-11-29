# character-render API

Rigged glTF characters drawn with wgpu 29 and glam 0.29 (a consumer must match both). Plain
data in, pixels out: **no dependency on any race crate**, and it only draws, so no game rule
depends on a mesh or an animation. Source: `crates/character-render`; see its `README.md` for
the supported glTF subset and `examples/charview.rs` for a headless viewer. race-render re-exports
it as `race_render::character` behind its `characters` feature.

Conventions: metres, right-handed, Y up. Colours are linear RGB `[f32; 3]`.

```rust
use character_render::{CharacterAsset, CharacterRenderer, CharDraw, CharView, CharLook};
```

## CharacterAsset (CPU side)

| Call | Meaning |
|---|---|
| `CharacterAsset::load(path, max_tex) -> Result<(CharacterAsset, LoadStats), String>` | Read a `.glb` / `.gltf`. Base-colour textures above `max_tex` px are box-filtered down. |
| `CharacterAsset::load_bytes(glb, max_tex)` | The same from a self-contained `.glb` in memory (Android asset, tests). |
| `CharacterAsset::ground_disc(radius, color)` | A flat untextured disc on y = 0 (a ground plane for viewers). |
| `joint_count() -> usize` | Joints in the palette (at most 256 to upload). |
| `clip_index(sel: &str) -> Option<usize>` | A clip by name, or by index written as text. |
| `clips[i].name`, `clips[i].duration` | Clip list; clips loop. |
| `node_rest_position(name) -> Option<Vec3>` | Where the named node sits in the authored rest pose (model space, before `fit`). |
| `pose(clip: Option<usize>, t: f32, out: &mut Vec<Mat4>)` | Joint palette of `clip` at time `t` seconds (looped); `None` is the rest pose. One matrix per joint, model space. |
| `fit`, `extent`, `rest_bounds`, `raw_bounds` | `fit` maps the rest pose to unit height, feet on y = 0, centred on x/z. |

## CharacterRenderer (GPU side)

| Call | Meaning |
|---|---|
| `CharacterRenderer::new(device, queue, colour_format, depth_format, views) -> CharacterRenderer` | Formats of the pass it draws into; `views` is how many cameras a frame uses (for example main and mirror). |
| `ensure_samples(device, samples)` | Build the pipelines for this MSAA sample count (1 or 4). Call before the first `draw` at that count. |
| `load(device, queue, &asset) -> usize` | Upload an asset once; the id goes in `CharDraw::asset`. |
| `prepare(queue, draws: &[CharDraw])` | This frame's instances (at most `MAX_INSTANCES`, 256; the rest are dropped). Group adjacent instances of one asset. |
| `set_view(queue, view: usize, &CharView)` | Camera and light for one view index. |
| `draw(pass, view, samples) -> (draw_calls, triangles)` | Record the draws into a pass you own, sharing its colour and depth. Rebind your own group 0 afterwards. Opaque, depth tested. |
| `look: CharLook` (public field) | Toon or plain shading, outline width and colour. |
| `render(device, queue, encoder, target, samples, &view, clear, &draws)` | Standalone: its own cleared depth buffer and MSAA resolve into `target`. The headless path `charview` uses. |

```rust
CharDraw { asset: usize, model: Mat4, tint: [f32; 3], palette: &[Mat4], outline: bool }
CharView { view_proj: Mat4, cam_pos: Vec3, sun_dir: Vec3 /* towards the sun */, sun_color, amb_sky,
           amb_ground, fog_color, fog_density /* per metre, 0 = none */, target_px: (u32, u32),
           encode_gamma: bool /* shader writes gamma-encoded colour into a Unorm target */ }
CharView::studio(view_proj, cam_pos, sun_dir, target_px) -> CharView   // warm sun, cool sky, no fog, linear
CharLook { toon: bool, outline_px: f32 /* at 720 px tall, never under 1 px */, outline_color }
```

An instance is: which asset, where (`model`), how it is posed (`palette`, sampled by the caller
with `pose(clip, time)`), a multiplying `tint`, and whether it gets the outline.

## Limits

- 256 joints per character (`load` panics beyond that) and 256 instances per frame.
- Opaque only; base colour only; one skinning set; `CUBICSPLINE` keys without tangents.
- No attachments (props bound to a joint): they would need new rendering code.
