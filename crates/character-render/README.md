# character-render

Draws rigged glTF characters with wgpu: GPU skinning, toon (banded) or plain shading, an
inverted-hull outline, fog and the output encoding of whoever owns the pass. Plain data in,
pixels out. It has no dependency on any game or race crate, and **it only draws**: no game
rule depends on a mesh or an animation, so the same simulation runs with or without it.

## Use

```rust
use character_render::{CharacterAsset, CharacterRenderer, CharDraw, CharView};

let (asset, _stats) = CharacterAsset::load(path, 2048)?;     // or load_bytes(&glb, 2048)
let mut cr = CharacterRenderer::new(&device, &queue, colour_format, depth_format, 1 /* cameras */);
let id = cr.load(&device, &queue, &asset);                   // upload once
cr.ensure_samples(&device, samples);                         // MSAA count of the pass (1 or 4)

// Each frame: one palette per instance, from a clip and a time.
let clip = asset.clip_index("Ride");
let mut palette = Vec::new();
asset.pose(clip, time, &mut palette);
cr.prepare(&queue, &[CharDraw { asset: id, model, tint: [1.0; 3], palette: &palette, outline: true }]);
cr.set_view(&queue, 0, &CharView { view_proj, cam_pos, sun_dir, /* light, fog */ ..CharView::studio(..) });
let (draw_calls, triangles) = cr.draw(&mut pass, 0, samples);   // inside your own pass
```

Or on its own, with its own depth buffer and an optional resolve: `cr.render(device, queue,
encoder, target, samples, &view, clear, &draws)` (this is what `examples/charview.rs` does).

- Draw into a pass you own: `prepare`, `set_view` per camera, `draw`. The pass must have the
  colour and depth formats and sample count given to `new` / `ensure_samples`. `draw` binds
  its own group 0: bind yours again afterwards.
- Instance: `CharDraw { asset, model (transform), tint, palette (clip sampled at a time), outline }`.
  Up to `CharacterRenderer::MAX_INSTANCES` (256) per `prepare`; extras are dropped. Instances
  of one asset next to each other share one draw per primitive.
- Camera and light: `CharView { view_proj, cam_pos, sun_dir, sun_color, amb_sky, amb_ground,
  fog_color, fog_density, target_px, encode_gamma }`, linear RGB. `CharView::studio` is a
  ready-made warm-sun, no-fog light. Look: `CharLook` (toon, outline width and colour).
- Output: opaque only (no blending), depth tested and written, `Unorm` or sRGB targets;
  `encode_gamma` says whether the shader must gamma-encode.
- Runs on GLES 3 as well as Vulkan: no storage buffers, no `instance_index`, no dynamic offsets.

## Versions a consumer must match

The public API takes and returns these types, so the consumer must use the same major and minor:

| Crate | Version |
|---|---|
| wgpu | 29 (this crate asks for `std`, `parking_lot`, `wgsl` only: pick your backends) |
| glam | 0.29 |

glTF is read with `gltf` 1.4 (`import`, `utils`, `names`; not exposed in the API).

## Supported glTF subset

- Binary `.glb` (self-contained, for `load_bytes`) or `.gltf` with its files (`load`).
- Triangle primitives only; other modes are skipped. Positions, indices and normals
  (a primitive without normals gets smoothed face normals); `TEXCOORD_0`; one
  set of `JOINTS_0` / `WEIGHTS_0` (four influences per vertex). Vertex colours, second UV set,
  tangents and morph targets are ignored.
- Materials: base-colour factor and base-colour texture, and `doubleSided`. Normal, metal/rough,
  occlusion and emissive maps are not decoded, alpha modes are ignored. Textures larger than
  the `max_tex` argument are box-filtered down; mipmaps are generated. 8-bit images only
  (16 and 32-bit textures come out white).
- Skins: any number of skins; static meshes get one rigid joint per mesh node, so one code path.
  **At most 256 joints per character** (`CharacterRenderer::load` panics beyond that).
- Animation: translation, rotation and scale channels, `STEP` and `LINEAR` interpolation.
  `CUBICSPLINE` uses only the key values (tangents are ignored). Clips loop. Morph-weight
  channels are ignored.
- `CharacterAsset::fit` scales the rest pose to unit height with the feet on y = 0.

Not supported: attachments (a hand-held prop bound to a joint) would need new rendering code
and are left out; place props with your own meshes using `node_rest_position` and `pose`.

## Example

`cargo run -p character-render --example charview --release -- <file.glb> <out_dir> <name> turntable`
renders offscreen (no window) and writes PNGs. Modes: `turntable`, `strip`, `crowd`, `timing`,
`info`. `WGPU_BACKEND=gl` forces GLES.

See `docs/api/character-render.md` at the repository root for the full call list.
