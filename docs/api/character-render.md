# character-render API

Rigged glTF characters drawn with wgpu 29 and glam 0.29 (a consumer must match both). Plain
data in, pixels out: **no dependency on any race crate**, and it only draws, so no game rule
depends on a mesh or an animation. Source: `crates/character-render`; see its `README.md` for
the supported glTF subset, tint slots, kits and the Nostrich's node names, and
`examples/charview.rs` for a headless viewer. race-render re-exports it as
`race_render::character` behind its `characters` feature.

Conventions: metres, right-handed, Y up. Colours are linear RGB `[f32; 3]`.

```rust
use character_render::{CharacterAsset, CharacterRenderer, CharDraw, CharView, CharLook, Pose, Attachment, ALL_PARTS, TINT_SLOTS};
```

## CharacterAsset (CPU side)

| Call | Meaning |
|---|---|
| `CharacterAsset::load(path, max_tex) -> Result<(CharacterAsset, LoadStats), String>` | Read a `.glb` / `.gltf`. Base-colour textures above `max_tex` px are box-filtered down. Validates the file (see below); files named by URI must lie in the model's own directory. |
| `CharacterAsset::load_bytes(glb, max_tex)` | The same from a self-contained `.glb` in memory (Android asset, tests); reads nothing from disk. |
| `CharacterAsset::ground_disc(radius, color)` | A flat untextured disc on y = 0 (a ground plane for viewers). |
| `joint_count() -> usize` | Joints in the palette (at most 256 to upload). |
| `clip_index(sel: &str) -> Option<usize>` | A clip by name, or by index written as text. |
| `clips[i].name`, `clips[i].duration` | Clip list; clips loop. |
| `add_clips_from(&other) -> usize` | Copy `other`'s clips in, matching channels to nodes by name (channels on missing nodes are dropped). Returns the clips added. |
| `pose(clip: Option<usize>, t: f32, out: &mut Vec<Mat4>)` | Joint palette of `clip` at time `t` seconds (looped); `None` is the rest pose. One matrix per joint, model space. The chain below in one call. |
| `rest_pose() -> Pose` | Every node's authored local transform. |
| `sample(clip, t, out: &mut Pose)` | Local transforms of every node for a clip at a time (rest values where the clip has no channel). |
| `model_space(&pose, out: &mut Vec<Mat4>)` | Every node's model-space transform (indexed by node). |
| `palette_from(&model_space, out: &mut Vec<Mat4>)` | The joint palette from those. |
| `node_transform(&pose, node) -> Mat4` | One node's model-space transform. |
| `node_index(name)`, `node_name(i)`, `node_parent(i)`, `node_count()` | Nodes by name. |
| `node_rest_position(name) -> Option<Vec3>` | Where the named node sits in the rest pose (model space, before `fit`). |
| `parts: Vec<Part { name, node, skinned }>`, `part_index(name)`, `part_mask(&[names]) -> u64` | Mesh nodes, for `CharDraw::parts`. |
| `materials[i]: Material { name, base, texture, double_sided, alpha: AlphaMode, tint_slot }` | `AlphaMode::{Opaque, Mask(cutoff), Blend}`. |
| `assign_tint_slots(\|name\| Option<slot>) -> usize` | Which materials take which tint slot; call before `CharacterRenderer::load`. |
| `attach_to(&host, anchors: &[(part, host_node)]) -> Attachment` | Drive this asset (a kit) from the host's pose: skin joints by name, rigid parts on an anchor. |
| `fit`, `extent`, `rest_bounds`, `raw_bounds` | `fit` maps the rest pose to unit height, feet on y = 0, centred on x/z. |

| `Pose` | Meaning |
|---|---|
| `blend(&mut self, other: &Pose, w)` | Move towards `other` by `w` (lerp translation and scale, short-way slerp rotation). |
| `rotate(node, q)` | Multiply `q` onto the node's rotation, in its own local axes (accumulates). |
| `set_rotation(node, q)`, `set_translation(node, t)` | Replace. |
| `local(node) -> Option<(Vec3, Quat, Vec3)>`, `len()` | Read back. |

| `Attachment` | Meaning |
|---|---|
| `palette(&host_model_space, out)` | The attached asset's palette for this frame; draw it with the host's instance matrix. |
| `unmatched: Vec<String>` | Joints and rigid parts that found no host node (they keep their own rest pose). |

## CharacterRenderer (GPU side)

| Call | Meaning |
|---|---|
| `CharacterRenderer::new(device, queue, colour_format, depth_format, views) -> CharacterRenderer` | Formats of the pass it draws into; `views` is how many cameras a frame uses (for example main and mirror). Room for `MAX_INSTANCES` (256) instances. |
| `with_capacity(device, queue, colour_format, depth_format, views, instances)` | The same with room for `instances` a frame (16 KB of joint texture each). |
| `capacity() -> usize` | Instances a frame. |
| `ensure_samples(device, samples)` | Build the pipelines for this MSAA sample count (1 or 4). Call before the first `draw` at that count. |
| `load(device, queue, &asset) -> usize` | Upload an asset once (with its tint slots); the id goes in `CharDraw::asset`. |
| `prepare(queue, draws: &[CharDraw])` | This frame's instances (at most `capacity()`; the rest are dropped). Group adjacent instances of one asset, outline and parts. |
| `set_view(&mut self, queue, view: usize, &CharView)` | Camera and light for one view index (it keeps the camera position for sorting blended primitives, hence `&mut self`; the renderer is `Send + Sync`). |
| `draw(pass, view, samples) -> (draw_calls, triangles)` | `draw_opaque` then `draw_blended`, into a pass you own, sharing its colour and depth. Rebind your own group 0 afterwards. |
| `draw_opaque(pass, view, samples)` | Opaque and masked primitives and outlines; depth tested and written. |
| `draw_blended(pass, view, samples)` | `BLEND` primitives: no depth writes, no outline, instances back to front from the view's camera. After all opaque drawing. |
| `look: CharLook` (public field) | Toon or plain shading, outline width and colour. |
| `render(device, queue, encoder, target, samples, &view, clear, &draws)` | Standalone: its own cleared depth buffer and MSAA resolve into `target`. The headless path `charview` uses. |

```rust
CharDraw { asset: usize, model: Mat4, tints: [[f32; 3]; TINT_SLOTS], palette: &[Mat4], outline: bool, parts: u64 }
CharDraw::new(asset, model, palette)   // white tints, outline, ALL_PARTS
CharView { view_proj: Mat4, cam_pos: Vec3, sun_dir: Vec3 /* towards the sun */, sun_color, amb_sky,
           amb_ground, fog_color, fog_density /* per metre, 0 = none */, target_px: (u32, u32),
           encode_gamma: bool /* shader writes gamma-encoded colour into a Unorm target */ }
CharView::studio(view_proj, cam_pos, sun_dir, target_px) -> CharView   // warm sun, cool sky, no fog, linear
CharLook { toon: bool, outline_px: f32 /* at 720 px tall, never under 1 px */, outline_color }
```

An instance is: which asset, where (`model`), how it is posed (`palette`), the colours of its
tint slots (a slotted material's base-colour factor is replaced by its slot's colour), which
parts to draw, and whether it gets the outline.

## Loading untrusted files

`load` and `load_bytes` return `Err`, never panic or allocate without bound, for a malformed model:

- every accessor the loader reads (POSITION, NORMAL, TEXCOORD_0, COLOR_0, JOINTS_0, WEIGHTS_0, indices,
  inverse bind matrices, animation times and values) must have the expected type, a non-zero count and fit its
  buffer view; sparse accessors are refused; attributes must match POSITION in length;
- an index must name an existing vertex; a joint index must lie inside its skin (padding with zero weight is
  pointed at the first joint); positions must be finite; at most 65535 joints;
- the nodes must form a tree: no cycles (reachable or not) and no node under two parents;
- a base-colour image over `MAX_SOURCE_IMAGE_PX` (4096) a side is refused from its PNG or JPEG header, before it
  is decoded; images that no material draws are never decoded;
- `load(path)` reads buffers and images only from files inside the model's own directory (symlinks, `..`,
  absolute paths, `file:` and network URIs are refused); `data:` URIs are read in place.

This is validation, not trust: a hostile file can still be large, slow to load or ugly, and the checks do not make a
file authentic. A game that loads files from outside its own package should check a hash it already knows before
calling `load` (Stampede does: SHA-256 against a manifest compiled in, then parse).

## Limits

- 256 joints per character (`CharacterRenderer::load` panics beyond that; `CharacterAsset::load` accepts up to 65535);
  `capacity()` instances per frame.
- One instance buffer, joint texture and set of per-view uniforms: two `prepare` calls before one `submit` overwrite
  each other.
- Two tint slots. Only the first 64 parts can be left out of a draw.
- Base colour only; one skinning set; `CUBICSPLINE` keys without tangents.
- Blended primitives cost one draw per instance; primitives within one instance are not sorted.
