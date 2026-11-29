# character-render

Draws rigged glTF characters with wgpu: GPU skinning, toon (banded) or plain shading, an
inverted-hull outline, fog and the output encoding of whoever owns the pass. Plain data in,
pixels out. It has no dependency on any game or race crate, and **it only draws**: no game
rule depends on a mesh or an animation, so the same simulation runs with or without it.

## Use

```rust
use character_render::{CharacterAsset, CharacterRenderer, CharDraw, CharView, Pose};

let (mut asset, _stats) = CharacterAsset::load(path, 2048)?;  // or load_bytes(&glb, 2048)
asset.assign_tint_slots(|m| match m { "tint_feather" => Some(0), _ if m.starts_with("tint_") => Some(1), _ => None });
let mut cr = CharacterRenderer::new(&device, &queue, colour_format, depth_format, 1 /* cameras */);
let id = cr.load(&device, &queue, &asset);                   // upload once
cr.ensure_samples(&device, samples);                         // MSAA count of the pass (1 or 4)

// Each frame: one palette per instance, from a clip and a time.
let clip = asset.clip_index("Run");
let mut palette = Vec::new();
asset.pose(clip, time, &mut palette);
cr.prepare(&queue, &[CharDraw { tints: [feather, kit], ..CharDraw::new(id, model, &palette) }]);
cr.set_view(&queue, 0, &CharView { view_proj, cam_pos, sun_dir, /* light, fog */ ..CharView::studio(..) });
let (draw_calls, triangles) = cr.draw(&mut pass, 0, samples);   // inside your own pass
```

Or on its own, with its own depth buffer and an optional resolve: `cr.render(device, queue,
encoder, target, samples, &view, clear, &draws)` (this is what `examples/charview.rs` does).

- Draw into a pass you own: `prepare`, `set_view` per camera, `draw`. The pass must have the
  colour and depth formats and sample count given to `new` / `ensure_samples`. `draw` binds
  its own group 0: bind yours again afterwards. `draw` is `draw_opaque` then `draw_blended`;
  call them separately to put your own opaque geometry (a sky, say) between them.
- Instance: `CharDraw { asset, model, tints, palette, outline, parts }`; `CharDraw::new(asset,
  model, palette)` gives white tints, every part and an outline. Up to `capacity()` instances
  per `prepare` (`MAX_INSTANCES`, 256, from `new`; `with_capacity` for more); extras are
  dropped. Adjacent instances of one asset with the same `outline` and `parts` share one draw
  per primitive.
- Camera and light: `CharView { view_proj, cam_pos, sun_dir, sun_color, amb_sky, amb_ground,
  fog_color, fog_density, target_px, encode_gamma }`, linear RGB. `CharView::studio` is a
  ready-made warm-sun, no-fog light. Look: `CharLook` (toon, outline width and colour).
- Output: `Unorm` or sRGB targets; `encode_gamma` says whether the shader must gamma-encode.
- Runs on GLES 3 as well as Vulkan: no storage buffers, no `instance_index`, no dynamic
  offsets; 13 of the 16 guaranteed vertex attributes.

## Loading files you do not control

`CharacterAsset::load` and `load_bytes` validate what they read and return `Err` instead of panicking or
allocating without bound: accessors must have the expected type and fit their buffers, indices and joint
indices must be in range, the node tree must have no cycles, a base-colour image over `MAX_SOURCE_IMAGE_PX`
(4096) a side is refused from its header before it is decoded, and `load(path)` reads files only from the
model's own directory (no `..`, absolute paths, symlinks out of it, `file:` or network URIs). That is
validation, not authentication. A game that takes models from untrusted sources should still check a hash it
already knows before parsing, as Stampede does with a manifest compiled into the game. Still panicking by
design: `CharacterRenderer::load` asserts on more than 256 joints.

## Posing

`pose(clip, t, out)` does the whole chain. Split, it is:

```rust
let mut pose = Pose::default();
asset.sample(Some(run), t, &mut pose);            // clip at a time: local transforms per node
let mut idle = Pose::default();
asset.sample(Some(idle_clip), t, &mut idle);
idle.blend(&pose, fade);                          // crossfade: 0 keeps idle, 1 gives run
idle.rotate(neck_3, Quat::from_rotation_y(look)); // game-driven turn, in the node's own axes
let mut world = Vec::new();
asset.model_space(&idle, &mut world);             // every node, model space
asset.palette_from(&world, &mut palette);         // for CharDraw::palette
let saddle = world[asset.node_index("anchor_saddle").unwrap()];  // where to seat the rider
```

- `Pose::blend` lerps translation and scale and slerps rotation the short way.
  `Pose::rotate` multiplies a rotation onto the clip's (local, after it) and accumulates;
  `set_rotation` and `set_translation` replace.
- Model space is the asset's own glTF space, before `fit` and the instance matrix. A node's
  world transform is `model * world[node]` (`node_transform(&pose, node)` for one node).
- Look nodes up by name once (`node_index`) and keep the indices.

## Tint slots

A draw carries `TINT_SLOTS` (2) linear RGB colours. The caller decides, by material name,
which material takes which slot (`assign_tint_slots`, before `load`); the crate knows no
names. A slotted material's base-colour factor RGB is **replaced** by its slot's colour (its
alpha, texture and vertex colour still apply); other materials ignore the slots and draw
exactly as before. So an asset that is never given slots (the rider) renders unchanged.

## Parts and kits

Every mesh node is a part (`parts`, `part_index`, `part_mask`), and `CharDraw::parts` is a
bit mask of the parts to draw (`ALL_PARTS` by default; only the first 64 parts can be left
out). One kit file holding every piece draws only the chosen ones.

A kit in its own file follows the character through `attach_to`, built once:

```rust
let attach = kit.attach_to(&bird, &[("kit_head_helmet", "anchor_head")]);  // rigid piece -> host node
attach.palette(&bird_world, &mut kit_palette);   // per frame, from the bird's model_space
draws.push(CharDraw { parts: kit.part_mask(&["kit_head_helmet", "kit_neck_scarf"]), ..CharDraw::new(kit_id, bird_model, &kit_palette) });
```

The kit draw uses the **bird's** instance matrix; its palette carries the bones and anchors.
Per palette entry of the kit:

- a **skin joint** (the scarf) uses the bird's node with the same name times the kit's own
  inverse bind matrix. The kit's skin must be bound to the bird's skeleton in the bird's rest
  pose, with the same joint names (any parents above the root joint must match too);
- a **rigid piece** uses a bird node times the piece's own local transform: the anchor named
  in the list, else the bird node named like the piece's parent in the kit file. Pieces are
  authored in their anchor's local space, either at the file root (and listed) or under an
  empty named like the anchor (and found by that name);
- anything without a match keeps the kit's own rest pose and is listed in `unmatched`.

Equivalently, a single rigid piece can be drawn with `model * world[anchor]` as its instance
matrix and its rest palette; the attachment just puts every piece and the scarf into one
instance (one joint-texture row) per bird.

## The Nostrich

`nostrich_rigged.glb` (29 joints, 31 palette entries with its two rigid kit pieces).

- Joints: `root` → `body` → `neck_1` … `neck_6` → `head` → `lid_L`, `lid_R`;
  `thigh_X` → `shin_X` → `tarsus_X` → `toe_X` and `wing_1_X` → `wing_2_X` (X = `L`, `R`;
  `L` is the bird's left, +X); `tail_1` → `tail_2`; `scarf_1a` → `scarf_1b`,
  `scarf_2a` → `scarf_2b`. Sagittal bones have local X across the bird, so a pitch is a
  rotation about local X; a local Y rotation of `neck_1` … `neck_3` turns the head sideways.
  The clips never move `root` or `neck_1` … `neck_3`: those are left for the game's
  look-back and head turns (`Pose::rotate`).
- Anchors (empties parented to joints): `anchor_saddle` (on `body`), `anchor_neck`
  (`neck_3`), `anchor_eyes` and `anchor_head` (`head`). Seat a rider at
  `model * world[anchor_saddle]` times its own offset.
- Kit nodes: in the rig, `kit_saddle` and `kit_goggles` (rigid, under their anchors) and
  `kit_scarf` (skinned). The kit file names pieces by slot: `kit_head_helmet`, `kit_head_cap`,
  `kit_head_crown`, `kit_head_headphones`, `kit_eyes_goggles`, `kit_eyes_shades`,
  `kit_neck_scarf`, `kit_neck_bandana`, `kit_neck_bowtie`, `kit_saddle`, on `anchor_head`,
  `anchor_eyes`, `anchor_neck` and `anchor_saddle`. `nostrich_kit.glb` carries the bird's
  skeleton and anchors with each rigid piece under its anchor, so `attach_to(&bird, &[])`
  matches everything (`unmatched` is empty) and the scarf (`kit_neck_scarf`) follows the
  neck and scarf bones.
- Materials: `tint_feather` takes the feather colour (slot 0 by convention), every other
  `tint_*` material the kit colour (slot 1). The asset's tint rule: feather slot =
  `linear(colour) / 0.824`, kit slot = `linear(colour)`. `lens` is `BLEND` (alpha 0.28).
  COLOR_0 carries per-part shades (wings 0.66, brows 0.5, ...).
- Clips (40 fps, every frame keyed, LINEAR): `Run` 0.6 s (one loop is two steps; frame 0 is
  the left foot touching down), `Idle` 2.5 s, `Jump` 0.8 s (starts and ends at rest; the
  game adds the arc).

### Adding clips

- Author them on the rig (`nostrich_rigged.blend`) and export with the others: key every
  frame with LINEAR interpolation (CUBICSPLINE tangents are ignored), leave `root` and
  `neck_1` … `neck_3` alone, and keep the gait phase convention if the clip runs.
- Or export them in a second glTF with the same skeleton (same node names) and copy them in
  with `add_clips_from(&other)`: channels are matched by node name, and channels on nodes the
  bird lacks are dropped. That file must still hold a mesh (any small one), or `load` fails
  with "no triangle meshes".
- Or drive joints from code: `sample(None, ..)` (the rest pose) or any clip, then
  `rotate` / `set_rotation` / `set_translation` per frame.

## Versions a consumer must match

The public API takes and returns these types, so the consumer must use the same major and minor:

| Crate | Version |
|---|---|
| wgpu | 29 (this crate asks for `std`, `parking_lot`, `wgsl` only: pick your backends) |
| glam | 0.29 |

glTF is read with `gltf` 1.4 (`import`, `utils`, `names`; not exposed in the API).

`CharacterAsset` and `CharacterRenderer` are `Send + Sync`. `CharacterRenderer::set_view` takes `&mut self` (it
remembers each view's camera position for sorting blended primitives). There is one instance buffer, one joint texture and one set of per-view
uniforms: two `prepare` calls before one `submit` overwrite each other.

## Supported glTF subset

- Binary `.glb` (self-contained, for `load_bytes`) or `.gltf` with its files (`load`).
- Triangle primitives only; other modes are skipped. Positions, indices and normals
  (a primitive without normals gets smoothed face normals); `TEXCOORD_0`; `COLOR_0`
  (linear, multiplied into the base colour; white when absent); one set of `JOINTS_0` /
  `WEIGHTS_0` (four influences per vertex). Second UV set, tangents and morph targets are
  ignored.
- Materials: name, base-colour factor and base-colour texture, `doubleSided` and `alphaMode`.
  `OPAQUE` ignores alpha. `MASK` discards below `alphaCutoff` and gets no outline. `BLEND`
  draws after every opaque draw in the pass, depth tested without depth writes, instances
  sorted back to front from each view's camera, one draw per blended primitive per instance,
  no outline (primitives of one instance are not sorted among themselves). Normal,
  metal/rough, occlusion and emissive maps are not decoded. Textures larger than the
  `max_tex` argument are box-filtered down; mipmaps are generated. 8-bit images only
  (16 and 32-bit textures come out white). PNG or JPEG, at most 4096 px a side.
- Skins: any number of skins; static meshes get one rigid joint per mesh node, so one code path.
  **At most 256 joints per character** (`CharacterRenderer::load` panics beyond that).
- Animation: translation, rotation and scale channels, `STEP` and `LINEAR` interpolation.
  `CUBICSPLINE` uses only the key values (tangents are ignored). Clips loop. Morph-weight
  channels are ignored.
- `CharacterAsset::fit` scales the rest pose to unit height with the feet on y = 0.

## Example

`cargo run -p character-render --example charview --release -- <file.glb> <out_dir> <name> turntable`
renders offscreen (no window) and writes PNGs. Modes: `turntable`, `strip`, `crossfade`,
`crowd`, `timing`, `info`. `WGPU_BACKEND=gl` forces GLES. The Nostrich, tinted, with two
pieces and a turned neck:

    charview nostrich_rigged.glb out bird --anim Idle \
        --tint-slot tint_feather=0 --tint-slot 'tint_*=1' --tint 0='#1f9e89/0.824' --tint 1='#d62828' \
        --parts nostrich_body,kit_goggles,kit_scarf --turn neck_1=0,25,0 turntable

`--kit <file> --kit-parts a,b --anchor <piece>=<node>` draws a kit file on the character,
`--from Idle ... crossfade` fades between clips, `--focus anchor_eyes --zoom 0.12` frames
a close-up. The usage line at the top of `examples/charview.rs` lists every option.

See `docs/api/character-render.md` at the repository root for the full call list.
