# Nostrich (Blender scripts)

The source scripts for the game's own bird and its kit. Blender 4.5 LTS was used (4.5.9); run each
script in the background with `blender -b` from its own folder. Each reads the step before it by a
relative path, so keep this layout and run them in order.

1. `round3/build_nostrich.py` builds the bird, the saddle, goggles and scarf, paints the atlases, and writes
   `nostrich_round3.blend` and `.glb`, the two atlases, `tint.json`, `tri_counts.json` and review images (about 1 min).
2. `rig/rig_nostrich.py` rigs the bird and adds the Run, Idle and Jump clips. It writes `nostrich_rigged.glb`,
   `nostrich_rigged.blend`, `rig_report.json` and images (about 3.5 min).
3. `kit/build_kit.py` builds the rest of the kit and writes `nostrich_kit.glb`, `nostrich_kit.blend`, the kit atlas,
   `kit_report.json` and images (about 2.5 min).

```
cd round3 && nice -n 19 blender -b --python-exit-code 1 -P build_nostrich.py
cd ../rig  && nice -n 19 blender -b --python-exit-code 1 -P rig_nostrich.py
cd ../kit  && nice -n 19 blender -b --python-exit-code 1 -P build_kit.py
```

Flags go after `--`, for example `... -P rig_nostrich.py -- --no-render`.

- round3: `--tex` (atlases only), `--fit` (build, export and rider fit numbers, no renders), `--quick`, `--scale X`, `--du D`.
- rig: `--no-render`, `--no-check` (no seat check), `--quick`.
- kit: `--no-render`, `--no-check` (no clash check), `--quick`, `--probe`.

Environment variables, both optional:

- `NOSTRICH_RIDER_GLB`: path to the rider's .glb. The rider is a third-party community character and is
  never committed. With it, round3 and rig run the rider fit and seat checks and render the rider images.
  Without it they print a note and skip those steps; the bird and kit are built either way.
- `NOSTRICH_CHARVIEW`: path to the game's built `charview` example. Without it rig skips that step.

After a rebuild, copy the two GLBs into the game, renamed:

```
cp rig/nostrich_rigged.glb ../../assets/nostrich/nostrich.glb
cp kit/nostrich_kit.glb    ../../assets/nostrich/nostrich_kit.glb
```

Everything the scripts write (.blend, .glb, .png, .json, logs) is ignored by git; only the scripts and
this file are kept.

`rider/ride_nostrich.py` re-poses the rich rider (a community character, never committed) for the Nostrich:
`blender -b -P ride_nostrich.py -- <download.glb> <rider.glb> [target_tris] [max_tex] [lift] [scale]`.
It auto-rigs the download and keys a seated `Ride` clip for the game's placement, `anchor_saddle` ·
T(0, lift, 0) · S(scale) (lift 0.3189, scale 1.21; `race-render/src/nostrich.rs` uses the same numbers).
Its constants are fitted to that character's proportions. The output's SHA-256 goes into
`assets/characters.toml` as `processed_sha256`, with the entry's required `permission` line;
the file itself goes in `assets-local/characters/`. `tools/build-apk.sh` packs it into an APK
only when run with an explicit `CHARACTERS=1`.
