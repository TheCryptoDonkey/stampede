// Skinned characters with toon (banded) or plain shading and an inverted-hull
// outline. Joint palettes are read from an Rgba32Float texture (one row per
// instance, four texels per joint), GLES 3 friendly. Fog and the output
// encoding come from the view, so it can draw inside another renderer's pass.

struct G {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    amb_sky: vec4<f32>,
    amb_ground: vec4<f32>,
    // x toon (1) or plain (0), y outline width px, zw target size
    params: vec4<f32>,
    outline: vec4<f32>,
    // rgb fog colour (linear), w density
    fog: vec4<f32>,
    // x: 1 = write gamma-encoded colour, 0 = linear; y: sky rim strength (toon)
    misc: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: G;
@group(0) @binding(1) var joints: texture_2d<f32>;
@group(1) @binding(0) var base_tex: texture_2d<f32>;
@group(1) @binding(1) var base_samp: sampler;
// base: base-colour factor (rgb 1 when a tint slot replaces it);
// info: x tint slot (-1 none, 0, 1), y alpha cutoff (MASK).
struct M {
    base: vec4<f32>,
    info: vec4<f32>,
};
@group(1) @binding(2) var<uniform> mat: M;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) onrm: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) jn: vec4<u32>,
    @location(5) wt: vec4<f32>,
    @location(6) m0: vec4<f32>,
    @location(7) m1: vec4<f32>,
    @location(8) m2: vec4<f32>,
    @location(9) m3: vec4<f32>,
    // rgb tint slot 0 (linear), w joint texture row
    @location(10) tint: vec4<f32>,
    @location(11) color: vec4<f32>,
    // rgb tint slot 1 (linear)
    @location(12) tint1: vec4<f32>,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) wnrm: vec3<f32>,
    @location(2) uv: vec2<f32>,
    // rgb: COLOR_0 times the material's tint slot; a: COLOR_0 alpha
    @location(3) tint: vec4<f32>,
};

fn joint(row: i32, j: u32) -> mat4x4<f32> {
    let x = i32(j) * 4;
    return mat4x4<f32>(
        textureLoad(joints, vec2<i32>(x, row), 0),
        textureLoad(joints, vec2<i32>(x + 1, row), 0),
        textureLoad(joints, vec2<i32>(x + 2, row), 0),
        textureLoad(joints, vec2<i32>(x + 3, row), 0),
    );
}

fn skin_matrix(in: VIn) -> mat4x4<f32> {
    let row = i32(in.tint.w + 0.5);
    let model = mat4x4<f32>(in.m0, in.m1, in.m2, in.m3);
    var s = joint(row, in.jn.x) * in.wt.x;
    if (in.wt.y > 0.0) { s = s + joint(row, in.jn.y) * in.wt.y; }
    if (in.wt.z > 0.0) { s = s + joint(row, in.jn.z) * in.wt.z; }
    if (in.wt.w > 0.0) { s = s + joint(row, in.jn.w) * in.wt.w; }
    return model * s;
}

// Fog by distance to the camera, then the target's encoding.
fn finish(col: vec3<f32>, wpos: vec3<f32>) -> vec4<f32> {
    let f = 1.0 - exp(-g.fog.w * length(g.cam_pos.xyz - wpos));
    var c = mix(col, g.fog.rgb, f);
    if (g.misc.x > 0.5) {
        c = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    }
    return vec4<f32>(c, 1.0);
}

fn xform_dir(m: mat4x4<f32>, n: vec3<f32>) -> vec3<f32> {
    // Fine for uniform scale, which is all the fitted characters use.
    return normalize((m * vec4<f32>(n, 0.0)).xyz);
}

@vertex
fn vs_main(in: VIn) -> VOut {
    var o: VOut;
    let m = skin_matrix(in);
    let wp = m * vec4<f32>(in.pos, 1.0);
    o.wpos = wp.xyz;
    o.wnrm = xform_dir(m, in.nrm);
    o.clip = g.view_proj * wp;
    o.uv = in.uv;
    var t = in.color.rgb;
    if (mat.info.x > 0.5) {
        t = t * in.tint1.rgb;
    } else if (mat.info.x > -0.5) {
        t = t * in.tint.rgb;
    }
    o.tint = vec4<f32>(t, in.color.a);
    return o;
}

// Lit colour of a fragment with base colour `base`, before fog.
fn shade(in: VOut, front: bool, base: vec3<f32>) -> vec3<f32> {
    var n = normalize(in.wnrm);
    if (!front) { n = -n; }
    let sun = normalize(g.sun_dir.xyz);
    let v = normalize(g.cam_pos.xyz - in.wpos);
    let ndl = dot(n, sun);
    var col: vec3<f32>;
    if (g.params.x > 0.5) {
        // Toon: three flat light bands with narrow soft edges, flat ambient,
        // a hard rim on the lit side. The shadow band keeps a little sun so it
        // reads as a lighter shade, not a dark one.
        let b1 = smoothstep(-0.06, 0.0, ndl);
        let b2 = smoothstep(0.50, 0.56, ndl);
        let light = 0.10 + 0.42 * b1 + 0.22 * b2;
        let amb = mix(g.amb_ground.rgb, g.amb_sky.rgb, 0.6) * 0.75 + vec3<f32>(0.045);
        col = base * (g.sun_color.rgb * light + amb);
        // The lit shader's broad, cool fill (common.wgsl), so faces stay
        // legible in shade and at night.
        col = col + base * vec3<f32>(0.075, 0.085, 0.11) * max(dot(n, v), 0.0);
        let fres = 1.0 - clamp(dot(n, v), 0.0, 1.0);
        let rim = smoothstep(0.62, 0.68, fres) * smoothstep(0.0, 0.25, ndl);
        col = col + base * g.sun_color.rgb * rim * 0.35;
        // A soft sky rim on the shaded side: the silhouette holds against a dark
        // or busy backdrop at range.
        // It fades in with distance, so nothing up close (the rider's own bird) wears it.
        let far = smoothstep(8.0, 25.0, distance(g.cam_pos.xyz, in.wpos));
        let sky_rim = smoothstep(0.45, 0.85, fres) * (1.0 - smoothstep(-0.1, 0.3, ndl)) * far;
        col = col + g.amb_sky.rgb * sky_rim * g.misc.y;
    } else {
        // Plain: wrapped sun and hemisphere light, close to the game's lit shader.
        let diffuse = clamp((ndl + 0.22) / 1.22, 0.0, 1.0);
        let hemi = mix(g.amb_ground.rgb, g.amb_sky.rgb, n.y * 0.5 + 0.5);
        col = base * (g.sun_color.rgb * diffuse * 0.84 + hemi * 0.64 + vec3<f32>(0.045));
        col = col + base * vec3<f32>(0.075, 0.085, 0.11) * max(dot(n, v), 0.0);
    }
    return col;
}

@fragment
fn fs_main(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let base = textureSample(base_tex, base_samp, in.uv).rgb * mat.base.rgb * in.tint.rgb;
    return finish(shade(in, front, base), in.wpos);
}

// glTF MASK: cut out below the cutoff, otherwise opaque.
@fragment
fn fs_mask(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let s = textureSample(base_tex, base_samp, in.uv);
    if (s.a * mat.base.a * in.tint.a < mat.info.y) {
        discard;
    }
    return finish(shade(in, front, s.rgb * mat.base.rgb * in.tint.rgb), in.wpos);
}

// glTF BLEND: straight alpha, blended over what is drawn.
@fragment
fn fs_blend(in: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let s = textureSample(base_tex, base_samp, in.uv);
    let c = finish(shade(in, front, s.rgb * mat.base.rgb * in.tint.rgb), in.wpos);
    return vec4<f32>(c.rgb, clamp(s.a * mat.base.a * in.tint.a, 0.0, 1.0));
}

struct OOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
};

@vertex
fn vs_outline(in: VIn) -> OOut {
    var o: OOut;
    let m = skin_matrix(in);
    let wp = m * vec4<f32>(in.pos, 1.0);
    let wn = xform_dir(m, in.onrm);
    var c = g.view_proj * wp;
    // Extrude in screen space along the projected normal: constant pixel width.
    let cn = (g.view_proj * vec4<f32>(wn, 0.0)).xy;
    let len = max(length(cn), 1e-5);
    let px = g.params.y;
    c = vec4<f32>(c.xy + cn / len * px * 2.0 / g.params.zw * c.w, c.z, c.w);
    o.clip = c;
    o.wpos = wp.xyz;
    return o;
}

@fragment
fn fs_outline(in: OOut) -> @location(0) vec4<f32> {
    return finish(g.outline.rgb, in.wpos);
}
