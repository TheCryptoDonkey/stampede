//! Ostrich accessories and jockey attire, bought with banked race Bitcoin, and the
//! Nostrich's free kit (head, eyes, neck, saddle cloth, colour) on a second tab.

use super::{common, Ctx, Screen, Transition};
use crate::render::ScenePass;
use crate::ui::icons::Icon;
use crate::ui::{feedback, progress, theme, widgets};
use egui::{pos2, vec2, Align2, Color32, Rect};

pub struct WardrobeScreen {
    t: f32,
    yaw: f32,
    /// 0 = bought attire, 1 = the free kit.
    tab: u8,
    /// Kit tab: a piece the game sells that the player has looked at but not bought (head, eyes,
    /// neck). It is only a preview of the row; the profile kit is untouched until it is bought.
    browse: [Option<u8>; 3],
    stage: common::StagePaint,
}

impl WardrobeScreen {
    pub fn new() -> Self {
        Self {
            t: 0.0,
            yaw: 0.5,
            tab: 0,
            browse: [None; 3],
            stage: Default::default(),
        }
    }

    /// The kit tab open (for `--shot wardrobe_kit_sample`).
    pub fn kit_sample() -> Self {
        Self { tab: 1, ..Self::new() }
    }

    /// The kit tab with the crown (not bought) on show in the head row (`--shot wardrobe_kit_locked_sample`).
    pub fn kit_locked_sample() -> Self {
        Self { tab: 1, browse: [Some(3), None, None], ..Self::new() }
    }
}

impl Screen for WardrobeScreen {
    fn name(&self) -> &'static str {
        "wardrobe"
    }
    fn update(&mut self, ctx: &mut Ctx) -> Transition {
        common::begin(ctx, &mut self.t);
        self.yaw += ctx.dt * 0.3;
        let c = ctx.profile.character;
        let attire = progress::attire(ctx.profile, c);
        crate::game::stage::show_garage_attire(c, attire, self.yaw);
        crate::game::stage::set_focus(if common::Layout::new(ctx.viewport.safe).portrait { 0.5 } else { 0.22 });
        if common::Layout::new(ctx.viewport.safe).portrait { crate::game::stage::set_portrait_focus(0.3, 2.1); }
        Transition::None
    }
    fn back(&mut self, ctx: &mut Ctx) -> Transition {
        feedback::back(ctx);
        Transition::Pop
    }
    fn paint_scene(&mut self, pass: &mut ScenePass) {
        self.stage.paint(pass);
    }
    fn draw(&mut self, ctx: &mut Ctx, ui: &egui::Context) -> Transition {
        let mut out = Transition::None;
        common::page(ctx.viewport.screen, ctx.time as f32, ui, 0.35, |ui, _| {
            let hd = widgets::header(ui, ctx.viewport.safe, "Wardrobe", widgets::enter(self.t, 0));
            if hd.back.clicked() {
                out = self.back(ctx);
            }
            let mut body = hd.body;
            let portrait = common::Layout::new(ctx.viewport.safe).portrait;
            if portrait { body.min.y += body.height() * 0.46; }
            let p = ui.painter().clone();
            let character = ctx.profile.character;
            let left = body.left() + if portrait { 0.0 } else { body.width() * 0.43 };
            let width = (body.right() - left - 12.0) * 0.5;
            let y = body.top() + 49.0;
            let height = ((body.height() - 83.0) / 4.0).clamp(36.0, 52.0);
            p.text(
                pos2(left, body.top() + 10.0),
                Align2::LEFT_CENTER,
                format!(
                    "Banked Bitcoin: {}",
                    progress::grouped(ctx.profile.progress.sats)
                ),
                theme::ui_bold(15.0),
                theme::GOLD,
            );
            let tab_btn = |x: f32| Rect::from_center_size(pos2(x, body.top() + 10.0), vec2(66.0, 26.0));
            for (i, name) in ["Attire", "Kit"].into_iter().enumerate() {
                let r = tab_btn(body.right() - 33.0 - (1 - i) as f32 * 72.0);
                let btn = widgets::Btn::new(name).size(12.0).selected(self.tab == i as u8);
                if widgets::button(ui, r, &format!("wardrobe-tab-{i}"), &btn).clicked() && self.tab != i as u8 {
                    feedback::tap(ctx);
                    self.tab = i as u8;
                }
            }
            if self.tab == 1 {
                kit_rows(ui, ctx, &p, &mut self.browse, left, body.right() - left, y, body.height());
            }
            for slot in 0..2 {
                if self.tab != 0 { break; }
                let x = left + slot as f32 * (width + 12.0);
                p.text(
                    pos2(x, y - 20.0),
                    Align2::LEFT_CENTER,
                    if slot == 0 { "OSTRICH" } else { "JOCKEY" },
                    theme::ui_bold(12.0),
                    theme::TEXT,
                );
                for id in 0..4u8 {
                    let r = Rect::from_min_size(
                        pos2(x, y + id as f32 * height),
                        vec2(width, height - 5.0),
                    );
                    let owned = progress::owns_attire(ctx.profile, slot, id);
                    let worn = progress::attire(ctx.profile, character)[slot + 1] == id;
                    let name = progress::ATTIRE_NAMES[slot][id as usize];
                    let label = if worn {
                        format!("{name} — wearing")
                    } else if owned {
                        format!("Wear {name}")
                    } else {
                        format!("Buy {name} · {}", progress::ATTIRE_PRICES[id as usize])
                    };
                    let btn = widgets::Btn::new(&label).size(12.0).enabled(!worn);
                    if widgets::button(ui, r, &format!("wardrobe-{slot}-{id}"), &btn).clicked() {
                        match progress::wear_attire(ctx.profile, character, slot, id) {
                            Ok(_) => {
                                feedback::tap(ctx);
                                ctx.save_profile();
                            }
                            Err(progress::BuyError::Short(n)) => ctx.say(format!(
                                "Earn {} more Bitcoin in races",
                                progress::grouped(n)
                            )),
                            Err(_) => {}
                        }
                    }
                }
            }
            p.text(
                pos2(left, body.bottom() - 8.0),
                Align2::LEFT_BOTTOM,
                if portrait { "Cosmetic only. Racing stays the same." } else { "Purely cosmetic. Same speed, turning and power-ups." },
                theme::ui_medium(11.0),
                theme::TEXT_DIM,
            );
        });
        out
    }
}

/// The kit tab: one row per slot with previous / next taps (the colour row is eight swatches).
/// Free pieces change the profile kit and save it. The three pieces the game sells (crown, goggles,
/// scarf) show as locked until the attire is bought, with the same buy tap as the Attire tab;
/// once bought, picking one wears that attire.
fn kit_rows(ui: &mut egui::Ui, ctx: &mut Ctx, p: &egui::Painter, browse: &mut [Option<u8>; 3], left: f32, width: f32, y: f32, body_h: f32) {
    let height = ((body_h - 83.0) / 5.0).clamp(30.0, 52.0);
    p.text(pos2(left, y - 20.0), Align2::LEFT_CENTER, "KIT", theme::ui_bold(12.0), theme::TEXT);
    let label_w = 70.0;
    let arrow_w = 40.0;
    for (slot, (title, names)) in progress::KIT_SLOTS.iter().enumerate() {
        let row = Rect::from_min_size(pos2(left, y + slot as f32 * height), vec2(width, height - 5.0));
        let cur = progress::kit_choice(ctx.profile, slot);
        p.text(pos2(row.left() + 4.0, row.center().y), Align2::LEFT_CENTER, *title, theme::ui_bold(12.0), theme::TEXT_DIM);
        let mut change = None;
        let looking = browse.get(slot).copied().flatten().filter(|v| {
            let id = progress::kit_piece_attire(slot, *v);
            id != 0 && !progress::owns_attire(ctx.profile, 0, id)
        });
        if slot < 4 {
            let prev = Rect::from_min_size(pos2(row.left() + label_w, row.top()), vec2(arrow_w, row.height()));
            let next = Rect::from_min_size(pos2(row.right() - arrow_w, row.top()), vec2(arrow_w, row.height()));
            let shown = looking.unwrap_or(cur);
            if widgets::button(ui, prev, &format!("wardrobe-kit-{slot}-prev"), &widgets::Btn::new("").icon(Icon::ChevronLeft)).clicked() {
                change = Some(shown as i32 - 1);
            }
            if widgets::button(ui, next, &format!("wardrobe-kit-{slot}-next"), &widgets::Btn::new("").icon(Icon::ChevronRight)).clicked() {
                change = Some(shown as i32 + 1);
            }
            let name = names.get(shown as usize).copied().unwrap_or("None");
            let mid = Rect::from_min_max(pos2(prev.right() + 4.0, row.top()), pos2(next.left() - 4.0, row.bottom()));
            if looking.is_some() {
                // Locked: the buy tap, worded as in the Attire tab.
                let id = progress::kit_piece_attire(slot, shown);
                let label = format!("Buy {name} · {}", progress::ATTIRE_PRICES[id as usize]);
                if widgets::button(ui, mid, &format!("wardrobe-kit-{slot}-buy"), &widgets::Btn::new(&label).size(12.0).icon(Icon::Lock)).clicked() {
                    match progress::wear_attire(ctx.profile, ctx.profile.character, 0, id) {
                        Ok(_) => {
                            feedback::tap(ctx);
                            browse[slot] = None;
                            ctx.save_profile();
                        }
                        Err(progress::BuyError::Short(n)) => ctx.say(format!("Earn {} more Bitcoin in races", progress::grouped(n))),
                        Err(_) => {}
                    }
                }
            } else {
                p.text(mid.center(), Align2::CENTER_CENTER, name, theme::ui_bold(14.0), theme::TEXT);
            }
        } else {
            let gap = 5.0;
            let n = race_render::KIT_COLOURS.len();
            let x0 = row.left() + label_w;
            let sw = (row.right() - x0 - gap * (n as f32 - 1.0)) / n as f32;
            for (c, (name, rgb)) in race_render::KIT_COLOURS.iter().enumerate() {
                let r = Rect::from_min_size(pos2(x0 + c as f32 * (sw + gap), row.top()), vec2(sw, row.height()));
                let btn = widgets::Btn::new("").selected(c as u8 == cur);
                if widgets::button(ui, r, &format!("wardrobe-kit-colour-{name}"), &btn).clicked() {
                    change = Some(c as i32);
                }
                let col = Color32::from_rgb((rgb[0] * 255.0) as u8, (rgb[1] * 255.0) as u8, (rgb[2] * 255.0) as u8);
                widgets::chip(p, r.center(), (sw.min(r.height()) * 0.5 - 6.0).max(5.0), col);
            }
        }
        if let Some(v) = change {
            let shown = v.rem_euclid(names_len(slot)) as u8;
            match progress::set_kit(ctx.profile, slot, v) {
                Ok(()) => {
                    if let Some(b) = browse.get_mut(slot) { *b = None; }
                    feedback::tap(ctx);
                    ctx.save_profile();
                }
                Err(progress::KitError::Locked(_)) => {
                    // Not bought: show it locked, change nothing.
                    if let Some(b) = browse.get_mut(slot) { *b = Some(shown); }
                    feedback::tap(ctx);
                }
            }
        }
    }
}

/// How many choices kit `slot` offers.
fn names_len(slot: usize) -> i32 {
    if slot == 4 { race_render::KIT_COLOURS.len() } else { progress::KIT_SLOTS.get(slot).map_or(1, |s| s.1.len()) }.max(1) as i32
}
