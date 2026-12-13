// Builds presentation/project_numbers.pptx: 3 slides: exercise recognition, form check, live demo (embedded video).
// Images: python presentation/make_images.py -> presentation/images/ (run first).
// Every number comes from a committed results file or command:
//   slide 1: results/test_cnn/summary.csv (CNN), results/test/ (M11: GRU, transformer, MLP, cross-view 0.52 / 0.90),
//            results/baselines_test.csv (logistic regression 0.877); parameter counts = src.models.count_parameters,
//            printed by python -m src.train at the start of every run (CNN 115,015, GRU 187,911, transformer 73,799, MLP 42,887)
//   slide 2: results/qevd_form/{push_up,squat}_test.csv; 0.62 = results/classical_form/push_up_summary.csv;
//            944 groups / 0.0% = python -m src.qevd_people; feet widths = presentation/images/captions.json;
//            random forest won 7 of 11 = the model column of results/qevd_form/{push_up,squat}_test.csv
//   slide 1 also: 12,510 windows = python -m src.check_data; 7 of 10 wrong videos = results/test/ GRU confusion (M11)
//   slide 3: no numbers; the video presentation/demo.mp4 (gitignored) is a screen recording of python demo/form_demo.py --webcam,
//            sped up ~3x and re-encoded (ffmpeg -vf fps=30 -crf 24 -an); its cover is presentation/images/demo_cover.png (frame at 22.5 s)
// Needs Node + pptxgenjs 3.12, react-icons, react, react-dom, sharp (npm install pptxgenjs@3.12.0 react-icons react react-dom sharp) and APPLY_THEME = path to the pptx skill's apply_theme.js.
// Run: APPLY_THEME=/path/to/apply_theme.js node presentation/build_deck.js presentation/project_numbers.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME);

const OUT = process.argv[2] || "project_numbers.pptx";
const IMG = path.join(__dirname, "images");

const THEME = {
  name: "Form Evaluator",
  headFontFace: "Arial",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "15181D", lt1: "FFFFFF", dk2: "2B3038", lt2: "F1F3F5",
    accent1: "FF5A36", accent2: "1FA89C", accent3: "9AA3B2", accent4: "FFC233",
    accent5: "5B6576", accent6: "D7DCE3", hlink: "FF5A36", folHlink: "5B6576",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Exercise recognition and form check from pose keypoints";
const C = pres.SchemeColor;

// ---------- layouts ----------
const titleBox = { x: 0.4, y: 0.25, w: 9.2, h: 0.55 };
const msgBox = { x: 0.4, y: 0.8, w: 9.2, h: 0.4 };
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", ...titleBox, fontSize: 28, bold: true, color: C.text1, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", ...msgBox, fontSize: 14, color: C.accent5, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 9.2, y: 5.3, w: 0.4, h: 0.2, fontSize: 9, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", ...titleBox, fontSize: 28, bold: true, color: C.background1, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", ...msgBox, fontSize: 14, color: C.accent6, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 9.2, y: 5.3, w: 0.4, h: 0.2, fontSize: 9, color: C.accent3, align: "right" },
});


// ---------- helpers ----------
// one box of a pipeline diagram: bold heading + small text; style "plain" | "ours" (orange border) | "dark"
function box(slide, name, x, y, w, h, head, body, style = "plain") {
  const fill = style === "dark" ? C.text2 : style === "ours" ? C.background1 : C.background2;
  const line = style === "ours" ? { color: C.accent1, width: 2 } : { type: "none" };
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line, rectRadius: 0.06, objectName: name });
  const headColor = style === "dark" ? C.background1 : C.text1;
  const bodyColor = style === "dark" ? C.accent6 : C.text2;
  slide.addText(head, { x: x + 0.08, y: y + 0.06, w: w - 0.16, h: 0.28, fontSize: 11, bold: true, color: headColor, margin: 0, valign: "top", isTextBox: true, objectName: name + " heading" });
  slide.addText(body, { x: x + 0.08, y: y + 0.34, w: w - 0.16, h: h - 0.4, fontSize: 9, color: bodyColor, margin: 0, valign: "top", isTextBox: true, objectName: name + " text" });
}

// three portrait (3:4) image tiles with a caption under each
function tiles(slide, name, x, y, w, files, captions, captionColor) {
  const gap = 0.07, tw = (w - 2 * gap) / 3, th = tw * 4 / 3;
  files.forEach((f, i) => {
    const tx = x + i * (tw + gap);
    slide.addImage({ path: path.join(IMG, f), x: tx, y, w: tw, h: th, altText: captions[i], objectName: `${name} ${i + 1}` });
    slide.addText(captions[i], { x: tx, y: y + th + 0.03, w: tw, h: 0.32, fontSize: 8.5, color: captionColor, margin: 0, align: "center", valign: "top", isTextBox: true, objectName: `${name} caption ${i + 1}` });
  });
  return th;
}

function credit(slide, text, color) {
  slide.addText(text, { x: 4.5, y: 5.3, w: 4.6, h: 0.2, fontSize: 8, color, margin: 0, align: "right", isTextBox: true, objectName: "Credit" });
}

// ---------- diagram + chart helpers (charts are drawn as shapes so Keynote shows them too) ----------
let ICONS = {};   // name -> "image/png;base64,..." (white glyph), filled in by renderIcons() before the slides are built

async function renderIcons() {
  const React = require("react");
  const { renderToStaticMarkup } = require("react-dom/server");
  const sharp = require("sharp");
  const fa = require("react-icons/fa");
  const pick = { video: fa.FaVideo, pose: fa.FaChild, clean: fa.FaSlidersH, window: fa.FaLayerGroup, brain: fa.FaBrain,
                 target: fa.FaBullseye, home: fa.FaHome, ruler: fa.FaRulerCombined, users: fa.FaUsers, tree: fa.FaSitemap,
                 check: fa.FaClipboardCheck };
  for (const [name, Icon] of Object.entries(pick)) {
    const svg = renderToStaticMarkup(React.createElement(Icon, { size: 256, color: "#FFFFFF" }));
    const png = await sharp(Buffer.from(svg)).png().toBuffer();
    ICONS[name] = "image/png;base64," + png.toString("base64");
  }
}

const NODE_W = 1.05, CIRCLE = 0.5;

// one step of the pipeline: icon in a colored circle, bold label, small explanation under it
function node(slide, name, cx, top, icon, color, label, sub, subH = 0.95) {
  slide.addShape(pres.ShapeType.ellipse, { x: cx - CIRCLE / 2, y: top, w: CIRCLE, h: CIRCLE, fill: { color }, line: { type: "none" }, objectName: name + " circle" });
  slide.addImage({ data: ICONS[icon], x: cx - 0.14, y: top + 0.11, w: 0.28, h: 0.28, altText: label, objectName: name + " icon" });
  slide.addText(label, { x: cx - NODE_W / 2, y: top + CIRCLE + 0.05, w: NODE_W, h: 0.2, fontSize: 9, bold: true, color: C.text1, margin: 0, align: "center", isTextBox: true, objectName: name + " label" });
  slide.addText(sub, { x: cx - NODE_W / 2, y: top + CIRCLE + 0.26, w: NODE_W, h: subH, fontSize: 7.5, color: C.text2, margin: 0, align: "center", valign: "top", isTextBox: true, objectName: name + " text" });
}

function hline(slide, name, x1, x2, y, color, head = true) {
  slide.addShape(pres.ShapeType.line, { x: x1, y, w: x2 - x1, h: 0, line: { color, width: 1.25, endArrowType: head ? "triangle" : undefined }, objectName: name });
}
function vline(slide, name, x, y1, y2, color) {
  slide.addShape(pres.ShapeType.line, { x, y: y1, w: 0, h: y2 - y1, line: { color, width: 1.25 }, objectName: name });
}

// tinted region holding the parts we trained, with a small icon + heading in its top-left corner
function container(slide, name, x, y, w, h, color, icon, heading) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color, transparency: 90 }, line: { color, width: 1.25 }, rectRadius: 0.08, objectName: name });
  slide.addShape(pres.ShapeType.ellipse, { x: x + 0.1, y: y + 0.07, w: 0.24, h: 0.24, fill: { color }, line: { type: "none" }, objectName: name + " badge" });
  slide.addImage({ data: ICONS[icon], x: x + 0.15, y: y + 0.12, w: 0.14, h: 0.14, altText: heading, objectName: name + " icon" });
  slide.addText(heading, { x: x + 0.4, y: y + 0.07, w: w - 0.5, h: 0.24, fontSize: 9, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: name + " heading" });
}

// a model inside a container: bold name, then its layers in small text
function chip(slide, name, x, y, w, h, title, detail) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: C.background1 }, line: { color: C.accent6, width: 0.75 }, rectRadius: 0.05, objectName: name });
  slide.addText([{ text: title, options: { bold: true, color: C.text1, breakLine: true } }, { text: detail, options: { color: C.text2 } }],
    { x: x + 0.07, y: y + 0.02, w: w - 0.14, h: h - 0.04, fontSize: 7.5, margin: 0, valign: "middle", isTextBox: true, objectName: name + " text" });
}

// vertical bars from 0 to 1 with the value printed above each bar
function barsV(slide, name, x, y, w, h, title, labels, values, colors) {
  slide.addText(title, { x, y, w, h: 0.22, fontSize: 8.5, bold: true, color: C.text2, margin: 0, align: "center", isTextBox: true, objectName: name + " title" });
  const top = y + 0.42, base = y + h - 0.22, slot = w / labels.length, bw = slot * 0.6;
  slide.addShape(pres.ShapeType.line, { x, y: base, w, h: 0, line: { color: C.accent3, width: 0.75 }, objectName: name + " axis" });
  labels.forEach((lab, i) => {
    const bh = (base - top) * values[i], bx = x + i * slot + (slot - bw) / 2;
    slide.addShape(pres.ShapeType.rect, { x: bx, y: base - bh, w: bw, h: bh, fill: { color: colors[i] }, line: { type: "none" }, objectName: `${name} bar ${i + 1}` });
    slide.addText(values[i].toFixed(3), { x: x + i * slot, y: base - bh - 0.19, w: slot, h: 0.17, fontSize: 8, bold: true, color: C.text1, margin: 0, align: "center", isTextBox: true, objectName: `${name} value ${i + 1}` });
    slide.addText(lab, { x: x + i * slot, y: base + 0.03, w: slot, h: 0.17, fontSize: 7.5, color: C.text2, margin: 0, align: "center", isTextBox: true, objectName: `${name} label ${i + 1}` });
  });
}

// horizontal bars from 0 to 1, a dashed line at the pass bar, value at the end of each bar
function barsH(slide, name, x, y, w, h, title, rows, bar, passColor, failColor) {
  slide.addText(title, { x, y, w, h: 0.22, fontSize: 8.5, bold: true, color: C.text2, margin: 0, align: "center", isTextBox: true, objectName: name + " title" });
  const labW = 1.3, x0 = x + labW + 0.05, plotW = w - labW - 0.4, top = y + 0.26, rowH = (h - 0.3) / rows.length;
  rows.forEach(([lab, v], i) => {
    const ry = top + i * rowH;
    slide.addText(lab, { x, y: ry, w: labW, h: rowH, fontSize: 7, color: C.text2, margin: 0, align: "right", valign: "middle", isTextBox: true, objectName: `${name} label ${i + 1}` });
    slide.addShape(pres.ShapeType.rect, { x: x0, y: ry + rowH * 0.15, w: plotW * v, h: rowH * 0.7, fill: { color: v >= bar ? passColor : failColor }, line: { type: "none" }, objectName: `${name} bar ${i + 1}` });
    slide.addText(v.toFixed(2), { x: x0 + plotW * v + 0.03, y: ry, w: 0.3, h: rowH, fontSize: 7, bold: true, color: C.text1, margin: 0, valign: "middle", isTextBox: true, objectName: `${name} value ${i + 1}` });
  });
  slide.addShape(pres.ShapeType.line, { x: x0 + plotW * bar, y: top - 0.04, w: 0, h: rowH * rows.length + 0.04, line: { color: C.text1, width: 0.75, dashType: "dash" }, objectName: name + " bar line" });
  slide.addText(`pass ≥ ${bar.toFixed(2)}`, { x: x0 + plotW * bar - 0.4, y: top + rowH * rows.length, w: 0.8, h: 0.14, fontSize: 6.5, italic: true, color: C.text1, margin: 0, align: "center", isTextBox: true, objectName: name + " bar label" });
}

function card(slide, name, x, y, w, h, big, text, bigColor) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.06, objectName: name });
  slide.addText(big, { x: x + 0.12, y: y + 0.06, w: w - 0.24, h: 0.42, fontSize: 24, bold: true, fontFace: THEME.headFontFace, color: bigColor, margin: 0, isTextBox: true, objectName: name + " number" });
  slide.addText(text, { x: x + 0.12, y: y + 0.5, w: w - 0.24, h: h - 0.55, fontSize: 8.5, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: name + " text" });
}

const TOP = 1.3;                         // top of the pipeline circles
const MID = TOP + CIRCLE / 2;            // the arrows run at circle height
const CX = [0.92, 2.04, 3.16, 4.28];     // centers of the 4 input steps

// ---------- slide 1: exercise recognition ----------
function slide1() {
  pres.addSection({ title: "Exercise recognition" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Exercise recognition" });
  s.addText("Exercise recognition", { placeholder: "title" });
  s.addText("Deep learning on pose keypoints: 4 models score about 0.94 on 4 people they never saw", { placeholder: "body" });

  // pipeline: video -> MediaPipe -> clean -> windows -> [our 4 models] -> 7 exercises
  node(s, "Video", CX[0], TOP, "video", C.text2, "Phone video", "Mendeley: 975 videos, 26 people, 7 exercises, front / side / diagonal, 15 fps");
  node(s, "Pose", CX[1], TOP, "pose", C.accent5, "MediaPipe Pose", "pretrained CNN, frozen (not ours): 33 joints × (x, y, z) per frame");
  node(s, "Clean", CX[2], TOP, "clean", C.text2, "Clean + normalize", "drop junk frames, fill gaps; center on hips, ÷ torso length (3D)");
  node(s, "Window", CX[3], TOP, "window", C.text2, "4 s windows", "60 frames × 99 numbers, 50% overlap: 12,510 windows");
  for (let i = 0; i < 3; i++) hline(s, `Arrow ${i + 1}`, CX[i] + CIRCLE / 2 + 0.04, CX[i + 1] - CIRCLE / 2 - 0.04, MID, C.accent3);

  // our models: one input tensor fans out to 4 architectures, each ends in Linear -> 7 logits
  const bx = 4.9, bw = 3.48, by = 1.2, bh = 1.98;
  container(s, "Ours", bx, by, bw, bh, C.accent1, "brain", "Trained by us in PyTorch · input (B, 60, 99)");
  const models = [
    ["Temporal CNN · 115k params · 0.941", "Conv1d k=5, 64 ch → 2 residual blocks + BatchNorm → avg pool"],
    ["GRU · 188k params · 0.938", "2 layers × 128 hidden, reads frames in order → last hidden state"],
    ["Transformer · 74k params · 0.935", "embed 64 + sine positions → 2 layers × 4 attention heads → mean pool"],
    ["MLP · 43k params · 0.917", "mean + max over time (ignores order) → 2 × Linear 128 + ReLU"],
  ];
  const cx0 = bx + 0.32, cw = 2.98, ch = 0.37, cy0 = by + 0.38, cgap = 0.03;
  const fanX = bx + 0.17;
  hline(s, "Arrow 4", CX[3] + CIRCLE / 2 + 0.04, fanX, MID, C.accent3, false);
  vline(s, "Fan in", fanX, MID, cy0 + 3 * (ch + cgap) + ch / 2, C.accent3);
  models.forEach(([t, d], i) => {
    const y = cy0 + i * (ch + cgap);
    chip(s, `Model ${i + 1}`, cx0, y, cw, ch, t, d);
    hline(s, `Fan arrow ${i + 1}`, fanX, cx0, y + ch / 2, C.accent3);
  });
  const outX = 9.17, mergeX = bx + bw + 0.1;
  models.forEach((_, i) => hline(s, `Merge ${i + 1}`, cx0 + cw, mergeX, cy0 + i * (ch + cgap) + ch / 2, C.accent1, false));
  vline(s, "Merge line", mergeX, MID, cy0 + 3 * (ch + cgap) + ch / 2, C.accent1);
  hline(s, "Arrow out", mergeX, outX - CIRCLE / 2 - 0.03, MID, C.accent1);
  node(s, "Output", outX, TOP, "target", C.accent1, "7 exercises", "Linear → softmax; a video = average of its windows", 0.6);

  s.addText("Training: cross-entropy · Adam lr 1e-3, weight decay 1e-4 · cosine schedule · 30 epochs · batch 64 · dropout · gradient clipping (GRU) · augmentation: mirror (swap left/right joints), jitter, 0.8–1.2× time-stretch · keep the epoch with the best validation F1 · split 18 / 4 / 4 people · 3 seeds",
    { x: 0.4, y: 3.24, w: 9.2, h: 0.32, fontSize: 7.5, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Training line" });

  // bottom row: 3 views | F1 bars | cross-view card
  const y2 = 3.65;
  const th1 = tiles(s, "View", 0.4, y2, 2.5, ["view_front.jpg", "view_side.jpg", "view_diagonal.jpg"], ["front", "side", "diagonal"], C.accent5);
  s.addText("One person, three phone cameras, our skeleton overlay", { x: 0.4, y: y2 + th1 + 0.2, w: 2.5, h: 0.2, fontSize: 7.5, italic: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "Views caption" });
  barsV(s, "F1 chart", 3.15, y2 - 0.05, 3.3, 1.62, "Test macro-F1 on 4 unseen people (mean of 3 seeds)",
    ["CNN", "GRU", "Transformer", "MLP", "Log. reg."], [0.941, 0.938, 0.935, 0.917, 0.877],
    [C.accent1, C.accent1, C.accent1, C.accent1, C.accent3]);
  card(s, "Cross-view card", 6.7, y2, 2.9, 1.0, "0.52", "F1 on the side view when it is left out of training, vs 0.90 when included: the camera matters more than the architecture.", C.accent1);
  s.addText("Most mistakes left: tricep extension ↔ shoulder press (7 of the GRU's 10 wrong test videos).",
    { x: 6.7, y: y2 + 1.07, w: 2.9, h: 0.45, fontSize: 8, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Takeaway" });
  credit(s, "Data: Mendeley multi-view fitness videos (CC BY 4.0)", C.accent3);

  s.addNotes("My project answers two questions from ordinary video. Which exercise is someone doing, and are they doing it right? " +
    "Every frame goes through MediaPipe, a pretrained pose model that I keep frozen. It gives back 33 body joints, and everything after that is mine. I center the joints on the hips and divide by torso length, so it doesn't matter where you stand or how far you are from the camera. Then I cut each video into 4-second windows, 60 frames by 99 numbers. " +
    "For data, I used the Mendeley dataset: 975 phone videos of 26 people doing 7 exercises, filmed from the front, side, and diagonal. I trained four deep models on it, a temporal CNN, a GRU, a transformer, and an MLP. I split by person, so the test people were never seen in training. " +
    "All four score between 0.92 and 0.94 macro-F1, above the 0.88 logistic-regression baseline. They are that close, so the architecture isn't what matters most. The camera is. Leave the side view out of training, and accuracy on it drops from 0.90 to 0.52. The main mistake left is tricep extension versus shoulder press, which accounts for 7 of the GRU's 10 wrong test videos.");
}

// ---------- slide 2: form check ----------
function slide2() {
  pres.addSection({ title: "Form check" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Form check" });
  s.addText("Form check", { placeholder: "title" });
  s.addText("Classical ML, one yes/no detector per named fault: squat 5 of 5 pass, push-up 3 of 6 (official test)", { placeholder: "body" });

  node(s, "Clip", CX[0], TOP, "home", C.text2, "Home video clip", "Qualcomm QEVD: 5,599 push-up and squat clips, ~5 s, front camera, tagged with what went wrong");
  node(s, "Pose", CX[1], TOP, "pose", C.accent5, "MediaPipe Pose", "same frozen model: 33 joints per frame at 15 fps");
  node(s, "Features", CX[2], TOP, "ruler", C.text2, "86 features", "angle statistics (elbow, shoulder, hip, knee, body line) + measures: hands ÷ shoulders, feet ÷ hips, hip drop, sway");
  node(s, "People", CX[3], TOP, "users", C.text2, "Split by person", "no person IDs: 944 groups by room background; 5-fold GroupKFold");
  for (let i = 0; i < 3; i++) hline(s, `Arrow ${i + 1}`, CX[i] + CIRCLE / 2 + 0.04, CX[i + 1] - CIRCLE / 2 - 0.04, MID, C.accent3);

  const bx = 4.9, bw = 3.62, by = 1.2, bh = 1.98;
  container(s, "Ours", bx, by, bw, bh, C.accent2, "tree", "Trained by us in scikit-learn · 1 clip = 1 row of 86");
  hline(s, "Arrow 4", CX[3] + CIRCLE / 2 + 0.04, bx, MID, C.accent3);
  const models = [
    ["Logistic regression", "linear, scaled features"], ["k-nearest neighbors", "k = 15, scaled features"],
    ["SVM (RBF kernel)", "scaled features"], ["Decision tree", "depth ≤ 4"],
    ["Random forest", "300 trees · won 7 of 11"], ["Gradient boosting", "boosted trees"],
  ];
  const cw = 1.68, ch = 0.36, cgx = 0.08, cgy = 0.05, cx0 = bx + 0.1, cy0 = by + 0.38;
  models.forEach(([t, d], i) => chip(s, `Model ${i + 1}`, cx0 + (i % 2) * (cw + cgx), cy0 + Math.floor(i / 2) * (ch + cgy), cw, ch, t, d));
  s.addText("class weight = balanced (faults are rare) · pick the best model per fault by group cross-validation on train · then the official test, once",
    { x: bx + 0.1, y: cy0 + 3 * (ch + cgy) + 0.01, w: bw - 0.2, h: 0.3, fontSize: 7, italic: true, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "Selection line" });
  const outX = 9.15;
  hline(s, "Arrow out", bx + bw, outX - CIRCLE / 2 - 0.03, MID, C.accent2);
  node(s, "Output", outX, TOP, "check", C.accent2, "11 detectors", "one yes / no per fault; passes at test macro-F1 ≥ 0.70 (fixed in advance)", 0.8);

  s.addText("A tag counts as a fault only if the dataset's own description calls it wrong (\"too wide\"). Why not deep learning here: Mendeley's single good/bad label stayed near chance with every model, deep or classical.",
    { x: 0.4, y: 3.24, w: 9.2, h: 0.32, fontSize: 7.5, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Label line" });

  const y2 = 3.65;
  const th2 = tiles(s, "Squat", 0.4, y2, 2.5, ["qevd_correct.jpg", "qevd_feet_too_narrow.jpg", "qevd_feet_too_wide.jpg"],
    ["correct 1.7×", "narrow 0.38×", "wide 3.0×"], C.accent5);
  s.addText("Feet width ÷ hip width, one of the 86 features", { x: 0.4, y: y2 + th2 + 0.2, w: 2.5, h: 0.2, fontSize: 7.5, italic: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "Squat caption" });
  barsH(s, "Fault chart", 3.05, y2 - 0.08, 3.55, 1.66, "Test macro-F1 per fault", [
    ["Squat: feet too narrow", 0.904], ["Squat: too deep", 0.831], ["Squat: back not straight", 0.803],
    ["Squat: too shallow", 0.729], ["Squat: feet too wide", 0.704],
    ["Push-up: side to side", 0.956], ["Push-up: hands too narrow", 0.914], ["Push-up: hands too wide", 0.798],
    ["Push-up: too shallow", 0.686], ["Push-up: hips", 0.674], ["Push-up: too deep", 0.658],
  ], 0.70, C.accent2, C.accent3);
  card(s, "Bad-label card", 6.85, y2, 2.75, 1.0, "0.57", "push-up \"any fault\" as one lumped label fails, like Mendeley's good/bad (0.62). Named faults work.", C.accent1);
  s.addText("A front camera sees width and sway, not push-up depth or hip sag.",
    { x: 6.85, y: y2 + 1.07, w: 2.75, h: 0.4, fontSize: 8, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Takeaway" });
  credit(s, "Data: Qualcomm QEVD-FIT-300K (NeurIPS 2024)", C.accent3);

  s.addNotes("The second question is form, for squats and push-ups. " +
    "Mendeley only labels a video good or bad, never what was wrong, and every model I tried stayed near chance. So I switched to Qualcomm's QEVD dataset: 5,599 home videos where each clip names the fault, like too shallow or feet too wide. " +
    "From the same skeleton, I compute 86 features. For example, feet width over hip width is about 1.7 for a correct squat, 0.4 for too narrow, and 3 for too wide. I train one yes/no detector per fault, using classical models. The dataset has no person IDs, so I grouped clips by the room in the background, which keeps each person on one side of the split. " +
    "On the official test set, all 5 squat faults pass my 0.70 bar, and 3 of the 6 push-up faults do. Push-up depth and hip sag fail, because a front camera looks straight down the body. And a single lumped bad form label scores only 0.57, so the labels have to name the fault.");
}

// ---------- slide 3: live demo ----------
function slide3() {
  pres.addSection({ title: "Demo" });
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Demo" });
  s.addText("Live demo", { placeholder: "title" });
  s.addText("Webcam → skeleton → exercise name and form cues, in real time on a laptop", { placeholder: "body" });

  // the recorded live demo (presentation/demo.mp4: demo/form_demo.py --webcam, screen-recorded, sped up ~3x, no audio)
  const vw = 6.3, vh = vw * 9 / 16, vx = 0.4, vy = 1.32;
  const cover = "data:image/png;base64," + fs.readFileSync(path.join(IMG, "demo_cover.png")).toString("base64");
  s.addMedia({ type: "video", path: path.join(__dirname, "demo.mp4"), cover, x: vx, y: vy, w: vw, h: vh, objectName: "Demo video" });
  s.addText("Recorded live on a laptop webcam, sped up about 3x", { x: vx, y: vy + vh + 0.06, w: vw, h: 0.25, fontSize: 9, color: C.accent6, margin: 0, align: "center", isTextBox: true, objectName: "Video caption" });

  // pipeline, stacked on the right
  const px = 7.0, bw = 2.6, bh = 0.98, gap = 0.22;
  const steps = [["MediaPipe", "33 joints per webcam frame; body not fully visible → \"step back\""],
                 ["Exercise (deep learning)", "last 4 s → GRU → which of 7 exercises, every 0.5 s"],
                 ["Form (classical ML)", "squat or push-up only: last 5 s → 86 features → the 8 detectors that passed test, every 1 s"]];
  steps.forEach(([head, body], i) => {
    const y = vy + i * (bh + gap);
    box(s, `Step ${i + 1}`, px, y, bw, bh, head, body, "dark");
    if (i < 2) s.addShape(pres.ShapeType.downArrow, { x: px + bw / 2 - 0.1, y: y + bh + 0.025, w: 0.2, h: 0.17, fill: { color: C.accent3 }, line: { type: "none" }, objectName: `Arrow ${i + 1}` });
  });
  s.addText("\"No fault detected\" is not \"perfect form\": only faults that passed the test are checked.",
    { x: px, y: vy + 3 * bh + 2 * gap + 0.12, w: bw, h: 0.45, fontSize: 9, italic: true, color: C.accent6, margin: 0, valign: "top", isTextBox: true, objectName: "Live line" });

  s.addNotes("Here are both running live. The deep model picks the exercise, and the form detectors follow it. The video is sped up about three times. " +
    "[0:00-0:20, arm exercises] The GRU reads the last 4 seconds and names the exercise: bicep curl, side bend, bent-over row, shoulder press. Since it looks back 4 seconds, the label trails a little behind. " +
    "[0:20-0:30, squats] Squats. It switches to the squat detectors on its own. Good reps: no fault. Too deep. Feet together: feet too narrow. " +
    "[0:30-0:41, push-ups] Push-ups, with no key pressed. Moving side to side, hands too wide. Normal hands: no fault. Hands too narrow. Thanks, that's the project.");
}

(async () => {
  await renderIcons();
  slide1();
  slide2();
  slide3();
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
})();
