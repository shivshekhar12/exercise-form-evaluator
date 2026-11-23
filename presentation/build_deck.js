// Builds presentation/project_numbers.pptx: 3 slides (~1 minute each): exercise recognition, form check, live demo.
// Images: python presentation/make_images.py -> presentation/images/ (run first).
// Every number comes from a committed results file or command:
//   slide 1: results/test_cnn/summary.csv (CNN), results/test/ (M11: GRU, transformer, MLP, cross-view 0.52 / 0.90),
//            results/baselines_test.csv (logistic regression 0.877); parameter counts = src.models.count_parameters,
//            printed by python -m src.train at the start of every run (CNN 115,015, GRU 187,911, transformer 73,799, MLP 42,887)
//   slide 2: results/qevd_form/{push_up,squat}_test.csv; 0.62 = results/classical_form/push_up_summary.csv;
//            944 groups / 0.0% = python -m src.qevd_people; feet widths = presentation/images/captions.json
//   slide 3: 52/52 + fps = python demo/exercise_demo.py --no-display --video ".../subject_005_squat_good_diagonal.mp4"
//            (54-56 fps across runs); 93-100% = python demo/form_demo.py --qevd-check 40;
//            14/28 = python demo/form_demo.py --no-display --exercise squat --video ".../subject_003_squat_bad_front.mp4"
// Needs Node + pptxgenjs 3.12 (npm install pptxgenjs@3.12.0) and APPLY_THEME = path to the pptx skill's apply_theme.js.
// Run: APPLY_THEME=/path/to/apply_theme.js node presentation/build_deck.js presentation/project_numbers.pptx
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
const FOOTER = "CS 462 · Exercise recognition + form check";
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", ...titleBox, fontSize: 28, bold: true, color: C.text1, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", ...msgBox, fontSize: 14, color: C.accent5, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: FOOTER, options: { x: 0.4, y: 5.3, w: 4, h: 0.2, fontSize: 9, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.2, y: 5.3, w: 0.4, h: 0.2, fontSize: 9, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", ...titleBox, fontSize: 28, bold: true, color: C.background1, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", ...msgBox, fontSize: 14, color: C.accent6, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: FOOTER, options: { x: 0.4, y: 5.3, w: 4, h: 0.2, fontSize: 9, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.2, y: 5.3, w: 0.4, h: 0.2, fontSize: 9, color: C.accent3, align: "right" },
});

const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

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

function arrow(slide, name, x, yMid, color) {
  slide.addShape(pres.ShapeType.rightArrow, { x, y: yMid - 0.1, w: 0.17, h: 0.2, fill: { color }, line: { type: "none" }, objectName: name });
}

function stat(slide, name, x, y, w, big, label, bigColor, labelColor, bigSize = 24) {
  slide.addText(big, { x, y, w, h: 0.42, fontSize: bigSize, bold: true, fontFace: THEME.headFontFace, color: bigColor, margin: 0, isTextBox: true, objectName: name + " number" });
  slide.addText(label, { x, y: y + 0.42, w, h: 0.45, fontSize: 9.5, color: labelColor, margin: 0, valign: "top", isTextBox: true, objectName: name + " label" });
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

const ROW1 = 1.32, ROW1_H = 1.2, ROW1_MID = ROW1 + ROW1_H / 2;

// ---------- slide 1: exercise recognition ----------
pres.addSection({ title: "Exercise recognition" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Exercise recognition" });
  s.addText("Exercise recognition", { placeholder: "title" });
  s.addText("Deep learning on pose keypoints: 4 models score about 0.94 on 4 people they never saw", { placeholder: "body" });

  // architecture: video -> MediaPipe -> window -> our models -> 7 classes
  box(s, "Input", 0.4, ROW1, 1.5, ROW1_H, "Phone video", "Mendeley: 975 videos, 26 people, 7 exercises, 3 camera views, 15 fps");
  arrow(s, "Arrow 1", 1.95, ROW1_MID, C.accent3);
  box(s, "Pose", 2.17, ROW1, 1.5, ROW1_H, "MediaPipe Pose", "pretrained, frozen (not ours): 33 joints × (x, y, z) per frame");
  arrow(s, "Arrow 2", 3.72, ROW1_MID, C.accent3);
  box(s, "Window", 3.94, ROW1, 1.5, ROW1_H, "Normalize + window", "center on hips, ÷ torso length; 4 s = 60 frames\n→ tensor (60, 99)");
  arrow(s, "Arrow 3", 5.49, ROW1_MID, C.accent3);
  box(s, "Models", 5.71, ROW1, 2.92, ROW1_H, "4 sequence models (trained by us)", "", "ours");
  s.addText([
    { text: "Temporal CNN", options: { bold: true } }, { text: "  Conv1d k=5, 2 residual blocks · 115k", options: { breakLine: true } },
    { text: "GRU", options: { bold: true } }, { text: "  2 layers × 128, last hidden state · 188k", options: { breakLine: true } },
    { text: "Transformer", options: { bold: true } }, { text: "  d=64, 4 heads, 2 layers + pos. enc. · 74k", options: { breakLine: true } },
    { text: "MLP", options: { bold: true } }, { text: "  mean + max over time, no order · 43k" },
  ], { x: 5.79, y: ROW1 + 0.36, w: 2.78, h: 0.8, fontSize: 8.5, color: C.text2, margin: 0, valign: "top", paraSpaceAfter: 2, isTextBox: true, objectName: "Model list" });
  arrow(s, "Arrow 4", 8.68, ROW1_MID, C.accent1);
  box(s, "Output", 8.9, ROW1, 0.7, ROW1_H, "7", "exercise logits → softmax");
  s.addText("Training: cross-entropy · Adam + cosine schedule · dropout, weight decay · augmentation: mirror (swap left/right), jitter, time-stretch · 3 seeds · split 18 / 4 / 4 people",
    { x: 0.4, y: ROW1 + ROW1_H + 0.06, w: 9.2, h: 0.22, fontSize: 9, italic: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "Training line" });

  // bottom row: 3 views | chart | cross-view card
  const y2 = 2.92;
  const th1 = tiles(s, "View", 0.4, y2, 3.3, ["view_front.jpg", "view_side.jpg", "view_diagonal.jpg"],
    ["front", "side", "diagonal"], C.accent5);
  s.addText("One person, three phone cameras, with our skeleton overlay.", { x: 0.4, y: y2 + th1 + 0.3, w: 3.3, h: 0.25, fontSize: 8.5, italic: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "Views caption" });

  s.addChart(pres.ChartType.bar, [{
    name: "Test macro-F1",
    labels: ["CNN", "GRU", "Transformer", "MLP", "Log. reg."],
    values: [0.941, 0.938, 0.935, 0.917, 0.877],
  }], {
    x: 3.82, y: y2 - 0.08, w: 3.18, h: 2.35, objectName: "Exercise model chart",
    barDir: "col", barGapWidthPct: 55,
    chartColors: [HEX.accent1, HEX.accent1, HEX.accent1, HEX.accent1, HEX.accent3],
    showTitle: true, title: "Test macro-F1, 4 unseen people (mean of 3 seeds)", titleFontSize: 10, titleColor: HEX.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 9, dataLabelColor: HEX.dk1,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
    valAxisLabelColor: HEX.accent5, catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 9, valAxisLabelFontSize: 8,
    valGridLine: { color: HEX.accent6, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, ...chartText,
  });

  s.addShape(pres.ShapeType.roundRect, { x: 7.1, y: y2, w: 2.5, h: 1.55, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.06, objectName: "Cross-view card" });
  s.addText("0.52", { x: 7.25, y: y2 + 0.08, w: 2.2, h: 0.5, fontSize: 28, bold: true, fontFace: THEME.headFontFace, color: C.accent1, margin: 0, isTextBox: true, objectName: "Cross-view number" });
  s.addText("F1 on the side view when it was left out of training vs 0.90 when it was included. Leaving out front or diagonal costs only about 11 points.",
    { x: 7.25, y: y2 + 0.6, w: 2.2, h: 0.9, fontSize: 9.5, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "Cross-view label" });
  s.addText("The 4 models tie within noise (all beat the 0.877 baseline): the camera view matters more than the architecture.",
    { x: 7.1, y: y2 + 1.65, w: 2.5, h: 0.65, fontSize: 9.5, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Takeaway" });
  credit(s, "Data: Mendeley multi-view fitness videos (CC BY 4.0)", C.accent3);

  s.addNotes("First, which exercise is the person doing. Input is ordinary phone video from the Mendeley dataset: 975 videos, 26 people, 7 exercises, filmed from the front, side and diagonal. " +
    "MediaPipe, a pretrained pose model we keep frozen, turns every frame into 33 joints. We center them on the hips, divide by torso length so distance to the camera doesn't matter, and cut 4-second windows: a 60 by 99 tensor. " +
    "On that we trained four sequence models: a temporal CNN, a GRU, a transformer, and an MLP that ignores frame order, with cross-entropy and Adam, split by person so the 4 test people were never seen. " +
    "All four land at 0.92 to 0.94 macro-F1, above the 0.88 logistic-regression baseline, and within seed noise of each other. " +
    "The bigger effect is the camera: leave the side view out of training and it drops to 0.52.");
}

// ---------- slide 2: form check ----------
pres.addSection({ title: "Form check" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Form check" });
  s.addText("Form check", { placeholder: "title" });
  s.addText("Classical ML, one yes/no detector per named fault: squat 5 of 5 pass, push-up 3 of 6 (official test)", { placeholder: "body" });

  box(s, "Clip", 0.4, ROW1, 1.5, ROW1_H, "Home video clip", "Qualcomm QEVD: 5,599 push-up and squat clips, ~5 s, front view, tagged e.g. \"too shallow\"");
  arrow(s, "Arrow 1", 1.95, ROW1_MID, C.accent3);
  box(s, "Features", 2.17, ROW1, 1.75, ROW1_H, "86 features", "from MediaPipe joints: joint-angle statistics + measures: hands ÷ shoulder width, feet ÷ hip width, hip drop, sway");
  arrow(s, "Arrow 2", 3.97, ROW1_MID, C.accent3);
  box(s, "People", 4.19, ROW1, 1.5, ROW1_H, "Split by person", "no person IDs: 944 groups by room background; 0.0% of look-alike clips cross train/test");
  arrow(s, "Arrow 3", 5.74, ROW1_MID, C.accent3);
  box(s, "Classical", 5.96, ROW1, 2.17, ROW1_H, "6 classical models (ours)", "logistic regression, kNN, SVM (RBF), decision tree, random forest, gradient boosting; best per fault by 5-fold group CV, then test once", "ours");
  arrow(s, "Arrow 4", 8.18, ROW1_MID, C.accent1);
  box(s, "Faults", 8.4, ROW1, 1.2, ROW1_H, "11 faults", "yes / no each; bar fixed in advance: macro-F1 ≥ 0.70");
  s.addText("A tag is a fault only if the dataset's own description calls it wrong (\"too wide\"). Not deep learning: Mendeley's one good/bad label stayed near chance with every model.",
    { x: 0.4, y: ROW1 + ROW1_H + 0.06, w: 9.2, h: 0.22, fontSize: 9, italic: true, color: C.accent5, margin: 0, isTextBox: true, objectName: "Label line" });

  const y2 = 2.92;
  const th2 = tiles(s, "Squat", 0.4, y2, 3.3, ["qevd_correct.jpg", "qevd_feet_too_narrow.jpg", "qevd_feet_too_wide.jpg"],
    ["correct: 1.7×", "too narrow: 0.38×", "too wide: 3.0×"], C.accent5);
  s.addText("Feet width ÷ hip width, one of the 86 features (test clips the detectors got right).", { x: 0.4, y: y2 + th2 + 0.3, w: 3.3, h: 0.4, fontSize: 8.5, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Squat caption" });

  const det = [
    ["Squat: feet too narrow", 0.904], ["Squat: too deep", 0.831], ["Squat: back not straight", 0.803],
    ["Squat: too shallow", 0.729], ["Squat: feet too wide", 0.704],
    ["Push-up: side to side", 0.956], ["Push-up: hands too narrow", 0.914], ["Push-up: hands too wide", 0.798],
    ["Push-up: too shallow", 0.686], ["Push-up: hips", 0.674], ["Push-up: too deep", 0.658],
  ].reverse(); // horizontal bar charts draw the first category at the bottom
  s.addChart(pres.ChartType.bar, [{ name: "Test macro-F1", labels: det.map(d => d[0]), values: det.map(d => d[1]) }], {
    x: 3.78, y: y2 - 0.1, w: 3.4, h: 2.42, objectName: "Fault detector chart",
    barDir: "bar", barGapWidthPct: 35,
    chartColors: det.map(d => (d[1] >= 0.70 ? HEX.accent2 : HEX.accent3)),
    showTitle: true, title: "Test macro-F1 per fault (teal = passes 0.70)", titleFontSize: 10, titleColor: HEX.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 8, dataLabelColor: HEX.dk1,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.5, valAxisLabelFormatCode: "0.0",
    valAxisLabelColor: HEX.accent5, catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 8, valAxisLabelFontSize: 8,
    valGridLine: { color: HEX.accent6, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, ...chartText,
  });

  s.addShape(pres.ShapeType.roundRect, { x: 7.25, y: y2, w: 2.35, h: 1.4, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.06, objectName: "Bad-label card" });
  s.addText("0.57", { x: 7.4, y: y2 + 0.08, w: 2.05, h: 0.5, fontSize: 28, bold: true, fontFace: THEME.headFontFace, color: C.accent1, margin: 0, isTextBox: true, objectName: "Bad-label number" });
  s.addText("push-up \"any fault\" as one lumped label: fails, like Mendeley's good/bad (0.62). Named faults work.",
    { x: 7.4, y: y2 + 0.6, w: 2.05, h: 0.75, fontSize: 9.5, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "Bad-label text" });
  s.addText("A front camera sees width and sway, not push-up depth or hip sag.",
    { x: 7.25, y: y2 + 1.5, w: 2.35, h: 0.55, fontSize: 9.5, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Takeaway" });
  credit(s, "Data: Qualcomm QEVD-FIT-300K (NeurIPS 2024)", C.accent3);

  s.addNotes("Second, is the form right, for push-ups and squats. Mendeley's good/bad label never says what was wrong, and every model, deep or classical, stayed near chance on it. " +
    "So we used Qualcomm's QEVD dataset: 5,599 short home videos where each clip is tagged with what the person did, like 'too shallow' or 'hands very wide'. We count a tag as a fault only if the dataset's own description calls it wrong. " +
    "From the same MediaPipe joints we compute 86 hand-made features, for example feet width divided by hip width, and train one yes/no detector per fault with six classical models. There are no person IDs, so we grouped clips by the room in the background to keep people apart. " +
    "On the official test split, all 5 squat faults pass our 0.70 bar, and 3 of 6 push-up faults do. Depth and hip sag fail, because a front camera looks along the body. A single lumped 'bad' label fails again at 0.57.");
}

// ---------- slide 3: live demo ----------
pres.addSection({ title: "Demo" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Demo" });
  s.addText("Live demo", { placeholder: "title" });
  s.addText("Webcam → skeleton → exercise name and form cues, in real time on a laptop", { placeholder: "body" });

  // two real screenshots, portrait (506 x 900)
  const sh = 3.62, sw = sh * 506 / 900, sy = 1.32;
  [["demo_exercise.jpg", "exercise_demo.py: GRU says \"squat 100%\""], ["demo_form.jpg", "form_demo.py: \"Too shallow\" cue"]].forEach(([f, cap], i) => {
    const x = 0.4 + i * (sw + 0.15);
    s.addImage({ path: path.join(IMG, f), x, y: sy, w: sw, h: sh, altText: cap, objectName: `Screenshot ${i + 1}` });
    s.addText(cap, { x, y: sy + sh + 0.04, w: sw, h: 0.25, fontSize: 8.5, color: C.accent6, margin: 0, align: "center", isTextBox: true, objectName: `Screenshot caption ${i + 1}` });
  });

  // pipeline on the right
  const px = 4.65, bw = 1.5, gap = 0.2, py = 1.32, ph = 1.12;
  box(s, "Step 1", px, py, bw, ph, "MediaPipe", "33 joints per webcam frame; body not fully visible → \"step back\"", "dark");
  arrow(s, "Arrow 1", px + bw + 0.015, py + ph / 2, C.accent3);
  box(s, "Step 2", px + bw + gap, py, bw, ph, "Exercise", "last 4 s → GRU → which of 7 exercises, every 0.5 s", "dark");
  arrow(s, "Arrow 2", px + 2 * bw + gap + 0.015, py + ph / 2, C.accent3);
  box(s, "Step 3", px + 2 * (bw + gap), py, bw, ph, "Form", "last 5 s → 86 features → the 8 detectors that passed test, every 1 s", "dark");

  const gx = [px, px + 2.5], gy = [2.72, 3.72];
  stat(s, "FPS", gx[0], gy[0], 2.3, "55 fps", "exercise demo on an M2 Max laptop (54–56 across runs)", C.accent4, C.accent6);
  stat(s, "Windows", gx[1], gy[0], 2.3, "52 / 52", "4-second windows called \"squat\" on a squat video", C.accent4, C.accent6);
  stat(s, "Agreement", gx[0], gy[1], 2.3, "93–100%", "live code gives the offline answer (40 test clips per fault)", C.accent4, C.accent6);
  stat(s, "Shallow", gx[1], gy[1], 2.3, "14 / 28", "checks say \"too shallow\" on a 'bad' Mendeley squat that was shallow", C.accent4, C.accent6);

  s.addText("Now live: s = squat, p = push-up. \"No fault detected\" is not \"perfect form\": only faults that passed the test are checked.",
    { x: px, y: 4.72, w: 4.95, h: 0.45, fontSize: 10, italic: true, color: C.accent6, margin: 0, valign: "top", isTextBox: true, objectName: "Live line" });

  s.addNotes("Finally, both models run live on a laptop webcam. MediaPipe gives the skeleton every frame; if the whole body isn't visible it says step back instead of guessing. " +
    "Every half second the GRU looks at the last 4 seconds and names the exercise. That runs at about 55 frames per second and called all 52 windows of a held-out squat video 'squat'. " +
    "Every second the form check takes the last 5 seconds, computes the same 86 features as training, and runs only the detectors that passed on test. The live code gives the same answer as the offline pipeline on 93 to 100 percent of test clips. " +
    "On a Mendeley squat labelled bad that we saw was too shallow, it says 'too shallow' in 14 of 28 checks. " +
    "Now the live demo: squats first, then push-ups.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
})();
