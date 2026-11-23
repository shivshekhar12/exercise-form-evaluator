// Builds presentation/project_numbers.pptx (3 slides: exercise recognition, form check, demo).
// Every number is copied from a committed results file:
//   slide 1: results/test_cnn/summary.csv, results/test/ (M11), results/baselines_test.csv
//   slide 2: results/qevd_form/{push_up,squat}_test.csv; 0.62 = results/classical_form/push_up_summary.csv (logistic regression)
//   slide 3: fps + 52/52 = python demo/exercise_demo.py --no-display --video "data/raw/Dataset Exercise Quality-wise/squat/good/diagonal/subject_005_squat_good_diagonal.mp4"
//            (speed varies per run: 54.2 and 55.5 fps seen); 28/31 = EC3D logreg on held-out Vidit (plan.md M16a, python -m src.ec3d)
// Needs Node + pptxgenjs 3.12 (npm install pptxgenjs@3.12.0) and APPLY_THEME = path to the pptx skill's apply_theme.js.
// Run: APPLY_THEME=/path/to/apply_theme.js node presentation/build_deck.js presentation/project_numbers.pptx
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME);

const OUT = process.argv[2] || "project_numbers.pptx";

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
pres.title = "Exercise form evaluator: the numbers";
const C = pres.SchemeColor;

// ---------- layouts ----------
const titleBox = { x: 0.5, y: 0.3, w: 9.0, h: 0.6 };
const msgBox = { x: 0.5, y: 0.88, w: 9.0, h: 0.45 };
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", ...titleBox, fontSize: 32, bold: true, color: C.text1, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", ...msgBox, fontSize: 16, color: C.accent5, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "CS 462 · Exercise recognition + form evaluator", options: { x: 0.5, y: 5.22, w: 6, h: 0.25, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.22, w: 0.4, h: 0.25, fontSize: 10, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", ...titleBox, fontSize: 32, bold: true, color: C.background1, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", ...msgBox, fontSize: 16, color: C.accent6, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "CS 462 · Exercise recognition + form evaluator", options: { x: 0.5, y: 5.22, w: 6, h: 0.25, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.22, w: 0.4, h: 0.25, fontSize: 10, color: C.accent3, align: "right" },
});

const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

function stat(slide, name, x, y, w, big, label, bigColor, labelColor, bigSize = 30) {
  slide.addText(big, { x, y, w, h: 0.55, fontSize: bigSize, bold: true, fontFace: THEME.headFontFace, color: bigColor, margin: 0, isTextBox: true, objectName: name + " number" });
  slide.addText(label, { x, y: y + 0.55, w, h: 0.5, fontSize: 11, color: labelColor, margin: 0, valign: "top", isTextBox: true, objectName: name + " label" });
}

// ---------- slide 1: exercise recognition ----------
pres.addSection({ title: "Exercise recognition" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Exercise recognition" });
  s.addText("Exercise recognition", { placeholder: "title" });
  s.addText("Deep learning on pose keypoints: 4 models score about 0.94 on people they never saw", { placeholder: "body" });

  s.addChart(pres.ChartType.bar, [{
    name: "Test macro-F1",
    labels: ["Temporal CNN", "GRU", "Transformer", "MLP", "Logistic reg. (baseline)"],
    values: [0.941, 0.938, 0.935, 0.917, 0.877],
  }], {
    x: 0.4, y: 1.45, w: 5.4, h: 3.65, objectName: "Exercise model chart",
    barDir: "col", barGapWidthPct: 60,
    chartColors: [HEX.accent1, HEX.accent1, HEX.accent1, HEX.accent1, HEX.accent3],
    showTitle: true, title: "Test macro-F1, 7 exercises, 4 unseen people (mean of 3 seeds)", titleFontSize: 12, titleColor: HEX.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 11, dataLabelColor: HEX.dk1,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
    valAxisLabelColor: HEX.accent5, catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 10, valAxisLabelFontSize: 10,
    valGridLine: { color: HEX.accent6, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, ...chartText,
  });

  // dataset stats, three across
  stat(s, "Exercises", 6.15, 1.5, 1.05, "7", "exercises", C.text1, C.accent5);
  stat(s, "Videos", 7.25, 1.5, 1.1, "975", "videos", C.text1, C.accent5);
  stat(s, "People", 8.4, 1.5, 1.1, "26", "people, split by person", C.text1, C.accent5);

  // cross-view card
  s.addShape(pres.ShapeType.roundRect, { x: 6.1, y: 2.75, w: 3.4, h: 1.55, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.08, objectName: "Cross-view card" });
  s.addText("0.52", { x: 6.3, y: 2.85, w: 3.0, h: 0.6, fontSize: 32, bold: true, fontFace: THEME.headFontFace, color: C.accent1, margin: 0, isTextBox: true, objectName: "Cross-view number" });
  s.addText("F1 on a camera angle it never trained on (side view). Front 0.85, diagonal 0.82.", { x: 6.3, y: 3.45, w: 3.0, h: 0.75, fontSize: 12, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "Cross-view label" });

  s.addText("The 4 models tie within noise: the camera view matters more than the architecture.", { x: 6.1, y: 4.45, w: 3.4, h: 0.6, fontSize: 12, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Takeaway" });

  s.addNotes("Task: which of 7 exercises is the person doing, from MediaPipe pose keypoints (33 joints per frame, 4-second windows). " +
    "Data: Mendeley, 975 videos after removing duplicates, 26 people, split 18/4/4 by person so test people are never seen in training. " +
    "All four deep models (temporal CNN, GRU, transformer, MLP) land at 0.92-0.94 macro-F1 on the test people, above the logistic-regression baseline at 0.88. The gap between them is inside the seed noise, so we do not claim a winner. " +
    "The real limit is the camera: trained on front + diagonal and tested on the side view, F1 drops to 0.52.");
}

// ---------- slide 2: form check ----------
pres.addSection({ title: "Form check" });
{
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Form check" });
  s.addText("Form check", { placeholder: "title" });
  s.addText("Classical ML on named faults: squat 5 of 5 pass, push-up 3 of 6 (official test, unseen people)", { placeholder: "body" });

  const det = [
    ["Squat: feet too narrow", 0.904], ["Squat: too deep", 0.831], ["Squat: back not straight", 0.803],
    ["Squat: too shallow", 0.729], ["Squat: feet too wide", 0.704],
    ["Push-up: side to side", 0.956], ["Push-up: hands too narrow", 0.914], ["Push-up: hands too wide", 0.798],
    ["Push-up: too shallow", 0.686], ["Push-up: hips", 0.674], ["Push-up: too deep", 0.658],
  ].reverse(); // horizontal bar charts draw the first category at the bottom
  s.addChart(pres.ChartType.bar, [{ name: "Test macro-F1", labels: det.map(d => d[0]), values: det.map(d => d[1]) }], {
    x: 0.4, y: 1.4, w: 5.6, h: 3.75, objectName: "Fault detector chart",
    barDir: "bar", barGapWidthPct: 45,
    chartColors: det.map(d => (d[1] >= 0.70 ? HEX.accent2 : HEX.accent3)),
    showTitle: true, title: "Test macro-F1 per fault detector (teal = passes the 0.70 bar)", titleFontSize: 12, titleColor: HEX.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10, dataLabelColor: HEX.dk1,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
    valAxisLabelColor: HEX.accent5, catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 10, valAxisLabelFontSize: 10,
    valGridLine: { color: HEX.accent6, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, ...chartText,
  });

  stat(s, "Clips", 6.3, 1.5, 3.2, "5,599 clips", "Qualcomm QEVD, home webcam-style video; 6 classical models (logistic regression to gradient boosting)", C.text1, C.accent5, 26);

  s.addShape(pres.ShapeType.roundRect, { x: 6.25, y: 2.75, w: 3.25, h: 1.35, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.08, objectName: "Bad-label card" });
  s.addText("0.57", { x: 6.45, y: 2.83, w: 2.9, h: 0.55, fontSize: 30, bold: true, fontFace: THEME.headFontFace, color: C.accent1, margin: 0, isTextBox: true, objectName: "Bad-label number" });
  s.addText("Push-up with one lumped \"bad\" label fails (Mendeley: 0.62). Named faults work.", { x: 6.45, y: 3.38, w: 2.9, h: 0.65, fontSize: 12, color: C.text2, margin: 0, valign: "top", isTextBox: true, objectName: "Bad-label text" });

  s.addText("A front camera sees width and sway, not push-up depth or hip sag.", { x: 6.3, y: 4.3, w: 3.2, h: 0.6, fontSize: 12, italic: true, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: "Takeaway" });

  s.addNotes("Form is judged with traditional machine learning: hand-made features from the keypoints (joint-angle statistics plus measures such as hand width / shoulder width, feet width, hip drop, torso lean, sideways sway) and one yes/no detector per named fault. " +
    "Data: Qualcomm QEVD-FIT-300K, 5,599 push-up and squat clips with tags such as 'too shallow' or 'hands too wide'. A tag counts as a fault only if the dataset's own description says it is wrong. " +
    "Models were chosen with 5-fold cross-validation grouped by recording setup, then scored once on Qualcomm's official test split, which we checked keeps people apart. " +
    "Squat: all 5 faults pass the pre-registered 0.70 bar. Push-up: width and sway pass; depth and hips do not, because the camera looks along the body. " +
    "One lumped 'bad' label fails for push-ups here (0.57) and on Mendeley (0.62): the label has to name the fault.");
}

// ---------- slide 3: demo ----------
pres.addSection({ title: "Demo" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Demo" });
  s.addText("Live demo", { placeholder: "title" });
  s.addText("Webcam to prediction in real time, on a laptop", { placeholder: "body" });

  const steps = [
    ["Webcam or video", "any camera, any room"],
    ["MediaPipe pose", "33 joints per frame (pretrained, frozen)"],
    ["Last 4 seconds", "60 frames, normalized like training"],
    ["Our models", "exercise + confidence; squat fault + feedback"],
  ];
  const bw = 1.95, gap = 0.4, y0 = 1.65;
  steps.forEach(([head, sub], i) => {
    const x = 0.5 + i * (bw + gap);
    s.addShape(pres.ShapeType.roundRect, { x, y: y0, w: bw, h: 1.15, fill: { color: i === 3 ? C.accent1 : C.text2 }, line: { type: "none" }, rectRadius: 0.1, objectName: `Step ${i + 1}` });
    s.addText(head, { x: x + 0.15, y: y0 + 0.12, w: bw - 0.3, h: 0.35, fontSize: 15, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: `Step ${i + 1} title` });
    s.addText(sub, { x: x + 0.15, y: y0 + 0.5, w: bw - 0.3, h: 0.55, fontSize: 11, color: i === 3 ? C.background1 : C.accent6, margin: 0, valign: "top", isTextBox: true, objectName: `Step ${i + 1} text` });
    if (i < steps.length - 1) {
      s.addShape(pres.ShapeType.rightArrow, { x: x + bw + 0.08, y: y0 + 0.43, w: gap - 0.16, h: 0.3, fill: { color: C.accent3 }, line: { type: "none" }, objectName: `Arrow ${i + 1}` });
    }
  });

  stat(s, "FPS", 0.5, 3.3, 2.7, "55 fps", "exercise demo speed (offline test, M2 Max laptop)", C.accent4, C.accent6);
  stat(s, "Windows", 3.6, 3.3, 2.7, "52 / 52", "4-second windows called \"squat\" on a squat video", C.accent4, C.accent6);
  stat(s, "Reps", 6.7, 3.3, 2.8, "28 / 31", "squat reps labeled right for a held-out EC3D person", C.accent4, C.accent6);

  s.addText("Next: live push-up and squat fault check with the Qualcomm detectors.", { x: 0.5, y: 4.6, w: 9.0, h: 0.35, fontSize: 12, italic: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "Next step" });

  s.addNotes("Two tools. demo/exercise_demo.py --webcam: skeleton overlay plus the predicted exercise and its confidence; a 'step back' message when the body is not fully visible, never a fake verdict. " +
    "demo/squat_demo.py --ec3d PERSON replays a person held out of training and gives the fault and a feedback sentence; logistic regression on 4 squat measures gets 28 of 31 reps right for that person. " +
    "Speed: 55 frames per second in an offline test on the laptop, faster than a webcam delivers. " +
    "Fallback: a pre-recorded video in case the webcam misbehaves. Next step: swap the live squat check for the Qualcomm-trained detectors and add push-ups.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote " + OUT);
})();
