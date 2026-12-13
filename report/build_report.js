// Builds the final report: node report/build_report.js  ->  report/final_report.docx
// Text markup inside strings: **bold**, *italic*, _{subscript}, ^{superscript}, `code`.
// Every number in this file is copied from README.md, plan.md or results/*.csv (see report/CLAUDE.md).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, PageBreak, Footer, PageNumber, LevelFormat,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const BODY_FONT = "Georgia";
const HEAD_FONT = "Arial";
const MONO = "Courier New";
const CONTENT_W = 9360; // 6.5 in in DXA (US Letter, 1 in margins)

// ------------------------------------------------------------------ text helpers
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\}|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("_{")) out.push(new TextRun({ text: t.slice(2, -1), subScript: true, ...base }));
    else if (t.startsWith("^{")) out.push(new TextRun({ text: t.slice(2, -1), superScript: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: MONO, size: 19, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({
  children: runs(text), spacing: { after: 160, line: 300 }, alignment: AlignmentType.JUSTIFIED, ...opts,
});
const H = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const BREAK = () => new Paragraph({ children: [new PageBreak()] });
const CODE = (text) => new Paragraph({
  children: [new TextRun({ text, font: MONO, size: 17 })],
  spacing: { after: 40 }, indent: { left: 360 },
});

let figN = 0, tabN = 0;
function FIG(file, widthIn, caption) {
  const full = path.join(ROOT, file);
  if (!fs.existsSync(full)) { console.warn("missing figure, skipped:", file); return []; }
  const buf = fs.readFileSync(full);
  const { w, h } = imageSize(buf);
  const wpx = widthIn * 96, hpx = Math.round(wpx * h / w);
  figN += 1;
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ data: buf, type: file.endsWith(".png") ? "png" : "jpg",
        transformation: { width: wpx, height: hpx } })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 240 },
      children: runs(`**Figure ${figN}.** ${caption}`, { size: 18, font: HEAD_FONT }),
    }),
  ];
}

function imageSize(buf) {
  if (buf[0] === 0x89) return { w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) }; // PNG
  let i = 2; // JPEG: walk the segments to the SOF marker
  while (i < buf.length) {
    const marker = buf[i + 1], len = buf.readUInt16BE(i + 2);
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker))
      return { h: buf.readUInt16BE(i + 5), w: buf.readUInt16BE(i + 7) };
    i += 2 + len;
  }
  throw new Error("unknown image size");
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "A0AEC0" };
const borders = { top: border, bottom: border, left: border, right: border };
function TAB(caption, header, rows, widths, boldRows = []) {
  tabN += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const nRows = rows.length + 1;
  let rowIdx = 0;
  const cell = (text, i, isHead, bold, keep) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: isHead ? { fill: "E2E8F0", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      keepNext: keep, keepLines: true,
      alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(String(text), { size: 18, font: HEAD_FONT, bold: isHead || bold }),
    })],
  });
  return [
    new Paragraph({
      spacing: { before: 200, after: 80 }, keepNext: true,
      children: runs(`**Table ${tabN}.** ${caption}`, { size: 18, font: HEAD_FONT }),
    }),
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [
        new TableRow({ tableHeader: true, cantSplit: true, children: header.map((t, i) => cell(t, i, true, false, true)) }),
        ...rows.map((r, ri) => new TableRow({ cantSplit: true,
          children: r.map((t, i) => cell(t, i, false, boldRows.includes(ri), ri < rows.length - 1)) })),
      ],
    }),
    new Paragraph({ spacing: { after: 160 }, children: [] }),
  ];
}

// ------------------------------------------------------------------ title page
const title = [
  new Paragraph({ spacing: { before: 2400, after: 240 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Recognizing Exercises and Checking Form from Pose Keypoints",
      font: HEAD_FONT, size: 44, bold: true })] }),
  new Paragraph({ spacing: { after: 720 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "How far a sequence model generalizes to unseen people and camera views, and why form labels matter more than form models",
      font: HEAD_FONT, size: 26, italics: true, color: "4A5568" })] }),
  ...["Shiv Shekhar", "CS 462 (01:198:462:02) Deep Learning, Rutgers University, Fall 2026",
    "Instructor: Prof. Chengzhi Mao", "Final Project Report, December 2026",
    "Code: github.com/shivshekhar12/exercise-form-evaluator"].map((t, i) =>
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 },
      children: [new TextRun({ text: t, font: HEAD_FONT, size: i === 0 ? 28 : 22, bold: i === 0 })] })),
  BREAK(),
];

// ------------------------------------------------------------------ body
const body = [];
const add = (...xs) => xs.flat().forEach((x) => body.push(x));

add(H("Abstract"),
  P("Between a trainer watching a lifter in an ancient Greek wrestling school and a phone propped against a water bottle in a living room lies the whole problem this project tries to close. I ask two questions. First, can a sequence model recognize which of seven exercises a person is doing from body keypoints alone, on people and camera angles it has never seen? Second, can the same keypoints tell whether the exercise is being done correctly? We extract 33 body landmarks per frame with a frozen MediaPipe pose estimator, normalize them, and train four classifiers, an MLP, a GRU, a transformer, and a temporal CNN, on 4 second windows cut from 975 deduplicated videos of 26 people, split strictly by person. On four held-out test people, evaluated exactly once, the networks reach 0.917 to 0.941 window macro-F1, against 0.877 for a logistic-regression baseline and 0.040 for the majority class. Recognition transfers across people but not across every camera angle: a GRU that never saw the side view scores 0.52 on it, down from 0.90. Form is a different story. The dataset's good/bad labels are undefined, and every model we tried, deep or classical, stays near chance on new people for every exercise but squat, which passes only narrowly, because \"bad\" turns out to mean a different mistake for each person. When the faults are named, as in the EC3D and Qualcomm QEVD-FIT-300K datasets, simple classifiers on interpretable measurements catch them on unseen people: all five squat faults and three of six push-up faults pass a bar fixed before testing. The limit on form checking in this project was never the model. It was the definition of the label."),
  BREAK());

add(H("Introduction"),
  P("The way people learn to exercise has barely changed in two and a half thousand years. A *paidotribes*, the trainer who coached athletes in the Greek palaestra, watched a body move and corrected it. A personal trainer in a modern gym does the same thing with a hand on the lower back and two words, \"go lower.\" The feedback is visual, immediate, and specific, and it is also expensive and scarce. Most people who exercise today do so alone, and the only thing watching them, increasingly, is a phone camera."),
  P("This project asks whether that camera can do part of the trainer's job. The question has two halves. The first half is recognition: given a few seconds of video, which exercise is the person doing? The second half is form: is the exercise being done correctly, and if not, what should change? Both halves have to work on **people the system has never seen**, from **camera angles it may not have been trained on**, because that is the only setting in which a real product would ever run. A model that recognizes the eighteen people in its training set and nobody else is a memorization exercise, not a tool."),
  P("Our approach turns video into a skeleton before any learning happens. A pretrained pose estimator, MediaPipe Pose, reads each frame and returns 33 body landmarks, meaning the 3D positions of joints such as shoulders, elbows, hips, knees, and ankles. We treat this estimator as a fixed feature extractor and do not train it. Our contribution starts after it: cleaning and normalizing the keypoints, cutting them into fixed-length windows, and comparing four sequence classifiers drawn from the course, an MLP (lecture 3), a GRU (lecture 6), a transformer encoder (lecture 7), and a temporal CNN with residual blocks (lectures 4 and 5). Every experiment splits the data by person, every network result is a mean over three seeds, and the test people were scored exactly once."),
  P("The project did not end where it started. The original plan made form the headline: one model, seven exercises, a good/bad verdict on every rep. Recognition worked almost immediately. Form did not, with any model, and the reason it failed turned into the most interesting finding of the semester. The dataset's \"bad\" label has no definition, and watching the videos side by side showed that each person's \"bad\" set contains a different mistake. Once the faults were named, using two other datasets that define them, simple classifiers detected them on new people. The report follows that path honestly, including the experiments that failed."),
  P("The project makes five contributions. First, it compares four architectures for exercise recognition under a strict person-wise split and a single test run, reaching 0.94 window macro-F1 and 0.95 video macro-F1 on four unseen people. Second, it measures cross-view generalization directly by holding out a camera view, and finds that the front and diagonal views transfer to each other while the side view does not. Third, it audits the dataset and removes 67 byte-identical duplicate videos filed under conflicting labels, including the same clip labeled both good and bad and two test subjects who shared files with training subjects. Fourth, it gives an evidence-backed account of why undefined form labels cannot be learned. Finally, it builds named-fault detectors on two datasets that work on unseen people, and wires the recognizer and the detectors together into a live webcam demo."),
  P("In this report, I describe the work in the order a reader needs it. The first part motivates the problem, places it among related work, and describes the three datasets. The second part explains the pipeline, the four models, and the training objective, with tensor shapes at every step. The third part lays out the experimental setup and the results for exercise recognition and camera views. The fourth part covers form, first the failure on undefined labels and then the success on named faults. The report closes with a failure analysis, the demo, the limitations, and the key findings."),
);

add(H("Why This Matters"),
  P("The most direct use of this work is access. A personal trainer costs money and time that most people do not have, while almost everyone carries a camera. Because the whole system runs on keypoints from a single ordinary camera, it needs no wearable sensors, no depth camera, and no special room. The models themselves are tiny, between 43,000 and 188,000 parameters, and the recognition demo runs at 54 to 56 frames per second on a laptop, which is faster than the 15 fps video it reads. A system of this size fits on a phone."),
  P("The keypoint design also matters for privacy. What the classifiers see is 99 numbers per frame, the normalized coordinates of a skeleton, not the face, the clothing, or the room. In a deployed product, the pose estimator can run on the device and nothing but posture ever needs to leave it. The same design keeps the models honest: a classifier that only sees joints cannot cheat by recognizing a gym's wallpaper or a person's shirt."),
  P("There are several concrete applications. First, automatic workout logging, where an app records which exercise was done and for how long without the user tapping anything. Second, home exercise programs, such as physical therapy routines prescribed after an injury, where a patient does the same movements alone for weeks and a recognizer could at least confirm that the prescribed exercise was performed. Third, coaching apps that give a short, specific cue (\"feet too wide,\" \"hands too narrow\") instead of a vague score. Fourth, gym equipment and smart mirrors, which already contain cameras and only lack a model that works on whoever walks up."),
  P("The cross-person and cross-view results are what make these applications plausible or not. A product meets new users and new camera placements every day. The finding that a model trained without side-view footage collapses on it tells a product team exactly which data to collect before launch, which is worth more than another point of accuracy on a familiar view."),
  P("The form results carry a lesson that reaches beyond fitness. A label such as \"bad form\" with no definition behind it cannot be learned, no matter how large the model, because it does not describe one thing. The same model class succeeded as soon as the label named one fault. For anyone collecting data for movement assessment, in sport, rehabilitation, or ergonomics, the practical advice is simple: name the faults when you label the data. That costs nothing at labeling time and decides whether the dataset is usable at all."),
  P("It is worth stating the boundary plainly. This is a course project, not a medical device. The detectors say when they see a named fault, and \"no fault detected\" is not the same as \"correct form.\" The demo is designed to say \"step back\" when the body is not fully visible, rather than give a verdict it cannot support."),
);

add(H("Related Work"),
  P("Exercise recognition from pose keypoints is an active but loosely evaluated area. Bang and Park [4] classify ten workouts from MediaPipe landmarks and joint angles with a 1D CNN whose predictions over many frames are combined by soft voting, trained mostly on avatar-rendered video, with no form labels and no subject-wise split. Riccio [5] uses a bidirectional LSTM on landmarks plus joint angles for four exercises and reports 0.88 accuracy on separately recorded gym video, without describing the split as subject-wise. Good-GYM [6], an open-source project, counts repetitions with one joint angle and two thresholds per exercise, after the user picks the exercise by hand, and has no form model at all."),
  P("Form assessment with defined faults is rarer. Zhao et al. [2] introduce EC3D, a 3D-pose dataset of squats, lunges, and planks with named mistakes performed on instruction, and train a graph network to classify the mistake and generate a corrected pose. It has four people, which makes it an excellent test of whether a model generalizes across people and a poor source of training data. Panchal et al. [3] release QEVD-FIT-300K, a large dataset of short home-workout clips from Qualcomm, built for live fitness coaching, in which each clip carries tags such as \"pushups (on knees), shallow.\""),
  P("Neither recognition paper above describes a split that holds people out of training, and none of the form work reports what happens when the form label is undefined. This project sits in that gap. It compares four architectures under a strict person-wise split, tests unseen camera views directly, and contrasts an undefined good/bad label with named faults on the same exercises."),
);

add(H("Data"),
  P("The primary dataset is \"A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels\" [1], published on Mendeley Data under a CC BY 4.0 license. It covers seven exercises, push-up, squat, bicep curl, overhead tricep extension, bent-over row (filed as \"back\"), standing dumbbell side bend (filed as \"abs\"), and shoulder press, performed by 24 to 26 people each, 26 people in total. Every set was filmed with phones from three angles, front, side, and diagonal (Figure 1), at 15 fps. A typical video is about 30 seconds long and holds 5 to 10 repetitions under a single label, good or bad, and the labels are balanced within every exercise and view. Faces are blurred, and the gym backgrounds often contain other people."),
  FIG("report/figures/views.jpg", 5.6, "The same squat filmed from the three Mendeley camera views (front, diagonal, side), with the MediaPipe skeleton drawn on top. The side view stacks the left and right limbs on top of each other, which matters later."),
  P("Before training anything, we audited the files, and the audit changed the dataset. The folder holds 1,042 videos but only 1,008 unique files. Hashing every file found 33 groups of byte-identical videos, 67 videos in total, filed under different metadata. In 21 groups, the same clip appears as both good and bad. In 6 groups it appears as two different exercises, and in 10 groups under two different subject IDs. Two of those subject pairs straddled our original split, so a test person shared footage with a training person, which would have leaked the test set. Because every duplicate pair disagrees on some label and there is no way to know which copy is right, we drop **every** copy. The remaining 975 videos are the dataset for every experiment in this report."),
  P("The second dataset is EC3D [2], used only for squats. It has 132 squat repetitions from 4 people, each labeled as correct or one of four named mistakes: feet too wide, knees inward, not low enough, and front bent. The people performed each mistake on instruction, so the label says exactly what is wrong. The skeletons are 3D poses triangulated from four cameras, shipped as a pickle file, which we inspected with `pickletools` before loading because pickle files can execute code. Nine repetitions carry an undocumented label and are dropped, which leaves exactly the paper's count of 132. No license is stated, so we use it for evaluation only and do not redistribute it."),
  P("The third dataset is Qualcomm's QEVD-FIT-300K [3], a research dataset of about 298,000 short home-workout clips covering 193 exercise names. Only two of our seven exercises appear in it, push-up (including push-ups on the knees) and squat, so we use it for form only. Its clips are about 5 seconds long, filmed from a camera on the floor in front of the person, and each carries tags such as \"shallow,\" \"hands too wide,\" or \"no obvious issue.\" We used two of its four archive parts, 7,128 push-up and squat clips including the entire official test split, of which 5,599 remain after removing clips that are not an attempt at the exercise (resting, out of frame, and similar). The dataset has no person IDs, which we deal with in the experimental setup. Table 1 summarizes the three datasets."),
  TAB("The three datasets and how each is used.",
    ["Dataset", "People", "Samples", "Labels", "Used for"],
    [["Mendeley (7 exercises, 3 views)", "26", "975 videos (12,510 windows)", "exercise + undefined good/bad", "Recognition, and the form contrast"],
     ["EC3D (squat, 3D poses)", "4", "132 reps", "correct + 4 named mistakes", "Squat form, leave-one-person-out"],
     ["Qualcomm QEVD-FIT-300K", "944 groups*", "5,599 clips", "named fault tags", "Push-up and squat form detectors"]],
    [2600, 1000, 1900, 1960, 1900]),
  P("*Qualcomm has no person IDs, so people are approximated by grouping clips by their recording background, as described below.", { spacing: { after: 200 } }),
);

add(H("From Video to Keypoints"),
  P("The pipeline in Figure 2 turns a video into a stack of short, normalized skeleton sequences. Its first step is MediaPipe's PoseLandmarker [7], a pretrained network that returns, for every frame, 33 landmarks with an x and y position (as a fraction of the image width and height), a relative depth z, and a visibility score. We ran it once over all 1,042 videos, about 7.5 seconds per video, and cached the result as one array of shape (F, 33, 4) per video, where F is the number of frames. Everything after this step reads small files and trains in minutes."),
  FIG("report/figures/pipeline.png", 6.5, "The full pipeline. Grey steps are fixed, blue steps are the deep learning part of the project (exercise recognition), and orange steps are the classical form detectors for push-up and squat. Shapes are given as (frames, landmarks, values) and (windows, frames, features)."),
  P("Pose estimation is not perfect, and we measured how often it fails. MediaPipe found no person in 1.0% of front-view frames, 1.6% of diagonal frames, and 2.9% of side-view frames, so the side view is the hardest, as expected. Sixteen videos lose more than 20% of their frames and two lose more than half, for example when the camera is so close that the body is cut off. Bending over occasionally produces a wrong skeleton, and setup and rest frames at the start and end of a video carry the video's label even though no exercise is happening."),
  P("Preprocessing, in `src/preprocess.py`, runs five steps in order. First, a junk filter discards frames where MediaPipe returned a pose that is clearly garbage, meaning the mean visibility of the twelve body landmarks is below 0.5 or a body landmark lies far outside the image. This removes 0.39% of frames, mostly blurred ones where the skeleton shoots off-screen. Second, missing frames are filled by linear interpolation. Third, x and z are multiplied by the image's width-to-height ratio, because MediaPipe measures x as a fraction of the width and y as a fraction of the height, and without this correction portrait and landscape videos give differently stretched skeletons. Fourth, every frame is translated so the midpoint of the hips sits at the origin, which removes where the person stands. Finally, every coordinate is divided by the person's torso length, the distance from the hip midpoint to the shoulder midpoint, which removes how far the person is from the camera."),
  P("Two choices in that last step deserve a reason. The torso length is measured in 3D, using z, because in a front-view push-up the torso points straight at the camera and its 2D length is almost zero, which in an early version blew coordinates up to 70 torso lengths. And it is measured once per video, as the median over frames, rather than once per frame, because a per-frame scale would cancel real motion, such as the torso looking shorter as a person bends forward into a row. The result is a feature vector of 33 × 3 = 99 numbers per frame, and a video becomes an array of shape (F, 99)."),
  P("Videos hold many repetitions under one label, so we cut them into **windows** of 60 frames, 4 seconds at 15 fps, with 50% overlap. Each window inherits its video's label, and a video-level prediction averages the logits of all its windows. This avoids building a repetition segmenter, at the cost of some windows containing setup or rest. The 975 videos give 12,510 windows, and a training batch has shape (B, 60, 99)."),
  P("Training windows are augmented in three ways. Mirroring flips the skeleton left to right, which requires negating x **and** swapping the left and right landmark indices, because otherwise a mirrored left wrist would still be labeled as the left wrist and the model would see an anatomically impossible body. Gaussian jitter adds small noise to every coordinate, imitating pose-estimator noise. Time-stretching resamples the window to between 0.8 and 1.2 times its speed, imitating people who move faster or slower. Augmentation is applied to training windows only."),
);

add(H("Models"),
  P("All four models solve the same problem. They take a window x of shape (B, T, D) = (B, 60, 99), where B is the batch size, and return raw logits of shape (B, 7), one score per exercise. They differ in how they treat time, and that difference is the point of the comparison. Figure 3 shows each architecture with its tensor shapes, and Table 2 lists their sizes."),
  FIG("report/figures/architectures.png", 6.5, "The four classifiers with the tensor shape after every layer. B is the batch size. All four end in 7 logits, one per exercise, and the cross-entropy loss applies the softmax itself."),
  P("The **MLP** is the control. It pools each of the 99 features over time, taking both the mean and the maximum, concatenates them into a vector of 198 numbers, and passes that through two hidden layers of 128 units with ReLU and dropout. Pooling throws away the order of the frames, so the MLP cannot tell going down from coming up. It only knows which poses appear in the window and how far each joint reaches. If the MLP does almost as well as the sequence models, then the order of frames is not carrying much of the signal, and that comparison is the reason it is here."),
  P("The **GRU** reads the 60 frames in order and keeps a hidden state that summarizes everything seen so far. Its core is the update H_{t} = Z_{t} ⊙ H_{t−1} + (1 − Z_{t}) ⊙ H̃_{t}, where Z_{t} is the update gate, a learned number between 0 and 1 for every hidden unit, and H̃_{t} is the candidate state computed from the current frame and a reset-gated view of the past. When Z_{t} is close to 1, the old state passes through almost untouched, which gives gradients a shortcut through time and keeps them from vanishing over 60 steps as they would in a plain RNN. We stack two GRU layers of 128 units, take the top layer's hidden state after the last frame, of shape (B, 128), and map it to 7 logits. Gradients are clipped to a norm of 1.0 to guard against the exploding gradients recurrent networks are prone to."),
  P("The **transformer** first embeds every frame with a linear layer from 99 to 64 dimensions and adds a sinusoidal positional encoding, P_{t,2j} = sin(t·w_{j}) and P_{t,2j+1} = cos(t·w_{j}) with w_{j} = 1/10000^{2j/d}. The encoding is necessary because self-attention on its own is permutation equivariant, meaning it would treat the 60 frames as an unordered set. Two encoder layers follow, each computing four-head self-attention, softmax(QK^{T}/√d_{k})V, where every frame's query is compared with every frame's key, followed by a feed-forward network, with a residual connection and LayerNorm around each part. We wrote the encoder layer ourselves instead of using PyTorch's built-in one, because the built-in layer does not return its attention weights and we wanted them, with shape (B, heads, 60, 60), for the failure analysis. The output is averaged over frames to (B, 64) and mapped to 7 logits."),
  P("The **temporal CNN** treats the 99 coordinates as input channels, the way an image has three color channels, and slides 1D convolutions along time. A kernel of size 5 covers 5 neighboring frames, one third of a second, and \"same\" padding of 2 keeps the length unchanged, since T_{out} = T + 2·2 − 5 + 1 = T. A stem convolution maps 99 channels to 64, then two residual blocks (convolution, BatchNorm, ReLU, convolution, BatchNorm, plus the skip connection, ResNet's basic block in one dimension) are separated by a max-pool that halves the time axis from 60 to 30. The receptive field of the last layer is 30 frames, about 2 seconds, roughly one repetition, and a global average pool over time combines all positions before the final linear layer. Weight sharing over time means the same \"elbow bending\" detector fires wherever in the window the movement happens. This model was added after the main test run to cover the convolution lectures, with one architecture chosen up front and no tuning."),
  TAB("Model sizes. Parameter counts are from `count_parameters` in `src/models.py`.",
    ["Model", "Lecture", "How it treats time", "Parameters"],
    [["MLP", "3", "Ignores order (mean + max pooling)", "42,887"],
     ["GRU (2 layers, 128 units)", "6", "Reads frames in order, hidden state", "187,911"],
     ["Transformer (2 layers, 4 heads, d = 64)", "7", "Every frame attends to every frame", "73,799"],
     ["Temporal CNN (2 residual blocks)", "4-5", "Local filters slid along time", "115,015"]],
    [3000, 900, 3760, 1700]),
);

add(H("Training Objective and Optimization"),
  P("Every model is trained with the cross-entropy loss, L = −(1/N) Σ_{i} log softmax(z_{i})_{y_{i}}, where z_{i} are the logits for window i and y_{i} is its true class. Minimizing cross-entropy is the same as maximizing the likelihood of the labels under the model's softmax distribution, which is why it is the standard objective for classification. The models output raw logits and PyTorch's loss applies the log-softmax itself, so no softmax layer appears in the models. The classes are close to balanced, so the loss is not class-weighted."),
  P("The optimizer is Adam [11] with a learning rate of 0.001 and weight decay of 0.0001, with a cosine schedule [12] that lowers the learning rate smoothly to zero over 30 epochs, and a batch size of 64. Dropout is 0.3 for the MLP, GRU, and CNN and 0.1 inside the transformer. After every epoch we log training and validation loss, accuracy, and macro-F1, and keep the checkpoint with the best validation macro-F1. Every configuration is a YAML file in `configs/`, and every experiment runs with seeds 0, 1, and 2. Training ran on an Apple M2 Max, and one run takes a few minutes."),
  P("Before trusting any result, each model passed two sanity checks in the unit tests. First, an output-shape test confirms (B, 60, 99) becomes (B, 7). Second, an overfitting test confirms that every model can drive the loss close to zero on a batch of 16 windows within 300 steps, which is the standard check that the model, loss, and optimizer are wired correctly. A further test confirms that the positional encoding makes the transformer sensitive to frame order."),
);

add(H("Experimental Setup"),
  P("The split is by **person**, never by video or window. Windows from the same video are near-duplicates, and videos of the same person share their body shape and style, so a random split would put the same person in training and test and inflate every number. The 26 people are split 18 for training, 4 for validation, and 4 for test. The two people who did not perform every exercise always go to training, so validation and test are four complete people each, 141 validation videos and 161 test videos. The split is fixed once, in `data/splits.json`, and shared by every experiment."),
  P("The main metric is **macro-F1**, the F1 score computed for each class and then averaged with equal weight, so a model cannot score well by ignoring a rare class. We report it per window and per video, alongside accuracy and confusion matrices. Every network result is the mean and standard deviation over three seeds."),
  P("Three baselines set the floor. First, the majority class, which always predicts the most common label. Second, hand-written joint-angle rules, such as a minimum knee angle for squat depth, with each threshold fitted on the training people. Third, a logistic regression on joint-angle statistics, the mean, minimum, maximum, range, standard deviation, and mean speed of each joint angle in a window. This last baseline is a strong one, because it is exactly what a careful engineer would build without deep learning."),
  P("Test discipline was strict. Every decision, including the architecture, the window length, and which checkpoint to keep, was made on the validation people. The test people were then evaluated exactly once, for all 42 main and ablation runs at the same time, and nothing was tuned afterwards. The temporal CNN was added after that run, so it was evaluated once more on its own, untuned, and is marked as such. For form, we fixed a decision rule before running the main experiments: a form model counts as working for an exercise only if its mean validation macro-F1 over three seeds is at least 0.70. Qualcomm's official test split was likewise used once."),
  P("The ablations, all on the GRU and the exercise task, answer four questions. First, does a model generalize to a camera view it never trained on? We train on two views and score the third, and compare against a model trained on all three views and scored on the same view, so both face the same exam. Second, does training on the side view alone match training on all views? Third, does augmentation help? Finally, does adding eight joint angles (elbows, shoulders, hips, and knees, both sides) to the 99 coordinates help, as in Riccio's model [5]?"),
  P("Every number in this report can be regenerated by a committed command, and Appendix B lists them. All results are written to CSV files under `results/`, and every figure is produced by code in the repository."),
);

add(H("Results: Recognizing the Exercise"),
  P("Exercise recognition works, and it works on people the model has never seen. Table 3 and Figure 4 give the test results. All four networks land between 0.917 and 0.941 window macro-F1, and between 0.942 and 0.958 once window predictions are averaged over a whole video. Every network beats the logistic-regression baseline by 4 to 6 points, and the majority class, at 0.040, shows how far above chance the task sits."),
  TAB("Exercise recognition on the 4 unseen test people, evaluated once. Mean ± std over 3 seeds. Window = one 4 s clip, video = window logits averaged over the whole video.",
    ["Model", "Window macro-F1", "Video macro-F1"],
    [["Temporal CNN (added after the main test run)", "0.941 ± 0.007", "0.954 ± 0.003"],
     ["GRU", "0.938 ± 0.009", "0.952 ± 0.012"],
     ["Transformer", "0.935 ± 0.002", "0.958 ± 0.004"],
     ["MLP (ignores frame order)", "0.917 ± 0.012", "0.942 ± 0.007"],
     ["Angle statistics + logistic regression", "0.877", ""],
     ["Majority class", "0.040", ""]],
    [4560, 2400, 2400]),
  ...FIG("report/figures/test_results.png", 5.8, "Test window macro-F1 for the four networks and the two baselines. Error bars are the standard deviation over 3 seeds."),
  P("The most striking result is how close the models are. The CNN, GRU, and transformer are within 0.006 of each other, inside the seed noise, so the data does not support ranking them. The MLP, which cannot see the order of frames at all, trails by only about 2 points. That tells us something about the task. Most of the information needed to name an exercise lies in which poses appear in a window, such as arms overhead, a deep hip bend, or a horizontal body, not in the timing between them. The sequence models add a small but consistent gain on top of that."),
  P("Figure 5 shows where the GRU's mistakes fall. Bicep curls and squats are recognized perfectly, and push-ups, side bends, and shoulder presses are almost perfect. The one real weakness is the **overhead tricep extension**, which the GRU calls a shoulder press in 13 of 72 test videos (summed over three seeds). Both exercises hold weights overhead with bent elbows, and at the top of the movement their skeletons are nearly identical. The failure analysis returns to this confusion."),
  ...FIG("results/test/confusion_exercise_gru.png", 4.6, "GRU confusion matrix on the test videos, summed over 3 seeds. Rows are the true exercise, columns the prediction. The only large off-diagonal cell is tricep extension predicted as shoulder press."),
  P("The learning curves in Figure 6 show the usual signature of a small dataset. The GRU and transformer reach nearly 100% training accuracy, and their validation loss starts rising after somewhere between epoch 4 and epoch 18, a sign of overfitting. Validation macro-F1, however, stays flat rather than falling, because the models become overconfident on the windows they get wrong without getting more of them wrong. Keeping the checkpoint with the best validation macro-F1 is therefore safe, and the test scores, which are slightly higher than validation, confirm that the selection did not overfit the validation people."),
  ...FIG("results/figures/learning_curves_exercise.png", 6.5, "Training and validation curves for the best seed of the MLP, GRU, and transformer. Top: cross-entropy loss. Bottom: macro-F1. The black dot marks the epoch whose checkpoint was kept."),
);

add(H("Results: Camera Views and Ablations"),
  P("Recognizing an exercise on a new person is one kind of generalization. Recognizing it from a camera angle the model never saw is another, and the results separate the two cleanly. Table 4 and Figure 7 compare a GRU trained on all three views with a GRU trained on only the other two, each scored on the same held-out view."),
  TAB("Cross-view generalization (GRU, window macro-F1, mean ± std over 3 seeds). Each row scores one camera view, with that view either included in training or held out.",
    ["Scored on", "Val: all 3 views", "Val: other 2 views", "Test: all 3 views", "Test: other 2 views"],
    [["Front", "0.949 ± 0.019", "0.923 ± 0.014", "0.958 ± 0.011", "0.846 ± 0.018"],
     ["Diagonal", "0.933 ± 0.008", "0.902 ± 0.011", "0.934 ± 0.005", "0.821 ± 0.049"],
     ["Side", "0.917 ± 0.006", "**0.547 ± 0.066**", "0.896 ± 0.010", "**0.522 ± 0.062**"]],
    [1560, 1950, 1950, 1950, 1950]),
  ...FIG("report/figures/cross_view.png", 6.5, "Cross-view generalization on the validation and test people. Blue: the view was in training. Orange: it was held out. Front and diagonal survive being held out, the side view does not."),
  P("The front and diagonal views largely transfer to each other. On the validation people, holding either one out costs about 3 points, and on the test people about 11. The side view collapses, to 0.547 on validation and 0.522 on test, barely more than half the score it gets when side footage is in training. The reason is geometric. Front and diagonal footage both show the body's width, with the two arms and two legs side by side, so a skeleton seen from one looks like a stretched version of the other. From the side, the left and right limbs stack on top of each other, the far limbs are hidden and guessed by the pose estimator, and the silhouette, a profile, is simply not covered by the other two views. The lesson for deployment is direct: every camera angle a product will meet has to be in its training data."),
  P("The remaining ablations are mostly null results, which are useful in their own way. Training on the side view alone gives 0.827 on validation and 0.883 on test, below the 0.917 and 0.896 from training on all three views, so more views help even when scoring a single one. Turning augmentation off gives 0.925 on validation and 0.922 on test, against 0.931 and 0.938 with it, a difference inside the noise. Adding eight joint angles to the coordinates gives 0.906 on validation and 0.932 on test, no gain either. Joint angles are a deterministic function of the coordinates the model already sees, and a network with a few hundred thousand parameters can apparently compute what it needs from the raw positions."),
);

add(H("Form, Part One: A Label Nobody Defined"),
  P("The original goal was a form checker: give the model a window and have it say good or bad. Mendeley's labels seemed to make this a straightforward second task, with the same models, the same windows, and two classes instead of seven. Because the first results looked weak, we set a bar before running the main experiments: form would count as working for an exercise only if its mean validation macro-F1 over three seeds reached 0.70. Table 5 collects every serious attempt."),
  TAB("Mendeley good/bad form, validation people unless marked. Macro-F1, mean ± std over 3 seeds where seeds apply. The bar is 0.70.",
    ["Model", "All exercises", "Push-up", "Squat"],
    [["Majority class", "0.338 (test)", "0.345", "0.317"],
     ["Joint-angle rules (fitted on train)", "0.54", "", ""],
     ["Angle statistics + logistic regression, per exercise", "0.614", "0.622", "0.656"],
     ["GRU", "0.581 ± 0.016", "0.542 ± 0.014", "0.705 ± 0.029"],
     ["Transformer", "", "0.589 ± 0.060", "**0.736 ± 0.015**"],
     ["VAE trained on good windows only (AUROC)", "", "0.557", "0.457"],
     ["GRU on the test people (evaluated once)", "0.569 ± 0.027", "", "0.739 ± 0.027"]],
    [4160, 1700, 1700, 1800]),
  P("Pooled over all exercises, the GRU reaches 0.581 on validation and 0.569 on test, barely above a coin flip. Push-up fails with every model, deep or classical, at 0.54 to 0.62. A variational autoencoder trained only on good windows, which flags anything it reconstructs poorly, does no better, with an AUROC of 0.557 on push-ups and 0.457 on squats, the latter below chance. Squat alone passes the bar narrowly, 0.705 for the GRU and 0.736 for the transformer on validation, and 0.739 on test, but the test number rests on 22 videos from 4 people and swings by about 0.05 between seeds. We read it as a weak positive, not a working form checker."),
  P("Several pieces of evidence say why form fails. The training curves in Figure 8 show it first. Training accuracy climbs steadily to about 80%, while validation loss is lowest within the first five epochs and then rises. The model is learning something, but what it learns does not carry over to new people, which is what memorizing people looks like. The hand-written rules make the same point from the other side. A single-angle rule, with its threshold fitted on the training people, fits even those training people at only 0.53 to 0.60, so the good/bad label is not a clean function of any one joint angle even on the data used to fit it."),
  ...FIG("results/figures/mendeley_form_curves.png", 6.5, "The pooled good/bad GRU on Mendeley, 3 seeds. Training accuracy climbs while validation loss rises after the first few epochs and validation accuracy stays near chance, the signature of a model memorizing the training people."),
  P("The model also takes shortcuts. The pooled form model calls 96% of bicep curls \"good,\" which means it partly decides by which exercise it sees rather than how it is performed. Pushing a single view does not rescue push-ups either. Trained and scored on one view at a time, the transformer reaches 0.601 on the front view, 0.569 on the diagonal, and 0.474 on the side, which is the view where hip sag should be most visible. So the camera is not the reason."),
  P("The clearest evidence came from watching the videos. Squat depth was the obvious candidate fault, since a shallow squat is the textbook mistake. Figure 9 compares the deepest knee angle in each person's good and bad side-view squat sets. If \"bad\" meant \"shallow,\" the bad set would be shallower for all 17 people with both sets in training and validation. It is shallower for only 11."),
  ...FIG("results/figures/mendeley_squat_depth_pairs.png", 6.0, "Deepest knee angle in each person's good (green) and bad (red) side-view squat set. Lower is deeper. If \"bad\" meant \"too shallow,\" every red dot would sit above its green dot. That holds for 11 of 17 people."),
  P("Watching the good and bad sets side by side, person by person, explained the rest. Subject 3's bad squats are not deep enough. Subject 2's bad squats reach full depth, but the heels come off the floor. Subject 24's bad squats have a stance that shifts during the set. One label, \"bad,\" covers at least three different faults, and nothing in the data says which one a given video contains. Figure 10 shows subject 3's pair. The dataset page confirms there is no definition to recover: it says only that the videos were \"manually reviewed and categorized according to … execution quality (good or bad),\" with no list of faults, no description of the labelers, and no agreement check."),
  ...FIG("report/figures/squat_pair_s03.jpg", 6.2, "Subject 3, side view, six frames from the good set (top) and the bad set (bottom). Here \"bad\" means not deep enough. For subject 2 it means the heels lift, and for subject 24 the stance moves, so the same label names different mistakes."),
  P("Taken together, the evidence points away from the models and toward the label. A classifier trained on a label that means \"one of several unnamed mistakes, different for each person\" can only learn the people it has seen, and that is exactly what the curves show. A bigger model would memorize the training people more thoroughly, not generalize better. The fix is not on the model side. It is to name the faults."),
);

add(H("Form, Part Two: Faults With Names"),
  P("If the problem is the label, then the same kind of models should work on data whose labels name one fault each. Two datasets made it possible to test that prediction, EC3D for squats and Qualcomm's QEVD-FIT-300K for push-ups and squats."),
  P("On **EC3D**, each squat repetition is one sample, resampled to 60 frames, with the authors' 19 joints as input (57 numbers per frame). With only four people, the only honest evaluation is **leave-one-person-out**: train on three people, test on the fourth, and repeat for all four. To avoid tuning on so little data, the networks reuse the exercise-task settings unchanged, except for a batch size of 16 and 150 epochs, fixed before any result. Next to the networks we built a logistic regression on four explicit fault measurements: squat depth, stance width relative to hip width, the knee-to-ankle distance ratio (knees caving in), and the gap between hip and knee angle at the bottom (leaning forward). Table 6 and Figure 11 give the results."),
  TAB("EC3D squat form, leave-one-person-out over 4 people, 5 labels. Mean per-label accuracy is the paper's metric.",
    ["Model", "Mean per-label accuracy", "Macro-F1"],
    [["Majority class", "0.200", "0.095"],
     ["Logistic regression on 4 fault measures", "**0.873**", "**0.866**"],
     ["Transformer", "0.789 ± 0.017", "0.773 ± 0.015"],
     ["GRU", "0.652 ± 0.013", "0.635 ± 0.017"],
     ["MLP", "0.636 ± 0.018", "0.618 ± 0.021"]],
    [4560, 2400, 2400], [1]),
  ...FIG("results/figures/ec3d_squat.png", 6.5, "EC3D squat form. Left: accuracy per label for the logistic regression on four measures, our transformer (all 4 held-out people, and Vidit alone), and the paper's model on Vidit. Right: the transformer's confusion matrix pooled over the held-out people and 3 seeds."),
  P("Named faults are learnable across people. The logistic regression reaches 0.873 mean per-label accuracy, and the transformer 0.789, against 0.200 for the majority class. On Vidit, the person the EC3D paper itself holds out, our transformer reaches 0.867 against 0.894 for the paper's purpose-built model on squats. Feet too wide, not low enough, and front bent are recognized well, and the main remaining error is confusing correct squats with knees inward, a subtle sideways movement of the knees."),
  P("The fact that four hand-picked measurements beat a transformer is itself informative. With three training people, the networks reach nearly 100% training accuracy and partly memorize the people, while four explicit measurements have almost nothing to memorize. One caveat applies: the four measurements were chosen after looking at all four people's data, so the logistic regression had a small advantage the networks did not. Every prediction comes with a sentence built from the measurement, for example, \"Your feet are too wide (2.4x hip width). Bring them in to about shoulder width.\" That is the difference between a score and a cue a person can act on."),
  P("EC3D also exposed a transfer problem. Its skeletons come from four calibrated cameras and OpenPose, and they are rotated so the torso always points straight up. A transformer trained on them and run on MediaPipe skeletons from ordinary video called a good front-view squat \"front bent\" in 31 of 31 checks. The fault definitions transfer, but a model trained on one skeleton format does not transfer to another. That pushed the live form checker to Qualcomm's data, which is filmed the way a user would film themselves."),
  P("On **Qualcomm**, the first step was deciding which tags count as faults, and we fixed that rule before any model saw the data: a tag is a fault only if the dataset's own long description says something is wrong, using words such as \"too,\" \"isn't,\" or \"sinking.\" Each named fault then gets its own yes/no detector. For push-ups these are too shallow, too deep, hands too wide, hands too narrow, hips raised or sagging, and moving side to side. For squats they are too shallow, too deep, feet too narrow, feet too wide, and back not straight. Figure 12 shows what the stance faults look like."),
  ...FIG("report/figures/qualcomm_frames.jpg", 5.4, "Qualcomm squat clips tagged (left to right) \"no obvious issue,\" \"narrow,\" and \"wide.\" Feet width measured in hip widths: 1.71, 0.38, and 3.04. A named fault corresponds to a visible, measurable difference."),
  P("Qualcomm gives no person IDs, and the same people appear in many clips, so a random split would leak people exactly as Mendeley's duplicates did. We approximated people by their recording setup. A per-pixel median over eight small frames of a clip removes the moving person and leaves the room, and clustering those backgrounds groups the clips into 944 groups. All validation is five-fold cross-validation over these groups, so a group never appears in both training and validation. As a check, among 4,256 clips with a near-identical neighbor, 0.0% of those pairs cross Qualcomm's official train/test split, while a random split would give about 8%. The official test split therefore already holds out people, and we could use it as our test set."),
  P("Each clip becomes one sample of 86 features: joint-angle statistics, a \"body line\" measure for push-ups, and measurements matched to the faults, such as hand width over shoulder width, feet width over hip width, hip and shoulder drop, and sideways sway. Six classical models, logistic regression, k-nearest neighbors, an RBF support vector machine, a decision tree, a random forest, and gradient boosting, are trained with fixed settings and balanced class weights. The best model per detector is chosen by cross-validated AUROC, refit on all training clips, and scored once on the official test split. Table 7 and Figure 13 give the results."),
  TAB("Qualcomm named-fault detectors on the official test split (unseen people), evaluated once. The bar is macro-F1 ≥ 0.70. Majority-class macro-F1 is 0.39 to 0.48.",
    ["Detector", "Test clips with fault", "AUROC", "Macro-F1", "Result"],
    [["Squat: feet too narrow", "49 / 200", "0.981", "0.904", "pass"],
     ["Squat: too deep", "43 / 200", "0.907", "0.831", "pass"],
     ["Squat: back not straight", "40 / 200", "0.934", "0.803", "pass"],
     ["Squat: too shallow", "41 / 200", "0.871", "0.729", "pass"],
     ["Squat: feet too wide", "52 / 200", "0.831", "0.704", "pass"],
     ["Squat: any fault", "167 / 200", "0.917", "0.811", "pass"],
     ["Push-up: side to side", "18 / 237", "0.999", "0.956", "pass"],
     ["Push-up: hands too narrow", "16 / 237", "0.982", "0.914", "pass"],
     ["Push-up: hands too wide", "42 / 237", "0.911", "0.798", "pass"],
     ["Push-up: too shallow", "31 / 237", "0.843", "0.686", "below"],
     ["Push-up: hips raised or sagging", "57 / 237", "0.678", "0.674", "below"],
     ["Push-up: too deep", "86 / 237", "0.787", "0.658", "below"],
     ["Push-up: any fault (lumped)", "205 / 237", "0.812", "0.571", "fail"]],
    [3160, 1700, 1400, 1500, 1600]),
  ...FIG("report/figures/qualcomm_detectors.png", 6.5, "Qualcomm detectors on the official test split. Green bars pass the 0.70 bar fixed in advance, red bars do not. The black tick is the majority-class baseline."),
  P("All five squat faults pass on unseen people, with AUROCs from 0.83 to 0.98. On push-ups the picture splits by what the camera can see. The width and sway faults, hands too wide, hands too narrow, and side to side, pass with AUROCs of 0.91 to 0.999. The depth and hip faults drop below the bar on test, even though all six push-up detectors passed in cross-validation. Qualcomm's camera sits on the floor in front of the person, looking along the body, and from that angle the elbow bend that sets push-up depth and the hip line that shows sagging are foreshortened into almost nothing. It is the side-view problem from the recognition results seen from the other direction."),
  P("The single most telling row is the last one. The lumped \"any fault\" push-up detector, which treats every fault as one \"bad\" class, scores 0.571, which is essentially the Mendeley push-up result (0.62 classical, 0.54 to 0.59 deep) reproduced on a different dataset. The same data, the same features, and the same models succeed when the label names one fault and fail when it lumps them together. That is as close to a controlled experiment on the label as this project could get."),
  P("Two checks guard against fooling ourselves. First, push-up faults are unevenly spread between regular and on-knee push-ups, so a detector could succeed by recognizing the variant instead of the fault. A baseline that only knows the variant reaches an AUROC of at most 0.73, while the detectors keep AUROCs of 0.78 to 1.00 **within** each variant in cross-validation, so they see the fault. Second, the logistic-regression weights point at the matching measurement. The \"hands too narrow\" detector puts a weight of −3.81 on hand width, and \"side to side\" puts +3.85 on shoulder sway, so the detectors are explainable in the terms a coach would use. One honest weakness remains. Declaring a clip correct when no detector fires scores only 0.592 for push-ups and 0.651 for squats, because the false alarms of several detectors add up."),
  P("Finally, the Qualcomm detectors were run on Mendeley's front-view squats without using Mendeley's labels. On subject 3's bad set, which by eye is not deep enough, the squat detectors fired \"too shallow\" in 14 of 28 checks. On subject 24's bad set, whose stance moves, they fired a stance fault, feet too narrow, in 25 of 25 checks, while the good sets drew 0 to 5 alarms in 28 checks. This is an anecdote on two people, not a result, but it is exactly what the account above predicts. Mendeley's \"bad\" contains real faults. It just never says which."),
);

add(H("Failure Analysis"),
  P("The recognizer's mistakes are concentrated rather than scattered. Of the 161 test videos, the GRU seed with the best validation score gets 10 wrong, all from three people, and 7 of those are tricep extension and shoulder press confused with each other, from just two of those people. Both movements hold dumbbells overhead with bent elbows. The difference lies in what moves, the forearm hinging at the elbow in a tricep extension against the whole arm pressing up from the shoulder in a shoulder press, and a person with a short range of motion makes that difference small."),
  P("The most confident mistake is more instructive. Figure 14 shows a \"bad\" bent-over row that the model calls a bicep curl. The person barely bends forward, so the torso is almost upright and the dumbbells travel up the front of the body, which is what a curl looks like. The model is arguably right about the movement and wrong only about the label. A bad enough version of one exercise becomes another exercise."),
  ...FIG("results/figures/worst_1_subject_022_back_bad_front.jpg", 6.4, "The GRU's most confident test mistake: a \"bad\" bent-over row performed almost upright, predicted as a bicep curl. Six frames across the window, with the MediaPipe skeleton."),
  P("The transformer's attention weights offer a partial view of what it relies on. Its last layer concentrates on a few \"key frames\" per window, but those frames do not consistently line up with the bottom of the repetition. The correlation between the attention a frame receives and the exercise's key joint angle ranges from −0.21 to +0.38 depending on the exercise, and even changes sign. Figure 15 shows two of the transformer's confusions. The model is recognizing poses more than timing, which agrees with the MLP's close score. Attention is only a hint about what a model uses, not a full explanation, and we read it that way."),
  ...FIG("results/figures/attention_confusions.png", 6.4, "Transformer attention on two misclassified test windows. Left: the last layer's attention averaged over heads (row = frame looking, column = frame looked at). Right: attention received per frame (blue) against the elbow angle (orange). The peaks do not track the movement's turning points."),
  P("Missing landmarks do not explain the errors. Figure 16 plots each test video's share of dropped frames against its share of misclassified windows, and the correlation is 0.03. Videos with up to 20% dropped frames are mostly classified perfectly, because interpolation fills short gaps well. The errors cluster in the side view instead, where MediaPipe returns a confident skeleton whose far limbs are guessed rather than seen. A confident wrong landmark is more harmful than a missing one, because nothing downstream knows to distrust it. The same mechanism explains a leftover data problem: about 5% of videos contain a sudden skeleton jump across a missing frame with normal-looking confidence scores, which the junk filter cannot catch."),
  ...FIG("results/figures/dropped_vs_error.png", 4.6, "Dropped frames against misclassified windows for every GRU test video, colored by view. Missing frames barely matter (correlation 0.03). The worst videos are side-view videos with almost no dropped frames."),
);

add(H("The Demo"),
  P("The project ends in three tools that run on a video file or a live webcam, all in `demo/`. The first, `exercise_demo.py`, draws the skeleton and shows the predicted exercise and its confidence, computed every frame from the last 4 seconds of keypoints, normalized exactly as in training. On a held-out squat video it labels all 52 of 52 windows as squat at 54 to 56 frames per second on a laptop. The second, `squat_demo.py`, replays a held-out EC3D person and prints the fault and the feedback sentence for each repetition, getting 28 of 31 repetitions right with the logistic-regression checker."),
  P("The third tool, `form_demo.py`, connects the two halves of the project, and Figure 17 shows it next to the recognizer. In its default auto mode, the exercise GRU names the exercise every half second, and after two confident, agreeing predictions the form check switches to that exercise's Qualcomm detectors. Only the detectors that passed on test are used, all five squat faults and the three push-up width and sway faults. Every second, the tool takes the last 5 seconds of keypoints, the length of one Qualcomm clip, computes the training features with the same function used offline, and shows a short cue for any fault whose probability, averaged over the last three checks, exceeds 0.5. The live code path agrees with the offline pipeline on 93% to 100% of 40 official test clips per detector."),
  ...FIG("report/figures/demo.jpg", 5.0, "The live tools on held-out Mendeley video. Left: exercise recognition (\"squat 100%\"). Right: the Qualcomm squat detectors giving a cue, \"Too shallow: go lower, hips toward knee height.\""),
  P("Three safeguards keep the demo from overstating itself. First, when the body is not fully visible, the tools say \"step back\" instead of guessing. Second, a motion gate withholds any verdict when nobody is exercising, using knee and elbow movement thresholds that 96% of Qualcomm's squat training clips and 94% of its push-up clips pass. Third, the five exercises without a working form model get no form verdict at all. As a cross-dataset check, the auto mode, whose GRU never saw Qualcomm data, settles on the right exercise for 34 of 40 Qualcomm squat test clips and 33 of 40 push-up clips."),
);

add(H("Limitations"),
  P("Several limits bound what these results can claim. First, the numbers rest on few people. Validation and test are four people each, so a per-exercise score rests on about 24 videos and carries roughly ±0.10 of noise, and EC3D's leave-one-person-out results rest on three training people per fold. Second, the pose estimator is a ceiling we did not try to raise. It misses frames when the body is cut off, occasionally returns a wrong skeleton when the person bends over, and guesses the hidden limbs in the side view."),
  P("Third, the data has label noise we could only partly remove. Labels are per video, so setup and rest frames carry the video's good/bad label. The dedupe step catches exact copies, but trimmed or re-encoded copies could remain. EC3D's mistakes were performed on instruction and may be more exaggerated than real ones, and its torso-aligned poses make true forward lean impossible to measure. Qualcomm's tags describe instructions given to the performer and sometimes contradict each other, such as \"no obvious issue\" next to \"shallow,\" and we chose which tags count as faults."),
  P("Fourth, the Qualcomm people are approximations. Grouping by background cannot tell that one person filmed in two rooms is the same person. 247 push-up clips, 8% of the total, were skipped for having more than half their frames unusable, and these were more often \"shallow\" clips from people low to the floor. Test positives per detector are small, 16 to 86 clips, so differences of about 0.05 are noise. Finally, the live demo uses a sliding 5 second window from whatever camera height the user has, while the detectors were trained on whole clips filmed from the floor, so live answers are less reliable than the test numbers. The deep sequence VAE on EC3D, planned as a final form experiment, was not run before the cut-off and is reported as not done."),
);

add(H("Key Findings and Conclusion"),
  P("This project set out to see whether a phone camera could do part of a trainer's job, and the answer splits cleanly in two. Recognizing the exercise works. Four networks from four different lectures reach 0.92 to 0.94 window macro-F1, and up to 0.96 per video, on people they never saw, with the convolutional, recurrent, and attention-based models tied within noise and even an order-blind MLP close behind. Generalization across camera views is real but partial. Front and diagonal footage transfer to each other, and the side view does not, so a product needs every camera angle it will meet in its training data."),
  P("Checking form depends on the label. An undefined good/bad label failed with every model we tried, the GRU, transformer, VAE, joint-angle rules, and six classical classifiers, with squat the one narrow and weak exception, and looking at the videos showed why: \"bad\" named a different mistake for each person. Named faults succeeded with simple, explainable models, on EC3D's four people and on Qualcomm's held-out test people, where all five squat faults and the three push-up faults a front camera can see passed a bar fixed in advance. The lumped Qualcomm push-up detector then reproduced the Mendeley failure on new data."),
  P("Recognition is a question about which poses appear. Form is a question about which mistake is present. Data that never names the mistake cannot answer the second question, however good the model."),
  P("Form checking did not fail in this project because the models were too small or the data too short. It failed wherever the label had no definition, and it worked the moment someone had written the fault down. A good trainer has always known this. When they say \"go lower,\" they are not grading the squat as good or bad. They are naming one fault, and that is the label a model needs too."),
  BREAK(),
);

add(H("References"),
  ...[
    "[1] \"A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels,\" Mendeley Data, version 2, CC BY 4.0. https://data.mendeley.com/datasets/kgbb3yn47p/2",
    "[2] Z. Zhao, S. Kiciroglu, H. Vinzant, Y. Cheng, I. Katircioglu, M. Salzmann, and P. Fua, \"3D Pose Based Feedback for Physical Exercises,\" ACCV 2022. https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises",
    "[3] S. Panchal et al., \"What to Say and When to Say it: Live Fitness Coaching as a Testbed for Situated Interaction,\" NeurIPS 2024 Datasets and Benchmarks, arXiv:2407.08101 (QEVD-FIT-300K, Qualcomm AI Research).",
    "[4] G.-S. Bang and S.-B. Park, \"Workout Classification Using a Convolutional Neural Network in Ensemble Learning,\" Sensors, 24(10):3133, 2024.",
    "[5] R. Riccio, \"Real-Time Fitness Exercise Classification and Counting from Video Frames,\" arXiv:2411.11548, 2024.",
    "[6] Good-GYM, open-source repetition counter (MIT license). https://github.com/yo-WASSUP/Good-GYM",
    "[7] V. Bazarevsky et al., \"BlazePose: On-device Real-time Body Pose Tracking,\" arXiv:2006.10204, 2020 (the model behind MediaPipe Pose).",
    "[8] K. Cho et al., \"Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation,\" EMNLP 2014 (the GRU).",
    "[9] A. Vaswani et al., \"Attention Is All You Need,\" NeurIPS 2017.",
    "[10] K. He, X. Zhang, S. Ren, and J. Sun, \"Deep Residual Learning for Image Recognition,\" CVPR 2016.",
    "[11] D. P. Kingma and J. Ba, \"Adam: A Method for Stochastic Optimization,\" ICLR 2015.",
    "[12] I. Loshchilov and F. Hutter, \"SGDR: Stochastic Gradient Descent with Warm Restarts,\" ICLR 2017 (cosine schedule).",
    "[13] S. Ioffe and C. Szegedy, \"Batch Normalization,\" ICML 2015.",
    "[14] D. P. Kingma and M. Welling, \"Auto-Encoding Variational Bayes,\" ICLR 2014.",
    "[15] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" JMLR 12, 2011.",
    "[16] C. Mao, CS 462 Deep Learning lecture slides, Rutgers University, Fall 2026 (lectures 1 to 8).",
  ].map((t) => P(t, { alignment: AlignmentType.LEFT, spacing: { after: 100 }, indent: { left: 360, hanging: 360 } })),
);

add(BREAK());

add(H("Appendix A: Hyperparameters"),
  TAB("Training settings for the exercise task (from `configs/exercise_*.yaml`). EC3D reuses them with batch size 16 and 150 epochs.",
    ["Setting", "MLP", "GRU", "Transformer", "Temporal CNN"],
    [["Hidden size / width", "128", "128 (2 layers)", "d = 64, FFN 128, 2 layers, 4 heads", "64 channels, kernel 5"],
     ["Dropout", "0.3", "0.3", "0.1", "0.3 (0.1 in blocks)"],
     ["Gradient clipping", "none", "norm 1.0", "none", "none"],
     ["Optimizer", "Adam", "Adam", "Adam", "Adam"],
     ["Learning rate / weight decay", "0.001 / 0.0001", "0.001 / 0.0001", "0.001 / 0.0001", "0.001 / 0.0001"],
     ["Schedule, epochs, batch", "cosine, 30, 64", "cosine, 30, 64", "cosine, 30, 64", "cosine, 30, 64"],
     ["Augmentation", "mirror, jitter, stretch", "mirror, jitter, stretch", "mirror, jitter, stretch", "mirror, jitter, stretch"],
     ["Window", "60 frames, stride 30", "60 frames, stride 30", "60 frames, stride 30", "60 frames, stride 30"]],
    [2360, 1600, 1700, 2000, 1700]),
  TAB("Validation results for exercise recognition and ablations (`results/summary.csv`, mean ± std over 3 seeds).",
    ["Experiment", "Val macro-F1"],
    [["Temporal CNN", "0.936 ± 0.010"], ["GRU", "0.931 ± 0.008"], ["Transformer", "0.916 ± 0.002"],
     ["MLP", "0.910 ± 0.008"], ["Angle statistics + logistic regression (1 run)", "0.826"], ["Majority class", "0.036"],
     ["GRU, side view only", "0.827 ± 0.008"], ["GRU, no augmentation", "0.925 ± 0.007"],
     ["GRU, coordinates + 8 joint angles", "0.906 ± 0.009"]],
    [6360, 3000]),
);

add(H("Appendix B: Reproducing Every Number"),
  P("From the repository root, with the datasets placed in `data/` as the README describes, these commands regenerate every result in this report. Keypoint extraction is the only slow step, about two hours for Mendeley and 35 minutes for the Qualcomm clips."),
  ...[
    "python -m src.inventory --root data/raw --out data/index.csv",
    "python -m src.extract_keypoints --index data/index.csv --out data/keypoints",
    "python -m src.extract_keypoints --report",
    "python -m src.dedupe",
    "python -m src.data --out data/splits.json --seed 0",
    "pytest -q",
    "python -m src.baselines --split val",
    "bash scripts/run_experiments.sh && bash scripts/run_ablations.sh",
    "python -m src.summarize",
    "python -m src.ec3d --report && python -m src.ec3d --loso --model all",
    "python -m src.evaluate --runs $(ls -d results/abl_*_s? results/exercise_{mlp,gru,transformer}_s? results/form_gru_s? results/form_gru_squat_s? | sort)   # one-time test run",
    "for s in 0 1 2; do python -m src.train --config configs/exercise_cnn.yaml --seed $s; done",
    "python -m src.evaluate --runs results/exercise_cnn_s0 results/exercise_cnn_s1 results/exercise_cnn_s2 --out results/test_cnn",
    "python -m src.baselines --split test",
    "jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb",
    "bash scripts/run_form_deep.sh && bash scripts/run_pushup_views.sh",
    "python -m src.classical_form --exercise push_up   (and squat)",
    "python -m src.vae --exercise push_up              (and squat)",
    "python -m src.qevd_labels && python -m src.qevd_people",
    "python -m src.qevd_form --exercise squat          (and push_up, add --test once)",
    "python report/make_figures.py && node report/build_report.js",
  ].map(CODE),
);

// ------------------------------------------------------------------ document
const doc = new Document({
  creator: "Shiv Shekhar",
  title: "Recognizing Exercises and Checking Form from Pose Keypoints",
  styles: {
    default: { document: { run: { font: BODY_FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: HEAD_FONT, size: 30, bold: true, color: "1A365D" },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 },
      margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: HEAD_FONT, size: 18, color: "718096" })] })] }) },
    children: [...title, ...body],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "final_report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out, `(${figN} figures, ${tabN} tables)`);
});
