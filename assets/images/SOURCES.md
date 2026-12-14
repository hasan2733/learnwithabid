# Image sources — first 5 LearnWithAbid blogs

All covers are exactly 1200×630 WebP. Diagrams are WebP (max 1100–1200 px wide unless noted).
No hotlinking and no AI-generated images are used for covers/diagrams. Licensed images were
downloaded locally from Wikimedia Commons after verifying author, licence and source URL via
the Commons API (`imageinfo`/`extmetadata`) on 2026-12-15. Changes made to each licensed image
are stated below and must stay with the credit line in the article. ShareAlike images (CC BY-SA)
must keep their licence notice; adaptations of them are under the same licence.

PDF-figure WebPs were replaced in articles by clean original SVG diagrams; legacy files are not referenced.
site owner provided. They are **not licence-verified**: keep them small, keep the caption
`Source: provided PDF material (concept figure, redrawn/cropped).`, never use them as covers,
and replace them with the licensed/redrawn diagram if a rights holder objects. Cover pages and
any teacher/team/course/ID material were cropped out; no personal data (names/emails/IDs) is
included in any crop. Several PDF figures that looked AI-generated or stock-sourced were
reviewed and deliberately not reused.

## backpropagation

### cover: `assets/images/backpropagation-cover.webp` (1200×630, 181836 bytes)

- Alt: Illustration of a neural network shaped like a brain, with a computer chip at its centre
- Caption: A neural network is layers of simple units connected by weights — backpropagation is how those weights learn.
- Credit line: Image: mikemacmarketing, CC BY 2.0, via Wikimedia Commons (cropped and resized).
- Author: mikemacmarketing / photo on flickr
- Licence: CC BY 2.0 — https://creativecommons.org/licenses/by/2.0
- Source page: https://commons.wikimedia.org/wiki/File:Artificial_Neural_Network_with_Chip.jpg
- Original file: https://upload.wikimedia.org/wikipedia/commons/e/ee/Artificial_Neural_Network_with_Chip.jpg (2000×1600)
- Changes: centre-cropped and resized to 1200×630, converted to WebP
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15

### diagram: `assets/images/backpropagation-diagram.webp` (1200×700, 50582 bytes)

- Alt: Diagram of backpropagation: forward pass through input, hidden and output layers to a loss, backward pass carrying gradients, and the weight update rule
- Caption: Backpropagation in three steps: predict, measure the loss, then send gradients backwards to update every weight.
- Credit line: Original diagram for LearnWithAbid.
- Author: LearnWithAbid (original, drawn for this article)
- Licence: Original work — site owner's own diagram
- Editable SVG source: `assets/images/backpropagation-diagram.svg` (original diagram, labelled in-image)
- Changes: Drawn as SVG and rendered to WebP; labelled 'Original diagram for LearnWithAbid' in the image.
- Provenance: Redrawn from the concept, not copied from any source figure

### pdf_figure: `assets/images/backpropagation-pdf-figure.webp` (1000×575, 40068 bytes)

- Alt: Handwritten chain-rule tree showing how the cost depends on a weight through the activation and weighted sum
- Caption: The chain rule as a dependency tree: cost depends on the activation, which depends on the weighted sum, which depends on the weight. Source: provided PDF material (concept figure, redrawn/cropped).
- Credit line: Source: provided PDF material (concept figure, redrawn/cropped).
- Author: See provenance note
- Licence: NOT licence-verified — small educational crop from provided PDF material; do not use as cover/hero or for merchandise; replace with licensed/redrawn version if rights holder objects
- Changes: Cropped to the figure only (no cover page, teacher/team/course/ID material), resized, converted to WebP.
- Provenance: Provided PDF material: handwritten backpropagation notes, p.3, top figure cropped. Concept follows the standard chain-rule derivation; no third-party screenshot used.

## vision-transformer-explained

### cover: `assets/images/vision-transformer-explained-cover.webp` (1200×630, 13938 bytes)

- Alt: Vision Transformer diagram: image patches become patch embeddings with a class token and positional encoding, pass through a Transformer encoder, and reach an MLP head
- Caption: A Vision Transformer treats an image as a sequence of patches — like words in a sentence.
- Credit line: Image: Daniel Voigt Godoy, CC BY 4.0, via Wikimedia Commons (resized, placed on a dark background).
- Author: Daniel Voigt Godoy
- Licence: CC BY 4.0 — https://creativecommons.org/licenses/by/4.0
- Source page: https://commons.wikimedia.org/wiki/File:Vision_Transformer.png
- Original file: https://upload.wikimedia.org/wikipedia/commons/9/93/Vision_Transformer.png (1426×788)
- Changes: resized to fit 1200×630 on a black background (no cropping), converted to WebP
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15

### diagram: `assets/images/vision-transformer-explained-diagram.webp` (1000×949, 33436 bytes)

- Alt: Vision Transformer architecture with patch embedding, positional embedding, multi-head attention, norm and MLP blocks in the Transformer encoder
- Caption: Inside the encoder: multi-head attention lets every patch look at every other patch.
- Credit line: Image: Aston Zhang, Zachary C. Lipton, Mu Li and Alexander J. Smola (Dive into Deep Learning), CC BY-SA 4.0, via Wikimedia Commons (resized).
- Author: Zhang, Aston and Lipton, Zachary C. and Li, Mu and Smola, Alexander J.
- Licence: CC BY-SA 4.0 — https://creativecommons.org/licenses/by-sa/4.0
- Source page: https://commons.wikimedia.org/wiki/File:Vision_Transformer.svg
- Original file: https://upload.wikimedia.org/wikipedia/commons/7/77/Vision_Transformer.svg (621×589)
- Changes: resized to 1000×949 on a white background, converted to WebP
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15

### pdf_figure: `assets/images/vision-transformer-explained-pdf-figure.webp` (1100×432, 23054 bytes)

- Alt: Annotated pre-training diagram of a Vision Transformer, from image patches to cross-entropy loss
- Caption: Pre-training a ViT end to end, with annotations. Source: provided PDF material (concept figure, redrawn/cropped).
- Credit line: Source: provided PDF material (concept figure, redrawn/cropped).
- Author: See provenance note
- Licence: NOT licence-verified — small educational crop from provided PDF material; do not use as cover/hero or for merchandise; replace with licensed/redrawn version if rights holder objects
- Changes: Cropped to the figure only (no cover page, teacher/team/course/ID material), resized, converted to WebP.
- Provenance: Provided PDF material: Vision Transformer notes, p.5 figure extracted at reduced size. Figure appears to be a third-party annotated diagram reproduced in the PDF — provenance not licence-verified.

## latent-diffusion-explained

### cover: `assets/images/latent-diffusion-explained-cover.webp` (1200×630, 42548 bytes)

- Alt: Latent diffusion pipeline: a text prompt is encoded for conditioning, random latent noise is denoised step by step by a U-Net, and a VAE decoder turns the clean latent into pixels
- Caption: Latent diffusion denoises in a compressed latent space, then decodes once at the end — that is what makes it fast.
- Credit line: Original diagram for LearnWithAbid.
- Author: LearnWithAbid (original, drawn for this article)
- Licence: Original work — site owner's own diagram
- Editable SVG source: `assets/images/latent-diffusion-explained-cover.svg` (original diagram, labelled in-image)
- Changes: Drawn as SVG and rendered to WebP; labelled 'Original diagram for LearnWithAbid' in the image.
- Provenance: Redrawn from the concept, not copied from any source figure

### diagram: `assets/images/latent-diffusion-explained-diagram.webp` (870×426, 38468 bytes)

- Alt: Stable Diffusion architecture: pixel space encoder and decoder, latent-space diffusion process with a denoising U-Net, and conditioning inputs
- Caption: The original latent-diffusion architecture: diffusion in latent space, conditioning through cross-attention.
- Credit line: Image: Machine Vision and Learning Group, LMU Munich, MIT licence, via Wikimedia Commons (upscaled 2× from a small original, converted to WebP).
- Author: Machine Vision and Learning Group, LMU Munich
- Licence: MIT — http://opensource.org/licenses/mit-license.php
- Source page: https://commons.wikimedia.org/wiki/File:Stable_Diffusion_architecture.png
- Original file: https://upload.wikimedia.org/wikipedia/commons/f/f6/Stable_Diffusion_architecture.png (435×213)
- Changes: upscaled 2× from the small 435×213 original to 870×426, converted to WebP
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15

### pdf_figure: `assets/images/latent-diffusion-explained-pdf-figure.webp` (578×769, 20932 bytes)

- Alt: Flowchart of latent diffusion: latent seed and user prompt feed a text-conditioned latent U-Net, repeated scheduler steps, then a variational autoencoder decoder produces the output image
- Caption: The same pipeline as a flowchart, from latent seed and prompt to decoded image. Source: provided PDF material (concept figure, redrawn/cropped).
- Credit line: Source: provided PDF material (concept figure, redrawn/cropped).
- Author: See provenance note
- Licence: NOT licence-verified — small educational crop from provided PDF material; do not use as cover/hero or for merchandise; replace with licensed/redrawn version if rights holder objects
- Changes: Cropped to the figure only (no cover page, teacher/team/course/ID material), resized, converted to WebP.
- Provenance: Provided PDF material: Latent Diffusion notes, p.2 Figure 1 extracted at native size. Figure provenance inside the PDF is not stated — not licence-verified.

## sql-joins

### cover: `assets/images/sql-joins-cover.webp` (1200×630, 43690 bytes)

- Alt: Venn-diagram overview of SQL join types — inner, left, right and full joins shown as overlapping circles
- Caption: Every SQL join is a choice about which rows to keep when there is no match.
- Credit line: Image: Arbeck, CC BY 3.0, via Wikimedia Commons (resized on a white background).
- Author: Arbeck
- Licence: CC BY 3.0 — https://creativecommons.org/licenses/by/3.0
- Source page: https://commons.wikimedia.org/wiki/File:SQL_Joins.svg
- Original file: https://upload.wikimedia.org/wikipedia/commons/9/9d/SQL_Joins.svg (1052×744)
- Changes: resized to fit 1200×630 on a white background (no cropping), converted to WebP
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15

### diagram: `assets/images/sql-joins-diagram.webp` (1200×700, 37916 bytes)

- Alt: LEFT JOIN example: students and enrollments tables joined on student id, keeping unmatched students with NULL course values
- Caption: A LEFT JOIN keeps every student; students with no enrollment get NULL instead of disappearing.
- Credit line: Original diagram for LearnWithAbid.
- Author: LearnWithAbid (original, drawn for this article)
- Licence: Original work — site owner's own diagram
- Editable SVG source: `assets/images/sql-joins-diagram.svg` (original diagram, labelled in-image)
- Changes: Drawn as SVG and rendered to WebP; labelled 'Original diagram for LearnWithAbid' in the image.
- Provenance: Redrawn from the concept, not copied from any source figure

### pdf_figure: `assets/images/sql-joins-pdf-figure.webp` (1100×560, 42932 bytes)

- Alt: Table of SQL join types — inner, natural, left, right and full — with what each returns and which rows are included
- Caption: Join types at a glance: what each one returns and which rows survive. Source: provided PDF material (concept figure, redrawn/cropped).
- Credit line: Source: provided PDF material (concept figure, redrawn/cropped).
- Author: See provenance note
- Licence: NOT licence-verified — small educational crop from provided PDF material; do not use as cover/hero or for merchandise; replace with licensed/redrawn version if rights holder objects
- Changes: Cropped to the figure only (no cover page, teacher/team/course/ID material), resized, converted to WebP.
- Provenance: Provided PDF material: SQL JOIN assignment notes, p.4 join-types table cropped from the page (header/identity material excluded; no personal data in crop). Table is the document author's own summary.

## logistic-regression

### cover: `assets/images/logistic-regression-cover.webp` (1200×630, 23266 bytes)

- Alt: Logistic regression diagram: inputs are summed, passed through a sigmoid to give a probability, beside a scatter plot of two classes separated by a decision boundary
- Caption: Logistic regression turns a weighted sum into a probability between 0 and 1.
- Credit line: Image: Shazam7734, CC0, via Wikimedia Commons (resized on a white background).
- Author: Shazam7734
- Licence: CC0 — http://creativecommons.org/publicdomain/zero/1.0/deed.en
- Source page: https://commons.wikimedia.org/wiki/File:Logistic_Regression.png
- Original file: https://upload.wikimedia.org/wikipedia/commons/f/f9/Logistic_Regression.png (1350×538)
- Changes: resized to fit 1200×630 on a white background (no cropping), converted to WebP
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15

### diagram: `assets/images/logistic-regression-diagram.webp` (1100×761, 24330 bytes)

- Alt: Logistic curve showing the probability of passing an exam rising with hours of studying, with pass and fail points at 1 and 0
- Caption: A real logistic curve: more hours of study, higher probability of passing — smoothly, never above 1.
- Credit line: Image: Canley, CC BY-SA 4.0, via Wikimedia Commons (resized).
- Author: Canley
- Licence: CC BY-SA 4.0 — https://creativecommons.org/licenses/by-sa/4.0
- Source page: https://commons.wikimedia.org/wiki/File:Exam_pass_logistic_curve.svg
- Original file: https://upload.wikimedia.org/wikipedia/commons/c/cb/Exam_pass_logistic_curve.svg (609×421)
- Changes: resized to 1100×761 on a white background, converted to WebP
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15

### pdf_figure: `assets/images/logistic-regression-pdf-figure.webp` (600×339, 8688 bytes)

- Alt: Logistic regression flow: weighted inputs plus bias are summed, passed through a sigmoid, and produce a prediction
- Caption: Inputs, weights, bias, sigmoid, prediction — the whole model in one line. Source: provided PDF material (concept figure, redrawn/cropped).
- Credit line: Source: provided PDF material (concept figure, redrawn/cropped).
- Author: See provenance note
- Licence: NOT licence-verified — small educational crop from provided PDF material; do not use as cover/hero or for merchandise; replace with licensed/redrawn version if rights holder objects
- Changes: Cropped to the figure only (no cover page, teacher/team/course/ID material), resized, converted to WebP.
- Provenance: Provided PDF material: logistic regression notes, p.51 figure extracted at native small size. Other figures in that PDF looked AI-generated/stock and were deliberately not reused; this diagram's original source is not stated — not licence-verified.

## pale-blue-dot

### cover: `assets/images/pale-blue-dot-cover.webp` (1200×630) + article: `assets/images/pale-blue-dot-nasa.webp` (1200×900)

- Real photograph, not AI-generated: "Pale Blue Dot Revisited" (PIA23645), Earth photographed
  by Voyager 1 on 14 February 1990 from ~6 billion km; reprocessed 2020 by Kevin M. Gill with
  Candy Hansen and William Kosmann.
- Credit line: Image: NASA/JPL-Caltech (Pale Blue Dot Revisited, PIA23645), cropped and resized.
- Licence: NASA media is generally not copyrighted (NASA media usage guidelines); credit required.
- Source page: https://science.nasa.gov/photojournal/pale-blue-dot-revisited/
- Original file: https://images-assets.nasa.gov/image/PIA23645/PIA23645~orig.jpg (5230×5175),
  via NASA Image Library API (images-api.nasa.gov), downloaded 2026-12-15.
- Changes: centre-cropped to 1200×630 (cover) / 1200×900 (article), converted to WebP.
  The zoom simulation crops the same article image in-canvas; no pixels are altered.
Embedded / IoT images — sources and licences
============================================

1) embedded-iot-cover.webp (1200 × 630)
---------------------------------------
Title: ESP32-C3 with Traffic Light Module from Above
Description: An ESP32-C3 microcontroller plugged into a breadboard alongside
             an LED module that looks like a traffic light, viewed from above.
Creator / credit: DavesCodeMusings (own work)
Licence: CC0 1.0 Universal Public Domain Dedication
Licence URL: https://creativecommons.org/publicdomain/zero/1.0/
Source page: https://commons.wikimedia.org/wiki/File:ESP32-C3_with_Traffic_Light_Module_from_Above.jpg
Original file: https://upload.wikimedia.org/wikipedia/commons/3/3d/ESP32-C3_with_Traffic_Light_Module_from_Above.jpg
Original size: 5208 × 3476 px

Licence verified via the Wikimedia Commons API (imageinfo / extmetadata):
LicenseShortName = CC0; AttributionRequired = false.
Credit is given here voluntarily even though CC0 does not require it.

Changes made: downloaded locally (not hotlinked), cropped to a 1200 × 630
cover ratio, resized, given mild contrast/colour/sharpening adjustments, and
converted to WebP. No AI-generated imagery was used.

Suggested credit line if shown with the cover:
Photo: DavesCodeMusings, CC0, via Wikimedia Commons.

2) embedded-iot-diagram.svg
---------------------------
Original diagram created for this project (sensor → microcontroller →
gateway → cloud → app). It contains no third-party or AI-generated imagery
and no external fonts or linked assets, so no external credit is required.

## explainable-ai-xai

### cover/diagram: `assets/images/explainable-ai-black-box-vs-glass-box.svg` (1200×630)

- Original diagram for LearnWithAbid (black box vs glass box with feature contributions).
- Credit line: Original diagram for LearnWithAbid.

### article: `assets/images/explainable-ai-gradcam.webp` (800×850)

- Real diagram, not AI-generated: "CAM and Grad-CAM example" from Wikimedia Commons.
- Credit line: Image: TomMarine (Grad-CAM/CAM), architecture by Guo et al., CC BY 4.0, via Wikimedia Commons (resized and converted to WebP).
- Licence: CC BY 4.0.
- Source page: https://commons.wikimedia.org/wiki/File:CAM_and_Grad-CAM_example.png
- Changes: resized, converted to WebP.

## css-animations

### figure: `assets/images/css-animations-easing.svg` (1200×675)

- Original diagram for LearnWithAbid (not AI-generated, not a photograph): easing curves for
  linear, ease, ease-in-out and easeOutBounce plotted from the CSS timing-function definitions.
- Credit line: Source: Original diagram for LearnWithAbid.
- Licence: original work for this site.

## federated-learning

### diagram: `assets/images/federated-learning-process.webp` (906×435)

- Real diagram, not AI-generated: "Federated learning process in central orchestrator case"
  by Jeromemetronome (2019), four steps: server chooses model, transmits to nodes,
  nodes train locally, server pools results into one global model.
- Credit line: Jeromemetronome, Wikimedia Commons, CC BY-SA 4.0 (converted to WebP).
- Licence: CC BY-SA 4.0 — https://creativecommons.org/licenses/by-sa/4.0
- Source page: https://commons.wikimedia.org/wiki/File:Federated_learning_process_central_case.png
- Original file: https://upload.wikimedia.org/wikipedia/commons/e/e2/Federated_learning_process_central_case.png (906×435, 73 KB)
- Changes: converted PNG → WebP (quality 82), no crop, no text changes.
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata: CC BY-SA 4.0,
  attribution required) 2026-12-15.

---

# Image sources — Microprocessor vs Microcontroller (LearnWithAbid)

No AI-generated images and no hotlinking. Both cover photographs are real photos
downloaded locally from Wikimedia Commons after verifying author, licence and source
URL via the Commons API (`imageinfo` / `extmetadata`) on 2026-12-15. Changes made to
each licensed photo are stated below and must stay with the credit line in the article.

## Cover composite

Files (all in `assets/images/`):

- `microprocessor-vs-microcontroller-cover.webp` — 1200×630, 59296 bytes
- `microprocessor-vs-microcontroller-cover-800.webp` — 800×420, 29258 bytes
- `microprocessor-vs-microcontroller-cover-640.webp` — 640×336, 20316 bytes

- Alt: Side by side — an Intel Core i7 microprocessor chip labelled "Microprocessor,
  CPU only" and a black ATmega328P microcontroller chip labelled "Microcontroller,
  a whole computer on one chip", with a "vs" badge between them
- Caption: A microprocessor is just the CPU. A microcontroller is a whole small
  computer on one chip.
- Credit line (use verbatim in the article): Cover photos: Jacek Halicki, CC BY-SA 4.0,
  and oomlout, CC BY-SA 2.0, via Wikimedia Commons (both cropped and resized, combined
  into a labelled composite).
- Changes (composite as a whole): the two photos were cropped, resized, placed side by
  side on a cream background in white panels, given "MICROPROCESSOR" / "MICROCONTROLLER"
  labels, sub-labels and a "vs" badge, and converted to WebP (quality 82). The 800 px
  and 640 px files are resized copies of the same 1200×630 composite.
- Licence note: this labelled composite is an adaptation of two ShareAlike photos.
  Keep both attributions and licence links with it; the composite is shared under
  CC BY-SA 4.0 (the CC BY-SA 2.0 photo permits distribution of adaptations under a
  later version of the licence).

### Left photo — microprocessor (Intel Core i7-12700KF)

- Author: Jacek Halicki (own work)
- Licence: CC BY-SA 4.0 — https://creativecommons.org/licenses/by-sa/4.0
- Source page: https://commons.wikimedia.org/wiki/File:2023_Intel_Core_i7_12700KF_(5).jpg
- Original file: https://upload.wikimedia.org/wikipedia/commons/1/1c/2023_Intel_Core_i7_12700KF_%285%29.jpg (4591×2775)
- Description on Commons: "Intel Core i7 12700KF"
- Changes: cropped to the top-view chip only (the original also shows the underside
  next to it), resized, placed in the left panel of the composite, converted to WebP.
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15.
  Attribution required: yes.

### Right photo — microcontroller (ATmega328P-PU)

- Author: oomlout
- Credit on Commons: Flickr: ATMEGA328 - IC-ATM328-01
- Licence: CC BY-SA 2.0 — https://creativecommons.org/licenses/by-sa/2.0
- Source page: https://commons.wikimedia.org/wiki/File:ATMEGA328P-PU.jpg
- Original file: https://upload.wikimedia.org/wikipedia/commons/0/0c/ATMEGA328P-PU.jpg (2214×1476)
- Description on Commons: "ATmega328P-PU."
- Changes: cropped to trim the white background around the chip, resized, placed in
  the right panel of the composite, converted to WebP. The chip itself is unaltered.
- Provenance: Wikimedia Commons, verified via Commons API (extmetadata) 2026-12-15.
  Attribution required: yes.

## Diagram

File: `assets/images/microprocessor-vs-microcontroller-diagram.svg` — 1200×720 viewBox,
7582 bytes, editable SVG.

- Alt: Diagram — left, a microprocessor CPU connected over a system bus to external
  RAM, ROM, I/O ports and separate timer/ADC/UART chips; right, a microcontroller
  single chip containing CPU, RAM, ROM, timers, GPIO and ADC
- Caption: The same job, two ways: a microprocessor needs helper chips around it,
  a microcontroller already has them inside.
- Credit line: Original diagram for LearnWithAbid.
- Author: LearnWithAbid (original, drawn for this article)
- Licence: Original work — site owner's own diagram
- Changes: drawn from scratch as SVG in a cream/teal palette; labelled
  "Original diagram for LearnWithAbid" in the image. Not copied or traced from any
  source figure.
