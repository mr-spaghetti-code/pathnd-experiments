# Weekend brief: how well do today's best AI models read brain tissue, straight out of the box?

*Two small experiments on SEA-AD brain slides, 5–6 December 2026. Draft for the 10,000 Brains board.*

## Why we did this

The 10,000 Brains project will digitise a very large number of brain-tissue slides. One open question is how much work it will take to get useful information out of those images.

Building a custom AI model for each question is slow and expensive. We wanted to see how far we can get with general-purpose AI models used **as they come, with no training on our data**. That gives us a baseline. If off-the-shelf models already do well, we can spend our effort elsewhere. If they fail, we learn where custom work is really needed.

We tried two kinds of off-the-shelf AI:

1. **A frontier AI model (Fable 5.2) looking at slides the way a person would.** It pans and zooms through each slide and then gives a diagnosis-style score.
2. **"Image encoder" models**: public AI models that turn a picture into a list of numbers that summarises what is in it. Five were tested. Some were trained on medical tissue images and some on everyday photos. A very simple statistical model then learns from those numbers.

Everything ran on one local computer with one graphics card, using public SEA-AD data under our data use agreement. No patient-identifying information was used or shared.

## The data

SEA-AD is a public Alzheimer's disease study from the Allen Institute. We used 84 brain donors with slides from four brain regions. The slides came in two stain types: one shows **tau** (tangles), the other shows **amyloid** (plaques). Each donor already has expert scores. These are the standard Alzheimer's scores pathologists use:
- **Braak stage (0–6):** how far tau tangles have spread through the brain.
- **CERAD score (0–3):** how many amyloid plaques there are.
- **Amyloid spread:** whether amyloid has reached the memory areas of the brain.

---

## Project 1 — "NeuroStage": can a frontier AI score Alzheimer's slides like a pathologist?

**What we did.** We built a simple slide viewer the AI can control, letting it look at an overview and then zoom in where it chooses. For each donor, the AI looked at four slides and gave its scores.

We made it a fair test:
- **Blinded.** The AI could see only the images, never the answers or any donor information. A software "gate" blocked everything else, and we checked afterwards that all 10,186 image requests went only to the slides the AI was meant to see.
- **Held-out donors.** We set aside 74 donors whose answers were never looked at while we were setting up the test.
- **Repeated readings.** For 20 donors, the AI read the slides a second time without being told, so we could check its consistency.
- **Fair comparisons.** We compared the AI with always guessing the most common answer, and with a model trained on the expert lab measurements that come with this dataset.

In total there were 198 AI readings, all completed.

**What we found.**

| Task | How the AI did |
|---|---|
| **Amyloid spread** | **95% correct.** As good as the trained model, and clearly better than guessing. |
| **CERAD (plaque amount)** | **Only borderline better than a sensible guess.** It reliably tells "no plaques" from "some plaques". But it struggles to tell "some" from "many", and tends to over-score. |
| **Braak (tau spread)** | **Not yet better than guessing the most common stage.** It puts donors in roughly the right order from mild to severe, but scores them about half a stage too low on average. |
| **Consistency** | When it read the same donor twice, it gave the same score 88% of the time, and never differed by more than one step. |

**In plain words:** with no training at all, the AI reliably notices whether amyloid is there and where it has spread. It is not yet reliable at the finer grading pathologists do, especially for tau. Its mistakes are *consistent*, such as always reading tau a bit low. That is encouraging, because consistent mistakes can usually be fixed with clearer instructions or a simple correction.

**Caveats.**
- During the study the AI had access to an "advisor" (a second AI copy reviewing its work). We are now running a smaller follow-up without the advisor, to measure the AI on its own.
- One correction was tested only on the same donors it was built from, so it is not counted as a result.
- 74 donors is a small sample. These are early results, not clinical-grade.

---

## Project 2 — Which public image-encoder model works best on brain tissue?

**What we did.** We cut 672 slides from all 84 donors into small image tiles. Each tile was run through five public AI image models, plus two "dumb" baselines (colour only, and random numbers) to check that the task isn't trivially easy. For each question we trained a very simple model on the numbers, always testing on donors it had never seen.

**What we found.**
- **Which brain region is this slide from?** The best models were **96% correct**, against 25% by chance. Medical-tissue models did slightly better than everyday-photo models, but all did well. *Caveat:* the regions were mostly scanned at different times, and the scan date alone predicts the region about 85% of the time. So part of this score reflects scanning batches, not anatomy.
- **Which cortical layer is this small tile from?** This is much harder. The best model was **65% correct**, against 20% by chance.
- **Braak stage from the tau slides:** with a little training, the best model in this run (**Midnight**, a public pathology model) was off by **0.43 stages on average**. Guessing is off by 0.86. It also beat the colour-only baseline, and the scan date carries no Braak information, so it is reading real tau patterns. On the same donors it was clearly more accurate than the frontier AI from Project 1 (0.39 vs 0.62). *Caveat:* with only 84 donors, the top encoder models are too close to rank reliably.
- **Amyloid scores (CERAD, amyloid spread):** here the image models did **no better than the colour-only baseline**. Amyloid amount is mostly a matter of how much stain is on the slide, which colour alone captures. On amyloid spread, the frontier AI from Project 1 clearly beat every image model (95% correct; the image models did no better than guessing). On CERAD the two were roughly tied.
- **Follow-up attempts to squeeze out more:** a smarter way of combining the tiles (an attention model) and using more tiles per slide did not improve any score. With 84 labelled donors, the limit is the amount of labelled data, not the method.
- **Overall ranking:** Midnight and NeuroFM (both pathology-specific) came out on top, with general-purpose models close behind. The clearest gap is on the cortical-layer task, where NeuroFM beat every other model.

**In plain words:** public image models already capture a lot of meaningful brain-tissue structure. With a small amount of training they give a useful tau score cheaply, on one computer, in hours. For amyloid they add little beyond measuring stain colour.

---

## What the two projects tell us together

1. **Off-the-shelf AI is a strong starting point.** Without building anything custom, we can automatically identify brain regions, detect amyloid and its spread, and estimate tau stage reasonably well.
2. **The two approaches are good at different things.** The image encoders, with a little training, are best for tau staging. The frontier AI, with no training at all, is best for judging where amyloid has spread, and it explains its reasoning in words. A combination is likely the best route.
3. **Getting good data matters more than the model.** Most of the effort went into the basics: making the slides viewable, aligning the labels, and designing a fair test. That infrastructure is reusable for 10,000 Brains.

## Possible next steps

- **Run the no-advisor check** (set up and ready, but it needs a fresh session) to measure the frontier AI fairly on its own.
- **Improve the instructions** given to the frontier AI to fix its known mistakes: tau read too low, and plaques over-scored. Then re-test it on fresh donors.
- **Try a combination:** an image-encoder model scores tau, the frontier AI judges amyloid spread, and the frontier AI takes a closer look at uncertain cases.
- **Adapt an image model to brain tissue:** keep training an existing public model on our own unlabelled brain slides (a few days on one GPU), then re-test it on this benchmark. If it works, a consortium-scale version trained on 10,000 Brains slides could become a shared asset.
- **Test on other brain banks** in the consortium (Mount Sinai, UCL, Newcastle), once we have access, to see whether the results hold on slides prepared differently.
- **Connect to the Path-ND quality-check pipeline**, so poor-quality slides are filtered out before scoring.
- **Expert review:** ask a neuropathologist to look at a sample of the AI's readings and explanations.

## Cost and effort

- **Frontier AI:** about 3–8 minutes per donor per stain. 198 readings fit into one weekend, though we ran into the subscription's usage limit and had to pause once.
- **Image encoders:** all 672 slides were processed in a few hours on a single graphics card.
- **No cloud computing or new purchases were needed.**
