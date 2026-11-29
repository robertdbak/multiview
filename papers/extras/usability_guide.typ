// Standalone Practical Guide (`usability_guide.typ` -> `usability_guide.pdf`):
// "Using Imperfect Views in Practice"
//
// Build figures & PDF:
//   python3 extras/usability_figures/generate_usability_figures.py
//   typst compile --root . extras/usability_guide.typ extras/usability_guide.pdf

#import "lib.typ": conf, thm, title-banner, accent

#let tbl = (..args) => align(center, text(size: 8.25pt, table(..args)))

#show link: set text(fill: rgb("#1d4ed8"))
#show link: underline

#show: conf.with(
  title: "Using Imperfect Views in Practice",
  author: ("Robert Bąk", "Gemini Carbon"),
  margin: (x: 1.88cm, y: 1.42cm),
  size: 9.55pt,
  leading: 0.51em,
  h1: (0.44em, 0.15em),
  h2: (0.30em, 0.10em),
)

#title-banner(
  main-title: [Using Imperfect Views in Practice],
  subtitle: [How co-observing three or more noisy streams upgrades accuracy, unlocks standalone sensors, and stops false alarms],
  tagline: [Robert Bąk (#link("mailto:robert_d_bak@pm.me")[`robert_d_bak@pm.me`]), Gemini Carbon · November 2026 \ practical companion (`VitalDB`, `OSSL/NeoSpectra`, `AirQualityUCI`, and open language models)],
)


#v(0.22em)
#block(
  stroke: (left: 2.2pt + accent),
  fill: rgb("#f6f8fc"),
  inset: (x: 9pt, y: 6.0pt),
  radius: (right: 2pt),
  width: 100%,
)[
  *What this document is about.* When a single sensor, instrument, or software model looks at a complex system on its own, there is no way to tell how much of its output is real signal and how much is its own private noise. When *three or more different views* watch the same system at the same time — and fail for different physical reasons — comparing them pairwise separates what they genuinely share from each device's private clutter, without needing a reference standard during calibration. All mathematical proofs live in the companion algebra paper. Here we skip the derivations entirely and focus on practical usability: *what data you need, what improves on real hardware and software, how to set it up step by step, and where not to use it*.
]

= Lead Case Study: Upgrading Hospital Patient Monitors (`VitalDB`) <sec-vitaldb>

Tracking beat-by-beat blood pressure in surgery or intensive care usually forces an unpleasant choice. Threading an invasive catheter into a patient's radial artery gives crisp readings in `mmHg`, but risks infection and arterial injury — so general hospital wards, recovery rooms, and ambulances rely on non-invasive monitors instead (`ECG` chest leads, fingertip optical `PPG` clips, breathing-tube capnography, and forehead `EEG`).

Those non-invasive monitors create three everyday headaches:
1. *Most of the raw signal is device clutter:* Breathing effort, finger motion, skin tone, muscle tension, and lead contact account for *`35%` to `90%`* of raw variance depending on the monitor. Standard data-compression methods (`PCA`) lock onto whichever monitor is loudest rather than what reflects blood pressure.
2. *Unplugging monitors breaks multi-sensor models:* A model trained on a full four-monitor operating-room cart degrades by *`2×` to `3×`* the moment three monitors are unplugged for ward use.
3. *Single-sensor glitches flood the room with false alarms:* When a surgeon touches an electrocautery knife, the `ECG` trace spikes wildly; standard multi-channel predictors blow up and bedside threshold alarms ring on *`100%`* of glitches.

== From Which Data <sec-vitaldb-data>

We use public operating-room recordings from #link("https://physionet.org/content/vitaldb/1.0.0/")[`VitalDB` (PhysioNet, CC BY 4.0)] (#link("https://vitaldb.net/dataset/")[portal & API]; #link("https://doi.org/10.1038/s41597-022-01411-5")[Lee et al., *Sci. Data* 2022]) covering *`1,022` synchronized `6`-second windows* (stepped every `3` seconds) across *`13` surgical patients* — *`10` reference patients* (`937` windows, roughly `47` minutes total) to calibrate the system, and *`3` completely unseen patients* (`85` windows) to test it cold with zero per-patient adjustment:
- *Chest electrical view (`ECG`, `8` summary features):* heart rate, beat-to-beat variability, waveform sharpness, and three frequency bands.
- *Fingertip optical view (`PPG` finger clip + `SpO2`, `10` features):* average pulse wave shape, peak timing, pulse-slope percentiles, and blood oxygen.
- *Breathing-tube gas view (`Capno` + airway ventilation, `7` features):* exhaled `CO₂` level, breathing duty cycle, respiratory frequency bands, and minute ventilation.
- *Forehead electrical view (`EEG` / `BIS` strip, `7` features):* five standard brainwave frequency bands, anaesthetic depth index, and spectral edge.
- *Arterial catheter reference (`4` blood-pressure targets in `mmHg`):* Mean, Systolic, Diastolic, and Pulse Pressure — *never* shown during view calibration, used once on the `10` reference patients to attach `mmHg` units, and held back on the `3` test patients strictly to score accuracy.

== How It Works Without Equations <sec-vitaldb-how>

1. *Letting different physics clean each other:* Finger-clip light scatter, breathing-tube gas levels, chest electrodes, and forehead strips glitch for unrelated reasons. Comparing them pairwise on the `10` reference patients immediately reveals that *`90.3%` of the breathing-tube trace* and *`63.3%` of the forehead trace* is private clutter, whereas `PPG` (`40.5%` clutter) and `ECG` (`34.5%` clutter) carry cleaner cardiovascular signal. Where `ECG` and `PPG` share heart-rate timing quirks, the calibration check automatically groups them together so they cannot double-count their vote.
2. *Attaching `mmHg` units once:* Once the shared cardiovascular signal is isolated, a single linear lookup table on the `10` reference patients translates that clean signal into `mmHg`. New patients need *no* catheter and *no* cuff recalibration.
3. *Using any subset of monitors at the bedside:* Because each monitor's reliability is stored separately, the hospital can run all four monitors together in the operating room *or* unplug three of them and leave a single pre-calibrated `PPG` finger clip on a general ward (`40` basic multiplications per reading) with zero retraining.
4. *Telling a patient crisis apart from a loose lead:* When two or more monitors are plugged in, the system checks whether the monitors are moving *together* (a real blood-pressure shift) or *fighting each other* (one sensor spiking while the rest stay calm). When electrocautery hits `ECG`, the disagreement detector mutes `ECG` on those seconds automatically and keeps tracking blood pressure from the remaining three monitors.

#figure(
  image("usability_figures/fig1_vitaldb_walkthrough.svg", width: 100%),
  caption: [
    *Testing on `3` unseen surgical patients (`VitalDB`) with zero per-patient calibration.*
    *(A)* Systolic blood pressure during `22` surgical electrocautery spikes on `ECG` (pink): standard `32`-channel regression explodes (`84.5 mmHg` error) and `PCA` drifts (`28.6 mmHg`), while the calibrated `4`-view suite mutes the glitching lead on the fly (`12.5` clean / `12.1 mmHg` cautery error; shaded uncertainty band).
    *(B)* Cross-view disagreement catches all `22/22` cautery spikes cleanly, cutting false crisis alarms on stable patients from `100%` to `5.3%`.
    *(C)* After unplugging `ECG`, `Capno`, and `EEG`, a solo pre-calibrated `PPG` finger clip (`8.05 mmHg` Pulse Pressure error) still beats `32`-channel regression (`14.15 mmHg`).
    *(D)* One calibration sharpens readings smoothly from a solo finger clip (`8.6×`) to a ward pair (`14.7×`) to the full `4`-view OR suite (`23.1×`).
    *(E)* Roughly `30` minutes (`600` windows) of reference-cohort data reaches near-peak accuracy (`11.99 mmHg`).
  ],
) <fig-vitaldb>

== How It Helps in Practice <sec-vitaldb-gains>

#tbl(
  columns: (2.30fr, 0.95fr, 0.80fr, 0.80fr, 0.80fr, 0.85fr, 1.30fr),
  inset: (x: 4.0pt, y: 2.3pt),
  align: (left, center, center, center, center, center, center),
  table.header(
    [Setup on *3 Unseen Surgical Patients* (`0` Per-Patient Calib.)],
    [Active Gear],
    [Mean BP],
    [Systolic],
    [Diastolic],
    [Pulse Pr.],
    [*Overall / Cautery Error*],
  ),
  [4-Monitor `PCA` Baseline],                         [`4` monitors], [`18.94`], [`16.74`], [`20.40`], [`10.04`], [`16.53` / `24.54 mmHg`],
  [Standard 32-Channel Regression],                   [`4` monitors], [`11.30`], [`16.69`], [`9.97`],  [`14.15`], [`13.03` / *`66.34 mmHg`*],
  [4-Monitor Regression w/ 3 Monitors Unplugged],     [`PPG` clip],   [—],       [—],       [—],       [—],       [*`2.0×–3.2×` error jump*],
  [*Calibrated Full Operating-Room Suite*],           [`4` monitors], [`12.10`], [*`12.50`*], [`13.00`], [`9.39`], [*`11.75` / `12.25 mmHg`*],
  [*Calibrated Solo `PPG` Finger Clip (Ward Mode)*],  [`PPG` clip],   [`15.51`], [`16.20`], [`15.02`], [*`8.05`*], [*`13.70 mmHg` _(solo)_*],
)

- *Makes the top-end operating-room suite more accurate:* Downweighting the noisy breathing and forehead channels cuts overall blood-pressure error by *`29%`* below 4-monitor `PCA` (`16.53 → 11.75 mmHg`) and Systolic error by *`25%`* below 32-channel regression (`16.69 → 12.50 mmHg`).
- *Turns a basic finger clip into a calibrated ward monitor:* Unplugging the three expensive monitors leaves a standalone `PPG` clip (`13.70 mmHg` overall error, `8.05 mmHg` Pulse Pressure error) that beats 4-monitor `PCA` on new patients without needing an arterial line or cuff recalibration.
- *Eliminates electrocautery ruin and `95%` of false alarms:* During `ECG` cautery bursts, blood-pressure error stays flat (`12.25 mmHg` instead of `66.34 mmHg`) and false crisis alarms drop from *`100%` to `5.3%`*.

= Three More Real-World Problems It Solves <sec-companions>

The exact same workflow solves practical bottlenecks in field sensors, environmental networks, and large software models (@fig-benchmarks).

== Catching "Cloned-Sensor" Voting Traps & Muddy Windows in Soil Probes (`NeoSpectra`) <sec-soil>

- *The practical problem:* Testing farm soil (`Organic Carbon`, `Clay`, `Cation Exchange`, `pH`) in a wet chemistry lab takes days of acid digestion. Optical spectrometers are instant, but benchtop lab rigs (`3,302` wavelengths across visible, mid-infrared, and near-infrared) are too bulky for the field, handheld `MEMS` chips (`61` channels) suffer heavy grain-roughness scatter (`45%–58%` private clutter), mud smears on optical windows ruin readings, and bundling *multiple cheap `MEMS` chips from the same factory batch* creates a hidden voting trap.
- *From which data:* Two public field archives from the #link("https://docs.soilspectroscopy.org")[Open Soil Spectral Library (`OSSL`, CC BY 4.0)] and the #link("https://doi.org/10.5281/zenodo.13122321")[SoilSpec4GG `NeoSpectra` Handheld NIR Library (Zenodo v1.2)] (#link("https://doi.org/10.1016/j.dib.2024.111229")[Partida et al., *Data in Brief* 2025]): *`1,058` soils across `770` geographic sites* scanned on benchtop mid-infrared, benchtop near-infrared, plus *four identical handheld `NeoSpectra` `MEMS` chips*, and *`136` soils across `98` sites* (`74` calibration sites → `24` completely unseen test farms) with wet-lab nutrient assays.
- *How it helps:*
  - *Fixes the cloned-sensor trap (`R²: 0.339 → 0.704`):* Because the four handheld `MEMS` chips come from the same wafer design, they make the *same* stray-light mistakes. Naive fusion treats them as four independent votes, outvoting the benchtop mid-infrared instrument 4-to-1 and cutting unseen-farm accuracy in half (`R² = 0.339`, @fig-benchmarks B). The calibration audit spots their shared errors automatically and groups the four clones into a single vote, restoring *`R² = 0.704`*.
  - *Upgrades both the lab bench and the handheld field probe:* Calibrated 3-instrument fusion reaches *`R² = 0.697`* on unseen farms (vs. `0.371` for `PCA` and `0.580` for Ridge regression), while unplugging the lab spectrometers leaves a *solo `61`-channel handheld `MEMS` probe* (`R² = 0.589`) that beats the full `3,302`-channel benchtop `PCA` and Ridge baselines with zero local soil samples.
  - *Survives muddy optical windows:* When mud smears one sensor window, Ridge regression collapses (`R² = −19.2`) and standard anomaly detectors ring `100%` false soil alarms; cross-view disagreement catches `10/10` fouled scans (`0%` false alarms) and switches to the clean windows (`R² = 0.711`).

#figure(
  image("usability_figures/fig2_cross_domain_benchmarks.svg", width: 100%),
  caption: [
    *Practical payoffs on real environmental and agricultural sensor networks.*
    *(A)* `AirQualityUCI` street-canyon gas sensors tested `10–12` months after a `2`-week spring reference-van co-location (`0` recalibration): standard `18`-channel regression drifts badly in winter inversions and explodes during siloxane chip-poisoning spikes (`5.12` clean / `14.69 µg/m³` poisoned benzene error), while the calibrated `4`-view array stays locked onto the reference gas chromatograph (`2.01` clean / `2.00 µg/m³` poisoned error).
    *(B)* Soil nutrient probes across `24` unseen farms: grouping `4×` cloned `MEMS` chips fixes the clone voting trap (`R²: 0.339 → 0.704`), and a solo pre-calibrated handheld `MEMS` probe (`0.589`) beats `3,302`-channel lab `PCA` (`0.371`) and Ridge (`0.580`).
    *(C)* Free accuracy gains from unattended background hours on `AirQualityUCI`: keeping the `2`-week reference-van calibration fixed while passively logging *unlabeled* street-canyon hours (even when the reference station is turned off) steadily lowers next-year multi-gas error.
  ],
) <fig-benchmarks>

== Surviving Winter Drift & Reference-Station Downtime in Urban Gas Sensors (`AirQualityUCI`) <sec-air>

- *The practical problem:* Certified city air-quality stations (gas chromatographs for carcinogenic benzene `C₆H₆`, infrared/chemiluminescence analyzers for `CO`, `NOₓ`, `NO₂`) are expensive and go offline nightly for purge and maintenance. Cheap metal-oxide gas chips (`3` to `6` channels each) are typically calibrated by parking a reference van beside them for just `2` weeks in spring — and then drift badly `10` months later when winter temperature inversions arrive, or trigger false hazmat alarms when silicone vapors ("siloxanes") poison one chip.
- *From which data:* `9,357` hourly street-canyon measurements from the #link("https://archive.ics.uci.edu/dataset/360/air+quality")[UCI Air Quality Dataset (`AirQualityUCI`, CC BY 4.0)] (#link("https://doi.org/10.24432/C59K5F")[DOI: `10.24432/C59K5F`], De Vito et al., *Sens. Actuators B* 2008; March 2004 – April 2005) across three distinct metal-oxide chip families (`SnO₂/In₂O₃`, `TiO₂`, dual `WO₃`) plus temperature/humidity (`ThermoHygro`). Calibration uses `6,890` background sensor hours in `2004` (*including `1,888` hours — `27.4%` — when the reference analyzer was offline*), only *`2` weeks (`280` hours)* of spring reference-van gas readings, and tests `10–12` months later across `14` unseen `2005` winter/spring weeks (`1,898` hours).
- *How it helps:*
  - *Prevents `2.5×` winter drift:* Unlabeled calibration across the `2004` background stream discovers that *`95.8%`* of the temperature/humidity view is weather swing unrelated to pollution plumes. Filtering that clutter cuts next-winter benzene error *`2.55×`* below standard 18-channel regression (`5.12 → 2.01 µg/m³`, @fig-benchmarks A) and lowers 4-gas error by *`28%`* vs. `PCA`.
  - *Keeps learning while the reference van is gone:* Even though every individual chip has fewer channels (`3–6`) than the `7` underlying chemical/weather factors, combining views during the `6,890` unattended hours steadily sharpens next-year accuracy for free (@fig-benchmarks C) — and lets a *solo `3`-channel `TiO₂` badge* (`2.01 µg/m³` benzene, `0.534 mg/m³` `CO`) beat 18-channel regression `10` months later.
  - *Stops false hazmat alarms:* Siloxane poisoning spikes on one oxide chip are caught `100%` of the time, cutting false hazmat alerts from *`100%` to `0.28%`*.

== Upgrading Frozen Language Models Without Retraining (`0.135B` to `123B`) <sec-llm>

- *The practical problem:* Retraining or fine-tuning a large `9B–123B` language model takes heavy GPU clusters and risks overwriting specialized factual memory, yet a single frozen model's internal activations are `67%` to `98%` model-specific formatting, tokenizer-split, and prompt-wrapper quirks.
- *From which data:* Word-aligned internal states across `11` open pretrained checkpoints hosted on #link("https://huggingface.co/models")[Hugging Face] (`SmolLM-135M` up to `Mistral-Large-123B`, `4,416` prose words) and live runs on three frozen models from different labs (`Qwen3.5-9B`, `MiniCPM5-2B`, `LFM3-1.7B`) across `320` multi-style scenarios, `350` public #link("https://www.wikipedia.org")[Wikipedia] passages, and `16` hard factual tests.
- *How it helps:*
  - *Two tiny laptop models calibrate a giant:* Because the core structure shared across models is compact, comparing `Mistral-Large-123B` against two tiny models (`135M` + `0.5B`, `~1.3 GB` total) isolates the giant's shared core with *`99.94%`* agreement against using `27B + 72B` partners.
  - *Tiny sidecar file upgrades frozen models live:* Saving a `289 KB` lookup file alongside untouched `Qwen3.5-9B` weights (`0` training steps) improves unseen-text fluency (`−1.61%` perplexity) while keeping *`100%`* of hard factual answers intact, boosts agreement with an unseen 4th model (`+6.9%` to `+11.8%` on the `2B`/`1.7B` partners), and lets a 4-way classifier trained on one model run *zero-label* on another (`88.8%` `9B → 2B`, `85.0%` `1.7B → 9B`).

= How to Use It on Your Own System (Four Plain Steps) <sec-recipe>

#tbl(
  columns: (1.35fr, 1.75fr, 1.35fr, 1.50fr, 1.50fr),
  inset: (x: 4.0pt, y: 2.2pt),
  align: (left, left, center, center, center),
  table.header(
    [Domain & Public Dataset],
    [Co-Observed Views Used],
    [Clutter Found],
    [Full-System Upgrade],
    [Solo Sensor & Fault Catch],
  ),
  [*Hospital* (#link("https://physionet.org/content/vitaldb/1.0.0/")[`VitalDB`])], [`ECG`, `PPG` clip, `Capno`, `EEG` (`13` patients)], [`35%–90%`], [`11.75 mmHg` (`−29%` vs `PCA`)], [Solo `PPG` `13.70 mmHg` · `100%` catch],
  [*Soil* (#link("https://doi.org/10.5281/zenodo.13122321")[`OSSL/NeoSpectra`])], [`VisNIR`, `MIR`, `NIR`, `4× MEMS` (`868` sites)], [`45%–58%`], [`R² = 0.697` (`0.339 → 0.704` clones)], [Solo `MEMS` `R² = 0.589` · `100%` catch],
  [*Gas* (#link("https://archive.ics.uci.edu/dataset/360/air+quality")[`AirQualityUCI`])], [`SnO₂/In₂O₃`, `TiO₂`, `2× WO₃`, `T/RH` (`1` yr)], [`16%–96%`], [`2.55×` lower winter benzene err.], [Solo `TiO₂` beats `18`-ch · `100%` catch],
  [*LLMs* (#link("https://huggingface.co/models")[`HF` + `Wiki`])], [`9B`/`123B` + `2` small models from diff. labs], [`67%–98%`], [`99.94%` match · `9B` `PPL −1.61%`], [`88.8%` / `85.0%` `0`-label transfer],
)

#thm([Four-Step Practical Setup])[
  1. *Collect synchronized readings from at least `3` genuinely different views:* Record the same patients, samples, hours, or text prompts across at least three streams whose *glitches come from different physical or software causes* (for example: optical + electrical + gas, or three models trained by different teams). Keep test patients, test farms, or future seasons completely separate from your calibration batch. Do *not* run `PCA` beforehand, and do *not* subtract per-patient or per-site averages if between-patient or between-farm differences are part of what you need to measure.
  2. *Let the audit group duplicate sensors together:* If your rig includes four chips from the same wafer or two leads sharing timing quirks, do not throw them away and do not treat them as independent votes. Run the pairwise residual check so correlated sensors get bundled into *one combined view* — as long as *`3` or more independent groups* remain, calibration stays exact.
  3. *Calibrate on background data first, then attach human units if needed:* Run calibration on all available co-observed streams (even hours or samples where no lab reference was running) to lock in each view's clutter filter. If you only need anomaly detection or sensor-to-sensor translation, you are done. If you want outputs in physical units (`mmHg`, `wt%`, `µg/m³`), match the cleaned state once against whatever smaller batch of reference readings you have (`~30` minutes of arterial-line data in `VitalDB`, or `2` weeks of a mobile van in `AirQualityUCI`).
  4. *Deploy on full rigs or cheap solo sensors, and split alarms in two:* Load the saved static lookup matrices onto your target hardware. On a single cheap sensor (`PPG` clip, handheld `MEMS`, `TiO₂` badge), it acts as a fast noise-cleaning filter (`< 250` multiplications per reading). Whenever *`2` or more* views remain plugged in, split alerts into *all-views-moving-together* (real crisis or regime change) vs. *one-view-jumping-alone* (sensor glitch — mute the faulty view automatically instead of ringing a false alarm).
]

= Rules of Thumb: Where It Works and Where Not to Overclaim <sec-guardrails>

Every formal limit proved in the companion algebra paper translates into a plain, honest boundary for real projects:

#tbl(
  columns: (1.55fr, 2.35fr, 2.55fr),
  inset: (x: 4.2pt, y: 2.3pt),
  align: (left, left, left),
  table.header(
    [Rule of Thumb],
    [Mistake to Avoid],
    [*What to Do Instead*],
  ),
  [*1. No magic units without a reference batch*],
  [Claiming unlabeled sensor comparison invents `"mmHg"`, `"pH"`, or named labels with *zero* reference measurements ever.],
  [Use unlabeled streams to clean noise and catch glitches (`0` labels needed), then use a *small one-time reference batch* whenever human units are required.],
  [*2. Three independent failure modes minimum*],
  [Using only `2` sensors, or thinking `6` identical chips from the same factory batch count as `6` independent views.],
  [Include at least `3` physically or architecturally distinct views. Remember that a *solo* deployed sensor keeps its noise filter, *not* live cross-sensor glitch voting.],
  [*3. Shared outside shifts look like real signal*],
  [Expecting calibration to erase something that pushes *all* sensors together (room weather, anaesthesia depth, shared internet myths).],
  [Include a view that tracks the shared factor (like temperature/humidity in `AirQualityUCI`) so the readout step can separate it; treat non-invasive tracking (`~12 mmHg`) as continuous triage, not an exact surgical catheter.],
  [*4. Cleaning noise does not invent missing senses*],
  [Expecting text-only models to know vocal pitch, letting tiny models erase a `123B` model's rare facts, or thinking longer calibration removes single-beat sensor static.],
  [Add a view that actually senses the missing channel (e.g. audio); keep live model filters away from specialist memory; remember *longer calibration* perfects the filter, while *more active sensors* quiet each live reading.],
)

= Public Datasets Used <sec-datasets>

All examples in this guide are backed by runnable code under `code/` (paths below are relative to the repository root). The sensor benchmark scripts take a `--data` path and do *not* download anything themselves — fetch the public datasets from the links below first.

- *Hospital patient monitoring (`VitalDB`, CC BY 4.0):* #link("https://physionet.org/content/vitaldb/1.0.0/")[physionet.org/content/vitaldb/1.0.0/] · #link("https://vitaldb.net/dataset/")[vitaldb.net/dataset/] · Lee et al., *Sci. Data* 9, 279 (2022), #link("https://doi.org/10.1038/s41597-022-01411-5")[doi:10.1038/s41597-022-01411-5]. Code: `code/packages/multiobserver/examples/verify_minimal_core_vitaldb.py`.
- *Soil spectroscopy (`OSSL` & SoilSpec4GG `NeoSpectra` v1.2, CC BY 4.0):* #link("https://doi.org/10.5281/zenodo.13122321")[doi:10.5281/zenodo.13122321] · #link("https://docs.soilspectroscopy.org")[docs.soilspectroscopy.org] · Partida et al., *Data in Brief* 58, 111229 (2025), #link("https://doi.org/10.1016/j.dib.2024.111229")[doi:10.1016/j.dib.2024.111229]. Code: `code/packages/multiobserver/examples/verify_minimal_core_soil_probes.py`.
- *Urban chemical gas sensing (`AirQualityUCI`, CC BY 4.0):* #link("https://archive.ics.uci.edu/dataset/360/air+quality")[archive.ics.uci.edu/dataset/360/air+quality] · #link("https://doi.org/10.24432/C59K5F")[doi:10.24432/C59K5F] (De Vito et al., *Sens. Actuators B* 2008). Code: `code/packages/multiobserver/examples/verify_minimal_core_air_chemical.py`.
- *Frozen language models & prose passages:* Open model checkpoints via #link("https://huggingface.co/models")[huggingface.co/models] (`SmolLM-135M`, `Qwen2.5-0.5B/72B`, `LFM3-1.7B`, `MiniCPM5-2B`, `Qwen3.5-9B`, `Gemma-3-27B`, `Mistral-Large-123B`) evaluated on public #link("https://www.wikipedia.org")[Wikipedia] text passages. Code: `code/packages/llm-cartography/`, `code/packages/observer-llm/`, and `code/packages/statedrive/`.
- *Reusable engine:* `code/packages/multiobserver/` (core package) and `code/packages/observer-lab/` (higher-level lab), with interactive & domain verifications under `code/packages/multiobserver/examples/`.
