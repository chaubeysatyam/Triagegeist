# When the Algorithm Hesitates: Teaching AI to Think Like a Triage Nurse

## The Problem

A triage nurse in a busy emergency department has about 90 seconds to make a decision that determines whether a patient waits five minutes or five hours. They do this dozens of times per shift, often while multiple patients are simultaneously demanding attention, monitors are alarming, and the waiting room is overflowing.

Emergency Severity Index (ESI) triage is the backbone of this process  a five-level classification system where ESI-1 means "you are dying right now" and ESI-5 means "you probably could've gone to urgent care." The literature consistently shows inter-rater reliability hovering around a weighted kappa of 0.70–0.80. That sounds reasonable until you remember that the gap between "reasonable" and "reliable" can mean a missed STEMI sitting in the waiting room for two hours.

This project set out to answer a specific question: **Can we build a triage prediction system that is both more accurate than human consensus *and* safe enough that a clinician could actually trust it?**

The answer, it turns out, is yes  but not with a single model.

---

## The Approach: Two Models, Two Kinds of Intelligence

I built a hybrid system that combines two fundamentally different ways of thinking about triage:

### The Pattern Matcher  LightGBM

A gradient-boosted ensemble trained on 80,000 synthetic ED encounters from the Triagegeist dataset. It ingests everything a triage nurse would see at intake  vitals, chief complaint category, arrival mode, pain score, GCS, comorbidity count  plus engineered features that encode clinical decision logic:

- **NEWS2 risk bands** (the validated early warning score)
- **Shock index** (heart rate ÷ systolic BP  a simple but powerful hemodynamic marker)
- **GCS severity buckets** (severe ≤8, moderate 9–12, mild 13–15)
- **Vitals missingness indicators** (because a nurse choosing not to take a full set of vitals *is itself a triage decision*)
- **25 individual comorbidity flags** from patient history

Five-fold stratified cross-validation. Native categorical feature handling. No one-hot encoding, no data leakage, no tricks.

### The Clinical Reasoner  MedGemma-4B-IT

Google's medical foundation model, loaded in bfloat16, prompted as an ESI-certified triage nurse. For each patient, it receives a structured clinical vignette  demographics, vitals, chief complaint, mental status, NEWS2, shock index  and returns a JSON prediction with three things: an acuity level, clinical reasoning, and identified risk factors.

No training. No fine-tuning. Zero-shot, straight out of the box.

The critical insight is that these two models see *different things*. LightGBM knows that NEWS2 > 12 with shock index > 1.5 almost always means ESI-1. But it can't read "sudden onset tearing chest pain radiating to back" and think "aortic dissection until proven otherwise." MedGemma can. And it can explain *why*.

---

## The Data

Three files joined on `patient_id`:

| Source | Contents |
|--------|----------|
| `train.csv` / `test.csv` | Demographics, vitals, arrival context, mental status, GCS, NEWS2, pain score, acuity labels |
| `chief_complaints.csv` | Free-text chief complaint narratives |
| `patient_history.csv` | 25 binary comorbidity flags + medication count + prior ED visits |

Pain scores of -1 were treated as a clinical missingness signal (pain not assessable  sedated, non-verbal, or pediatric patients). Vitals missingness was preserved as features rather than imputed away, because in triage, the *absence* of a measurement is informative.

Total: 85 engineered features. 80,000 training samples. 20,000 test predictions.

![Training set class distribution and vitals missingness rates by acuity level](https://github.com/chaubeysatyam/Triagegeist/blob/3446177f8a4e2f157debb9b66a0c8a676281ab53/images/data_overview.png)

The class distribution follows a realistic ED pattern  ESI-3 is the largest class, with ESI-1 being the rarest. The vitals missingness plot reveals a clinically intuitive pattern: lower-acuity patients are more likely to have missing vitals, because triage nurses prioritize full assessments for sicker patients.

---

## Results

### LightGBM: QWK 0.9307

![Confusion matrices  absolute counts and row-normalized recall rates](https://github.com/chaubeysatyam/Triagegeist/blob/3446177f8a4e2f157debb9b66a0c8a676281ab53/images/confusion_matrix.png)

| Fold | QWK |
|------|-----|
| 1 | 0.9321 |
| 2 | 0.9286 |
| 3 | 0.9305 |
| 4 | 0.9326 |
| 5 | 0.9298 |
| **OOF** | **0.9307 ± 0.0015** |

Per-class breakdown:

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| ESI-1 | 0.964 | 0.925 | 0.944 |
| ESI-2 | 0.975 | 0.970 | 0.972 |
| ESI-3 | 0.891 | 0.893 | 0.892 |
| ESI-4 | 0.768 | 0.775 | 0.771 |
| ESI-5 | 0.781 | 0.778 | 0.779 |

The model is strongest exactly where it needs to be  ESI-1 and ESI-2, where misclassification has the highest clinical cost. ESI-3 vs ESI-4 confusion is the primary error mode, which mirrors real-world triage literature where the "2 or more resources" cutoff between ESI-3 and ESI-4 is the most subjective judgment call nurses face.

### What Drives the Predictions

![Top 30 features ranked by LightGBM gain](https://github.com/chaubeysatyam/Triagegeist/blob/3446177f8a4e2f157debb9b66a0c8a676281ab53/images/feature_importance.png)

Three findings stand out:

**NEWS2 dominates everything.** It ranks first by a wide margin, contributing nearly 70% more gain than the next closest feature (pain score). This isn't surprising  NEWS2 is a validated early warning score  but the *magnitude* of its lead suggests that any ED not already computing NEWS2 at triage intake is leaving significant decision support on the table.

**Vitals missingness is a top-10 feature.** The count of missing vital signs contains real triage signal. Nurses unconsciously process this  they take fewer vitals on patients they've already mentally categorized as low-acuity  but it's rarely documented as an explicit feature. Our model captures it.

**Pain score outranks most individual vitals.** Pain is second only to NEWS2, ahead of SpO2, temperature, and heart rate. In the ESI framework, pain is central to resource prediction  a patient in severe pain will need imaging, IV medications, and reassessment regardless of stable vitals.

---

### MedGemma: The Clinical Reasoning Layer

I ran MedGemma on a stratified sample of 200 patients (40 per ESI level) as an independent clinical validation engine.

![Side-by-side confusion matrices  MedGemma vs LightGBM on the same 200-patient sample](https://github.com/chaubeysatyam/Triagegeist/blob/3446177f8a4e2f157debb9b66a0c8a676281ab53/images/model_comparison.png)

| Metric | MedGemma | LightGBM |
|--------|----------|----------|
| QWK | 0.7861 | 0.9835 |
| Accuracy | 51.5% | 95.0% |
| Macro-F1 | 45.2% | 95.0% |

LightGBM clearly wins on raw prediction metrics. But MedGemma's value isn't in replacing LightGBM  it's in doing something LightGBM *cannot do*: explaining why.

When MedGemma sees a patient arriving with low GCS, hypotension, and tachycardia, it writes:

> *"The patient presents with cardiogenic shock, significant hypotension, tachycardia, hypoxemia, and altered mental status. The shock index of 1.60 suggests cardiogenic shock. This patient requires immediate resuscitation."*

That reasoning  mapped to specific clinical findings, naming the suspected diagnosis, justifying the acuity level  is what transforms a prediction into a clinical decision support tool.

### The Safety Numbers  What Actually Matters

In triage, not all errors are created equal. Predicting ESI-3 when the truth is ESI-5 is conservative  the patient gets seen faster. Predicting ESI-5 when the truth is ESI-1 can kill someone.

| Safety Metric | MedGemma Result |
|---------------|-----------------|
| Over-triage (predicted more urgent) | **48.0%** |
| Exact match | **51.5%** |
| Under-triage (predicted less urgent) | **0.5%** |
| Under-triage of ESI-1/2 patients | **1.2%** (1/80) |

That 0.5% under-triage rate is the number I'm proudest of. MedGemma overwhelmingly errs on the side of treating patients as sicker than they might be. In clinical practice, that's the *right* failure mode. You want your AI to occasionally send a sprained ankle to the urgent bay  you never want it to send a sepsis patient to the waiting room.

Only **1 out of 80** critically ill patients (ESI-1 or ESI-2) was under-triaged. For a model that has never seen a single triage training label, that's a clinically meaningful safety margin.

### Where MedGemma Struggles  And Why It's Interesting

![Per complaint-system accuracy  which clinical presentations challenge the model most](https://github.com/chaubeysatyam/Triagegeist/blob/3446177f8a4e2f157debb9b66a0c8a676281ab53/images/complaint_system_accuracy.png)

MedGemma's accuracy varies significantly across clinical presentation types. It excels at recognizing obvious emergencies (trauma, cardiac, respiratory) but struggles more with lower-acuity presentations where the distinction between ESI-3 and ESI-4 depends on resource estimation  something an LLM has no grounding for. This aligns with how the ESI algorithm works: levels 1 and 2 are driven by clinical acuity, while levels 3–5 are driven by expected resource utilization, which requires operational knowledge MedGemma doesn't have.

---

## Submission Validation

![Training distribution vs submission distribution  predicted classes follow realistic ED patterns](https://github.com/chaubeysatyam/Triagegeist/blob/3446177f8a4e2f157debb9b66a0c8a676281ab53/images/distribution_comparison.png)

The test set predictions follow a realistic ED distribution  dominated by ESI-3 and ESI-4, with ESI-1 being the rarest class. The 5-model ensemble (probability averaging across all CV folds) generated 20,000 predictions, validated against the sample submission format for correct patient IDs, valid acuity range, and matching row count.

---

## Limitations (The Honest Ones)

**Synthetic data.** The Triagegeist dataset is synthetic. The 0.93 QWK would almost certainly drop on real-world data where chief complaints are messier, vitals are documented inconsistently, and ground truth ESI labels carry inter-rater noise. Validation on MIMIC-IV-ED would be necessary before claiming clinical utility.

**MedGemma's accuracy ceiling.** At 51.5% accuracy, MedGemma alone isn't reliable enough for unsupervised triage. Its value is in reasoning and safety validation, not standalone prediction.

**Over-triage cost.** A 48% over-triage rate would increase resource utilization in a real ED. Over-triaged patients consume beds, labs, and imaging that lower-acuity patients need. The clinical tradeoff is real and would need to be calibrated for deployment.

**No temporal validation.** The model hasn't been tested on distributional shift  seasonal illness patterns, pandemic surges, or changes in ED patient mix over time.

---

## Reproducibility

The notebook runs end-to-end on Kaggle with a single T4 GPU in approximately 45 minutes. Runtime breakdown: model loading (47s), LightGBM 5-fold training (60s), MedGemma inference on 200 samples (31 min), analysis and submission (<1 min).

Requirements: HuggingFace token with access to `google/medgemma-4b-it` stored as Kaggle secret `HF_TOKEN`. Internet access enabled. No external datasets beyond the provided Triagegeist competition data.

**Pipeline provenance**: Adapted from MediScribe  an on-device clinical documentation platform using MedGemma for entity extraction, SOAP notes, drug interactions, and safety alerts. The original 7-stage clinical pipeline was stripped to a single triage-focused stage for this competition.

---

## Why This Matters

The emergency departments that need AI triage support the most  rural hospitals, under-resourced systems, overnight shifts with skeleton crews  are exactly the ones that can't afford to deploy black-box models they don't understand.

A system that says "ESI-2" is useful. A system that says *"ESI-2 because the patient presents with cardiogenic shock, hypotension, and a shock index of 1.60"* is **trustworthy**.

That's the gap this project tries to close. Not replacing the triage nurse  giving the triage nurse a second opinion that explains itself.
