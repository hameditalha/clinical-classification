# Data review: rare-disease clinical case notes

_Generated 2026-12-09 by `python -m src.review.make_report`._


**Processed data**: train rows: 45,550, val rows: 5,044, eval rows: 6,915, train diseases: 1,393, categories: 26, eval diseases: 1,012, eval diseases unseen in train: 26, eval rows unseen disease: 28, eval subset rows: 1,000


## 1. Raw file inspection

| file | rows | columns | duplicate rows | duplicate texts | texts with >1 label | disease names with encoding errors | notes changed by encoding fix (sample) |
|---|---|---|---|---|---|---|---|
| train | 50,594 | 8 | 0 | 0 | 0 | 0 | 0.0% |
| eval | 6,915 | 8 | 0 | 181 | 175 | 0 | 0.0% |

**Missing values: train**

| index | null | empty_string | null_% |
|---|---|---|---|
| text | 0 | 0 | 0.000 |
| disease | 0 | 0 | 0.000 |
| synonyms | 15,397 | 0 | 30.430 |
| icd10 | 5,004 | 0 | 9.890 |
| icd11 | 5,120 | 0 | 10.120 |
| omim | 17,974 | 0 | 35.530 |
| gard | 10,718 | 0 | 21.180 |
| umls | 125 | 0 | 0.250 |

**Missing values: eval**

| index | null | empty_string | null_% |
|---|---|---|---|
| text | 0 | 0 | 0.000 |
| disease | 0 | 0 | 0.000 |
| synonyms | 2,070 | 0 | 29.930 |
| icd10 | 680 | 0 | 9.830 |
| icd11 | 697 | 0 | 10.080 |
| omim | 2,378 | 0 | 34.390 |
| gard | 1,503 | 0 | 21.740 |
| umls | 18 | 0 | 0.260 |

## 2. Labels: diseases and categories

- **1,393 diseases** in training data; cases per disease: min 1, median 11, mean 36.3, max 810.
- The 10 most frequent diseases hold 10.6% of all training cases; 656 diseases (47%) have fewer than 10 cases.

**Diseases by number of training cases**

| cases per disease | diseases | train cases |
|---|---|---|
| 1 | 158 | 158 |
| 2-4 | 264 | 769 |
| 5-9 | 234 | 1,601 |
| 10-50 | 468 | 10,747 |
| 51-100 | 146 | 10,397 |
| >100 | 123 | 26,922 |

![long tail](long_tail.png)


**Step-1 categories (26)**: ICD-10 chapter, with the congenital chapter (Q) split into blocks; groups with < 5 diseases merged into 'Other'.

| category | diseases | train_cases | eval_cases |
|---|---|---|---|
| Neoplasms | 134 | 11,830 | 1,593 |
| Endocrine, nutritional & metabolic | 206 | 5,448 | 777 |
| Infectious & parasitic | 58 | 4,763 | 553 |
| Nervous system | 159 | 3,690 | 489 |
| Blood & immune disorders | 71 | 3,605 | 517 |
| Musculoskeletal & connective tissue | 55 | 3,017 | 415 |
| Congenital: circulatory system | 41 | 2,451 | 322 |
| Circulatory system | 33 | 2,288 | 285 |
| Congenital: multi-system syndromes | 139 | 2,011 | 316 |
| Congenital: musculoskeletal system | 87 | 1,431 | 231 |
| Congenital: skin & phakomatoses | 58 | 1,408 | 181 |
| Skin & subcutaneous tissue | 41 | 1,187 | 172 |
| Digestive system | 32 | 1,159 | 181 |
| Congenital: chromosomal abnormalities | 94 | 1,066 | 169 |
| Congenital: nervous system | 25 | 827 | 137 |
| Other | 9 | 821 | 94 |
| Eye & adnexa | 34 | 785 | 118 |
| Genitourinary system | 22 | 570 | 73 |
| Respiratory system | 14 | 559 | 83 |
| Injury & poisoning | 6 | 425 | 48 |
| Congenital: digestive system | 13 | 355 | 53 |
| Perinatal conditions | 16 | 333 | 38 |
| Congenital: respiratory system | 9 | 216 | 22 |
| Congenital: eye, ear, face & neck | 23 | 185 | 28 |
| Congenital: genital organs | 6 | 114 | 11 |
| Congenital: urinary system | 8 | 50 | 9 |

![categories](categories.png)

**ICD coverage (all diseases)**: category from ICD-10: 1,357; ICD-11 fallback: 43; manual ICD-10 mapping (no code in dataset): 19; still no code: 0; final 'Other' category: 9.

**Evaluation diseases not present in training**: 26 diseases, 28 eval cases (0.4%). No trained model can predict these; they count as errors and a 'seen-only' score is also reported.

| disease | category | n_eval |
|---|---|---|
| Achromatopsia | Eye & adnexa | 2 |
| Lethal Larsen-like syndrome | Congenital: musculoskeletal system | 2 |
| Achondrogenesis | Congenital: musculoskeletal system | 1 |
| Acro-renal-mandibular syndrome | Congenital: multi-system syndromes | 1 |
| Acromesomelic dysplasia, Grebe type | Congenital: musculoskeletal system | 1 |
| Branchio-oculo-facial syndrome | Congenital: eye, ear, face & neck | 1 |
| C syndrome | Congenital: multi-system syndromes | 1 |
| Congenital muscular dystrophy, Fukuyama type | Nervous system | 1 |
| Crisponi syndrome | Nervous system | 1 |
| 16p13.3 microduplication syndrome | Congenital: chromosomal abnormalities | 1 |
| Distal duplication 2q syndrome | Congenital: chromosomal abnormalities | 1 |
| Facial onset sensory and motor neuronopathy | Nervous system | 1 |
| Fibular aplasia-ectrodactyly syndrome | Congenital: musculoskeletal system | 1 |
| Familial dysautonomia | Nervous system | 1 |
| Hereditary motor and sensory neuropathy, Okinawa type | Nervous system | 1 |

## 3. Clinical note text

| split | notes | mean words | median | p95 | max | < 40 words |
|---|---|---|---|---|---|---|
| train | 45,550 | 353 | 278 | 882 | 9,610 | 1,437 |
| val | 5,044 | 348 | 278 | 878 | 2,360 | 156 |
| eval | 6,915 | 346 | 264 | 866 | 6,583 | 221 |

![note length](note_length.png)

BERT tokens (BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext, 2,000-note sample): median 373, p95 1220; **39% of notes exceed 512 tokens**, so v2 uses head+tail truncation (first 128 tokens + the end of the note).

**Very short notes** often carry little diagnostic signal (follow-up remarks, treatment details), which caps achievable accuracy. Eval examples (< 40 words):

- *Case 1: A 67-year-old female complained about persistent rash in her bilateral upper limbs for 2 mo.* -> **Polymyositis**
- *Written informed consent was obtained from the wife of the patient for the publication of this case report and any accompanying images.* -> **Cerebral arteriovenous malformation**
- *The patients were four-year-old monozygotic twin boys who had previously been healthy and had no family history of KD.* -> **Kawasaki disease**
- *Among those receiving AT, severe PI*Mmalton patients and PI*ZZ patients started therapy at a younger age (53.7 and 55.3 years-old, respectively) than moderate PI*Mmalton (65.3 years-old).* -> **Alpha-1-antitrypsin deficiency**
- *A chronological overview of the patient's clinical progression is represented in Figure 3 .* -> **Sarcoidosis**

**Most characteristic words per category** (mean TF-IDF; a sanity check that categories are separable from text):

| category | top terms |
|---|---|
| Neoplasms | tumor, mass, cells, chemotherapy, lesion, cell, biopsy, lymph |
| Endocrine, nutritional & metabolic | age, levels, patients, serum, mutation, gene, disease, clinical |
| Infectious & parasitic | fever, days, infection, positive, negative, admission, pcr, case |
| Nervous system | muscle, age, weakness, symptoms, mri, motor, brain, neurological |
| Blood & immune disorders | count, days, platelet, cell, negative, cells, level, levels |
| Musculoskeletal & connective tissue | anti, pain, negative, days, fever, symptoms, disease, skin |
| Congenital: circulatory system | artery, pulmonary, heart, cardiac, ventricular, coronary, aortic, echocardiography |
| Circulatory system | artery, aneurysm, ventricular, cardiac, angiography, heart, coronary, aortic |
| Congenital: multi-system syndromes | age, birth, parents, weight, height, mother, growth, born |
| Congenital: musculoskeletal system | age, bone, birth, parents, fractures, family, short, clinical |
| Congenital: skin & phakomatoses | skin, age, lesions, family, multiple, clinical, tumor, parents |
| Skin & subcutaneous tissue | skin, lesions, oral, topical, erythematous, anti, days, erosions |
| Digestive system | liver, hepatitis, aih, abdominal, hepatic, bilirubin, bile, levels |
| Congenital: chromosomal abnormalities | age, chromosome, karyotype, birth, parents, pregnancy, mother, gestation |
| Congenital: nervous system | age, microcephaly, circumference, head, birth, child, developmental, parents |
| Other | ventricular, cardiac, ecmo, heart, coronary, min, pressure, chest |
| Eye & adnexa | eye, visual, retinal, eyes, acuity, fundus, vision, oct |
| Genitourinary system | renal, proteinuria, serum, creatinine, urine, kidney, potassium, mmol |
| Respiratory system | lung, chest, respiratory, pulmonary, cough, oxygen, alveolar, dyspnea |
| Injury & poisoning | injury, tbi, accident, brain, fracture, hours, head, spinal |
| Congenital: digestive system | esophageal, birth, esophagus, diverticulum, abdominal, weight, atresia, tube |
| Perinatal conditions | age, fetal, insulin, pregnancy, weeks, infant, birth, gestation |
| Congenital: respiratory system | lung, chest, respiratory, pulmonary, pcd, lobe, situs, cough |
| Congenital: eye, ear, face & neck | eye, eyes, visual, acuity, corneal, fundus, anterior, age |
| Congenital: genital organs | uterus, pelvic, vaginal, vagina, inguinal, mrkh, karyotype, testis |
| Congenital: urinary system | renal, kidney, kidneys, age, liver, urinary, ultrasound, creatinine |

## 4. Leakage / overlap check (train vs val / eval)

| split | notes | exact duplicates of a train note | near-duplicates (cos >= 0.95) | near-dups with same disease | median nearest-train similarity |
|---|---|---|---|---|---|
| val | 5,044 | 1 | 6 | 2 | 0.274 |
| eval | 6,915 | 2,332 | 2,335 | 14 | 0.340 |

**2,335 eval notes (33.8%) have (almost) the same text as a training note, but only 14 of them carry the same disease label.** This is not leakage that inflates scores. It is label noise in the dataset: the same case text is attached to different, often unrelated, diseases. A model that learned the training label is scored wrong on these notes, which caps the achievable accuracy. Results are therefore reported on the full eval set **and** on a `clean` view that excludes these notes.