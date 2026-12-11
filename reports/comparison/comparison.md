# Model comparison: hierarchical rare-disease diagnosis

Systems: **v1** = TF-IDF + linear models, **v2** = fine-tuned BiomedBERT, **v3** = zero-shot open-source LLM (Qwen/Qwen2.5-7B-Instruct). *flat* = direct disease classifier (control); *hier* = category -> disease with soft routing; *hier-hard* = only diseases in the predicted category.

## A. Full evaluation set (v1 vs v2)

| index | n | Category acc (step 1) | Top-1 acc | Top-5 acc | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|---|
| v1-flat | 6915.000 | 0.607 | 0.423 | 0.702 | 0.278 | 0.410 |
| v1-hier | 6915.000 | 0.615 | 0.385 | 0.687 | 0.268 | 0.380 |
| v1-hier-hard | 6915.000 | 0.615 | 0.371 | 0.531 | 0.258 | 0.365 |
| v2-flat | 6915.000 | 0.686 | 0.471 | 0.738 | 0.348 | 0.463 |
| v2-hier | 6915.000 | 0.673 | 0.460 | 0.721 | 0.325 | 0.448 |
| v2-hier-hard | 6915.000 | 0.673 | 0.453 | 0.608 | 0.316 | 0.440 |

Robustness views:

| index | Top-1 (seen diseases only) | Top-1 (clean: train-overlap notes removed) |
|---|---|---|
| v1-flat | 0.425 | 0.604 |
| v1-hier | 0.387 | 0.567 |
| v1-hier-hard | 0.373 | 0.547 |
| v2-flat | 0.473 | 0.652 |
| v2-hier | 0.461 | 0.631 |
| v2-hier-hard | 0.454 | 0.620 |

## B. Fixed 1000-note subset (v1 vs v2 vs v3)

| index | n | Category acc (step 1) | Top-1 acc | Top-5 acc | Macro-F1 | Weighted-F1 |
|---|---|---|---|---|---|---|
| v1-flat | 1000.000 | 0.581 | 0.426 | 0.726 | 0.340 | 0.412 |
| v1-hier | 1000.000 | 0.602 | 0.381 | 0.706 | 0.307 | 0.372 |
| v1-hier-hard | 1000.000 | 0.602 | 0.372 | 0.534 | 0.293 | 0.359 |
| v2-flat | 1000.000 | 0.679 | 0.489 | 0.765 | 0.428 | 0.482 |
| v2-hier | 1000.000 | 0.657 | 0.457 | 0.760 | 0.393 | 0.446 |
| v2-hier-hard | 1000.000 | 0.657 | 0.447 | 0.606 | 0.380 | 0.435 |
| v3-llm | 1000.000 | 0.368 | 0.223 | 0.290 | 0.199 | 0.238 |

v3 answers that could not be mapped to a dataset disease: 1.9% (counted as wrong).

![subset metrics](subset_metrics.png)

## Error decomposition (subset)

Is the Top-1 error caused by step 1 (wrong category) or step 2 (right category, wrong disease)?

| index | correct | wrong_category | right_category_wrong_disease |
|---|---|---|---|
| v1-flat | 0.426 | 0.370 | 0.204 |
| v1-hier | 0.381 | 0.406 | 0.213 |
| v1-hier-hard | 0.372 | 0.398 | 0.230 |
| v2-flat | 0.489 | 0.325 | 0.186 |
| v2-hier | 0.457 | 0.338 | 0.205 |
| v2-hier-hard | 0.447 | 0.343 | 0.210 |
| v3-llm | 0.223 | 0.591 | 0.186 |

![errors](error_decomposition.png)

## Long tail (subset): Top-1 accuracy by training frequency of the true disease

| index | unseen (n=3) | tail (<10) (n=53) | mid (10-100) (n=421) | head (>100) (n=523) |
|---|---|---|---|---|
| v1-flat | 0.000 | 0.075 | 0.385 | 0.497 |
| v1-hier | 0.000 | 0.132 | 0.306 | 0.468 |
| v1-hier-hard | 0.000 | 0.113 | 0.292 | 0.465 |
| v2-flat | 0.000 | 0.264 | 0.439 | 0.554 |
| v2-hier | 0.000 | 0.264 | 0.401 | 0.524 |
| v2-hier-hard | 0.000 | 0.208 | 0.399 | 0.512 |
| v3-llm | 0.000 | 0.151 | 0.192 | 0.256 |

![long tail](long_tail_accuracy.png)

## Qualitative examples: where the models disagree

**Only v1-hier correct**: 51 notes. Examples:

- *A 70-year-old male came to the hospital with fracture of the left femur. X-ray of the left femur showed a lytic lesion in the subtrochanteric region. Laboratory investigations revealed hemoglobin level of 10.2 g/dL, white blood cell count of 8200/microL, blood urea of 21 mg/dL, creatinine of 1.1 mg/...*  
  true: **Plasmacytoma**; v2-hier: Multiple myeloma; v3-llm: Multiple myeloma
- *The patient was the firstborn child of a healthy non-consanguineous couple with an unremarkable family history. Prenatal ultrasound revealed a femur length in the lower centiles. Childbirth was induced at 41+3 gestational weeks; she weighed 2945 gr, her length was 46.5 cm, her occipitofrontal circum...*  
  true: **Rubinstein-Taybi syndrome**; v2-hier: Cartilage-hair hypoplasia; v3-llm: Cornelia de Lange syndrome
- *The second case was that of a male in his late 50s who was referred to us for edema of the lower extremities that had persisted for 2 months and elevated Scr level for 2 weeks. He had received three shots of Sinovac-CoronaVac vaccine and developed COVID-19 3 months before the edema. Major abnormalit...*  
  true: **Congenital anomaly of hepatic vein**; v2-hier: Pauci-immune glomerulonephritis; v3-llm: Amyotrophic lateral sclerosis

**Only v2-hier correct**: 104 notes. Examples:

- *An immunocompetent man in his 70s was seen in a rheumatological outpatient clinic at a Danish regional hospital. He was previously diagnosed with type 2 diabetes, atrial flutter, chronic obstructive lung disease and chronic myelomonocytic leukaemia; all comorbidities were well treated. One year prev...*  
  true: **Lyme disease**; v1-hier: Pyoderma gangrenosum; v3-llm: Behçet disease
- *In 1946, Herbut and Watson reported a 60-year-old man who presented with jaundice and abdominal distension due to widely metastatic colonic carcinoma; at autopsy, there were multiple polypoid masses of metastatic tumor growth in the common hepatic duct, resulting in dilatation of the proximal biliar...*  
  true: **Cholangiocarcinoma**; v1-hier: Reynolds syndrome; v3-llm: Carcinoma of gallbladder and extrahepatic biliary tract
- *A previously well 44-year-old female presented with acute lower limb numbness and weakness of 1-day duration. Prior to this, she suffered from back pain for 2 weeks that gradually progressed to pain in both hips as well. There were no complaints of urinary or bowel incontinence. She did not experien...*  
  true: **Osteosarcoma**; v1-hier: Skeletal Ewing sarcoma; v3-llm: Skeletal Ewing sarcoma

**Only v3-llm correct**: 42 notes. Examples:

- *Case 2: In March 2019, a 74 year-old woman presented at a rheumatologic clinic for diffuse pains associated with joints swelling leading to the diagnosis of articular chondrocalcinosis. In the context of osteo-articular pains, a SPEP was performed revealing hypogammaglobulinemia at 2,7 g/L. sFLC-kap...*  
  true: **Waldenström macroglobulinemia**; v1-hier: Non-amyloid monoclonal immunoglobulin deposition disease; v2-hier: Non-amyloid monoclonal immunoglobulin deposition disease
- *A 40-year-old patient presented to the emergency department with complaints of chest pain, fatigue, and palpitations, persisting for 3 days. This presentation followed the development of an upper respiratory tract infection 6 days prior, which had escalated to a fever. The peak body temperature reac...*  
  true: **Catecholaminergic polymorphic ventricular tachycardia**; v1-hier: Cardiogenic shock; v2-hier: Tako-Tsubo cardiomyopathy
- *A 65-year-old Egyptian woman with a history of type 2 diabetes, hypertension, primary hypothyroidism, and class-III obesity presented acutely to the emergency room (ER) with an intractable headache and blurred vision. She had also recently experienced a worsening of her diabetes control despite bein...*  
  true: **Acromegaly**; v1-hier: Prolactinoma; v2-hier: Prolactinoma


**Caveats**: eval diseases that never occur in training count as errors for every model. v3 may have seen these case descriptions (or their source publications) during pre-training (possible contamination). v3 has no calibrated probabilities, so it is compared on accuracy/F1 only.