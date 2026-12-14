# CDE validation: seaad_as_cde.csv

84 cases, 21 columns; 21 of 82 CDE fields found (0 via header aliases).

- **Required fields complete and valid:** 5 of 12
- **Readiness (required fields):** 42%   **(priority-1 fields):** 40%   **(all fields):** 23%
- **Problems:** 450 (243 auto-fixable, 0 cross-field inconsistencies)

Readiness = mean over fields of the share of cases with a valid value. Row-level problems are in cde_issues.csv (keep local).

| field | priority | required | in file | filled | invalid | auto-fixable |
|---|---|---|---|---|---|---|
| Subject/Participant ID | 1 | required | **no** | 0/84 | 0 | 0 |
| Brain bank identifier | 1 | required | yes | 84/84 | 0 | 0 |
| Sex assigned at birth | 1 | required | yes | 84/84 | 0 | 84 |
| Age at death | 1 | required | yes | 84/84 | 0 | 0 |
| Primary neurodegenerative diagnosis (clinical) | 3 | required | **no** | 0/84 | 0 | 0 |
| Primary neurodegenerative diagnosis (autopsy) | 3 | required | yes | 0/84 | 0 | 0 |
| Hemisphere | 3 | required | **no** | 0/84 | 0 | 0 |
| Slice orientation | 3 | required | **no** | 0/84 | 0 | 0 |
| The name of the institution where the data was collected | 3 | required | yes | 0/84 | 0 | 0 |
| Age at onset | 3 | required | **no** | 0/84 | 0 | 0 |
| List of histological stains applied to tissue section | 3 | required | yes | 84/84 | 0 | 0 |
| Brain Region Identifiers | 3 | required | yes | 84/84 | 0 | 0 |
| Postmortem interval (hours) | 1 | nullable | **no** | 0/84 | 0 | 0 |
| Whole brain weight (grams) | 1 | nullable | yes | 84/84 | 0 | 0 |
| Atherosclerosis of circle of Willis severity | 1 | nullable | **no** | 0/84 | 0 | 0 |
| NIA-AA Alzheimer's disease neuropathologic change (ABC score) | 1 | nullable | yes | 84/84 | 0 | 75 |
| Parenchymal atherosclerosis severity | 1 | nullable | **no** | 0/84 | 0 | 0 |
| Cerebral amyloid angiopathy (leptomeningeal) severity | 1 | nullable | **no** | 0/84 | 0 | 0 |
| Infarcts and lacunes | 1 | nullable | **no** | 0/84 | 0 | 0 |
| Microinfarcts | 1 | nullable | **no** | 0/84 | 0 | 0 |
| Hemorrhages | 1 | nullable | **no** | 0/84 | 0 | 0 |
| Arteriolosclerosis severity | 1 | nullable | yes | 84/84 | 0 | 84 |
| Hippocampal sclerosis | 1 | nullable | **no** | 0/84 | 0 | 0 |
| Full autopsy - first major finding | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Full autopsy - second major finding | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Full autopsy - third major finding | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Full autopsy - fourth major finding | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Whole slide scanner manufacturer | 2 | nullable | yes | 84/84 | 0 | 0 |
| Whole slide scanner model | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Scanning objective magnification | 2 | nullable | yes | 84/84 | 0 | 0 |
| Banked frozen brain available | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Banked frozen cerebellum/DNA sample available | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Formalin/paraformaldehyde-fixed brain available | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Paraffin-embedded blocks available | 2 | nullable | **no** | 0/84 | 0 | 0 |
| Date of birth | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Ethnicity | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Race category | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Number of years of education | 3 | nullable | yes | 84/84 | 0 | 0 |
| Initial cognition | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Movement disorder status | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Cause of death | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Genetic screen performed? | 3 | nullable | **no** | 0/84 | 0 | 0 |
| APOE genotype from NACC neuropathology data | 3 | nullable | yes | 84/84 | 0 | 0 |
| genotyping chip platform or array type used for genetic analysis | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Histological or immunohistochemical stains applied or observed | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Laboratory or institution that performed the sequencing analysis | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Date of death as registered in the assessments database | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Date the brain tissue was received by the brain bank | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Date fixed tissue blocks were processed by the brain bank | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Date histological staining completed by the brain bank | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Date of fixed dissection by the brain bank | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Date of primary histological review by the brain bank | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Date when the neuropathological diagnosis report was issued by the brain bank | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Marital status | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Indicates whether seizures were present as an early symptom | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Maternal dementia diagnosis status | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Father's dementia diagnosis status | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Diagnosis of a sibling | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Thickness of the tissue slice in microns (µm) | 3 | nullable | **no** | 0/84 | 0 | 0 |
| List of other case identifiers that may be associated with the case | 3 | nullable | **no** | 0/84 | 0 | 0 |
| UDS Dementia Status | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Highest level of educational attainment completed by participant | 3 | nullable | yes | 84/84 | 0 | 0 |
| Dementia at death? | 3 | nullable | yes | 84/84 | 0 | 0 |
| Braak Tangle stage | 3 | nullable | yes | 84/84 | 0 | 0 |
| Braak LB stage | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Thal phase: Amyloid beta | 3 | nullable | yes | 84/84 | 0 | 0 |
| McKeith | 3 | nullable | yes | 84/84 | 39 | 0 |
| Substantia nigra neuronal loss | 3 | nullable | **no** | 0/84 | 0 | 0 |
| Cerebral infarcts indicator | 3 | nullable | **no** | 0/84 | 0 | 0 |
| NIA-AA A criteria (pathological) | 3 | nullable | **no** | 0/84 | 0 | 0 |
| NIA-AA B criteria (pathological) | 3 | nullable | **no** | 0/84 | 0 | 0 |
| NIA-AA C criteria (pathological) | 3 | nullable | yes | 84/84 | 0 | 0 |
| Half brain (formalin fixed) brain weight (grams) | - | nullable | **no** | 0/84 | 0 | 0 |
| LATE TDP-43 Score | - | nullable | yes | 84/84 | 0 | 0 |
| Argyrophilc grain pathology (AGD) Score | - | nullable | **no** | 0/84 | 0 | 0 |
| ARTAG Extent | - | nullable | **no** | 0/84 | 0 | 0 |
| Cerebral amyloid angiopathy (any) | - | nullable | **no** | 0/84 | 0 | 0 |
| Cerebral amyloid angiopathy (parenchymal) severity | - | nullable | **no** | 0/84 | 0 | 0 |
| Microbleeds | - | nullable | **no** | 0/84 | 0 | 0 |
| USSLBD Stage | - | nullable | **no** | 0/84 | 0 | 0 |
| Type of dementia diagnosed in biological mother | 3 | conditional | **no** | 0/84 | 0 | 0 |
| Type of dementia diagnosis for father | 3 | conditional | **no** | 0/84 | 0 | 0 |

## Problem types

| field | problem | cases |
|---|---|---|
| Arteriolosclerosis severity | case/spacing (fixable) | 84 |
| Primary neurodegenerative diagnosis (autopsy) | required value missing | 84 |
| The name of the institution where the data was collected | required value missing | 84 |
| Sex assigned at birth | case/spacing (fixable) | 84 |
| NIA-AA Alzheimer's disease neuropathologic change (ABC score) | case/spacing (fixable) | 75 |
| McKeith | not an allowed value | 39 |
