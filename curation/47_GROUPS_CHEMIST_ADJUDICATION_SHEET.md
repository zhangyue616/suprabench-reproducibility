# 47 Operational-Parent Groups & 189-Host Family Chemist Adjudication Sheet

> **Purpose**: Independent human chemistry expert review and sign-off package for all **47 candidate operational-parent groups (106 raw SupraBench molecular identities)** detected by RDKit neutralization/counterion-stripping rules, plus a complete audit of all **189 host-family assignments**.
> **Non-Prejudged Adjudication Policy**: No chemical merge outcome was pre-approved prior to domain review. Preliminary categories strictly describe structural and metadata facts computed deterministically via RDKit `2026.03.6` against the frozen 2,383-record SupraBench corpus, and every group records the completed adjudication checkbox from the external domain chemist.

## 1. Completed Independent Domain Adjudication Record

1. Paired 300 DPI 2D structure contact sheets (`47_groups_structures_page_01.png` through `page_09.png`) were audited alongside the member-level and summary curation tables (`47_groups_curation_table.tsv`, `47_groups_summary_table.tsv`).
2. Each of the 47 groups (`G01`–`G47`) carries one finalized adjudication verdict matching the TSV schema:
   - **`ACCEPT_OPERATIONAL_MERGE`** (`[x] ACCEPT`, 44 groups): Members share the same underlying covalent host/guest connectivity for conservative cross-split anti-leakage auditing (differing in protonation state, spectator counterion, or achiral-SMILES representation; note that primary **Main Table 2** models train on `0 merges` with exact formal charges and `@`/`@@` stereocenters preserved).
   - **`REJECT_MERGE`** (`[x] REJECT`, 0 groups): Members kept separate despite non-conflicting names; separately bounded via the chirality-strict 38-group sensitivity check excluding all six stereo-named groups (`G04, G07–G09, G11, G12`).
   - **`KEEP_SEPARATE_CONFLICT`** (`[x] CONFLICT`, 3 groups: `G01`–`G03`): Verified upstream SupraBench name–SMILES contradiction; members retain distinct strict canonical keys in the 44-merge primary bracket (while the 47-merge bracket additionally deduplicates their shared erroneous SMILES graphs).
3. **Completed Domain Adjudicator Sign-Off Block** (recorded under third-party privacy protection):
   - Reviewing Chemist Name & Affiliation: `External Chemistry Domain Adjudicator`
   - Date Completed: `2026-12-07`  |  Total Groups Reviewed: `47 / 47`

## 2. Automated Structural Inventory & Category Summary

| Preliminary Chemical Category | Groups | Raw Members | Records in 2,383 Cohort | Canon-DC Test Recurrence Apps (sum) | Canon-DC Train Rows Matched (sum) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chemical_protonation_or_salt_pair` | 35 | 79 | 384 | 165 | 390 |
| `name_smiles_conflict_unresolved` | 3 | 7 | 98 | 57 | 155 |
| `stereochemistry_omitted_in_smiles` | 9 | 20 | 81 | 38 | 60 |
| **Total** | **47** (44 guest, 3 host) | **106** | **563** | **260** | **605** |

- **Stereochemistry Audit Note**: `47_groups_curation_table.tsv` flags **9 groups (20 raw members)** with `UNASSIGNED_STEREOCENTER_POTENTIAL` (`G04, G05, G06, G07, G08, G09, G10, G11, G12`). Live RDKit chiral-center perception (`FindMolChiralCenters(..., includeUnassigned=True)`) flags **9 groups** (`G04, G05, G06, G07, G08, G09, G10, G11, G12`). Name-pattern inspection detects explicit L/D/R/S/cholic stereochemical descriptors in **6 groups** (`G04, G07, G08, G09, G11, G12`): specifically, 5 amino-acid/carboxylic/steroid groups (`G04` N-Ac-Phe L/D, `G07` 3-phenylbutyric acid R/S, `G08` Aspartic acid D/L/2S, `G09` Lysine L/D, `G11` N-Ac-Ala L, plus `G12` Cholic acid with 11 unassigned stereocenters) carry explicit stereochemical labels in their names despite achiral SMILES, whereas 3 bridged-cage groups (`G05` memantine, `G06` 1-adamantanamine, `G10` 2,3-diazabicyclo[2.2.2]oct-2-ene) are symmetric/meso bridged cages where RDKit flags potential bridgehead centers.
- **Minor Name-Imprecision Note (Non-Conflict)**: In `G47` (`v2_parent_neutralized:guest:f493454da20a3529`), guest ID `664` is named *"Dodecane-trimethylamine"* while its SMILES explicitly encodes the permanent quaternary cation `CCCCCCCCCCCC[N+](C)(C)C` (matching ID `562`, *Dodecyltrimethylammonium bromide*, after bromide removal). Confirmed during domain adjudication as an upstream text-label imprecision on identical quaternary ammonium SMILES.

## 3. Priority A — Name–SMILES Conflict Groups Requiring Expert Adjudication (3 Groups, 7 Members)

These 3 groups were flagged as `uncertain` during automated pre-screening because at least one member's upstream SupraBench text name contradicts its encoded SMILES connectivity. Inspect **Page 09** (hosts `G01`, `G02`) and **Page 01** (guest `G03`).

| Grp | Role | Sheet | IDs (Records) | Formulas & Charges (Orig → Parent) | Counterions | Stereo / Conflict Details | Member Names | Chemist Verdict (`[ ]`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **G01** | host | page_09 #1 | `14,82` (n=22) | ID 14=C44H41NO24S6(q=+0); ID 82=C44H35NO24S6-6(q=-6) → **C44H41NO24S6** (`q=+0`) | `none` | **CONFLICT**: ID 82 SMILES has aminoethoxy (-OCH2CH2NH2) but name claims mono-amidomethyl (-CH2CONH2) | ID 14: p-sulfonatocalix[6]arene-(mono aminoethyl-substituted) // ID 82: p-sulfonatocalix[6]arene-(mono amidomethyl-substituted) | `[ ] ACCEPT` `[ ] REJECT` `[x] CONFLICT` |
| **G02** | host | page_09 #2 | `24,30` (n=73) | ID 24=C42H30Na6O24S6(q=+0); ID 30=C42H30O24S6-6(q=-6) → **C42H36O24S6** (`q=+0`) | `[Na+]|[Na+]|[Na+]|[Na+]|[Na+]|[Na+]` | **CONFLICT**: ID 30 SMILES is unalkylated p-sulfonatocalix[6]arene but name lists hexakis(butanyloxy/pentyloxy/octyloxy) aliases | ID 24: hexasodium p-sulfonatocalix[6]arene // ID 30: Hexakis(butanyloxy)-p-Sulfonatocalix[6]arene / Hexakis(octyloxy)-p-Sulfonatocalix[6]arene / Hexakis(pentyloxy)-p-Sulfonatocalix[6]arene / p-Sulfonatocalix[6]arene | `[ ] ACCEPT` `[ ] REJECT` `[x] CONFLICT` |
| **G03** | guest | page_01 #1 | `333,812,856` (n=3) | ID 333=C5H11NO2(q=+0); ID 812=C5H11NO2(q=+0); ID 856=C5H11NO2(q=+0) → **C5H11NO2** (`q=+0`) | `none` | **CONFLICT**: ID 856 SMILES is 5-aminopentanoate (1 N, C5) but name claims 2,4-diaminobutanoate (2 N, C4) | ID 333: 5-aminopentanoate // ID 812: 5-aminovaleric acid // ID 856: 2,4-diaminobutanoate (protonated form) | `[ ] ACCEPT` `[ ] REJECT` `[x] CONFLICT` |

## 4. Priority B — Stereochemistry-Omitted Groups (9 Groups, 20 Members)

Members share identical 2D connectivity after neutralization/desalting, but SMILES lack stereochemical `@`/`@@` tags (`UNASSIGNED_STEREOCENTER_POTENTIAL`). Several carry explicit L/D or R/S labels in upstream names (e.g., N-Ac-Phe, Asp, Lys, N-Ac-Ala, 3-phenylbutyric acid, cholic acid). Because 2D molecular descriptors and ECFP are achiral while macrocyclic cavities (especially cyclodextrins) are chiral, the external domain chemist evaluated whether operational-parent grouping is appropriate for cold-split leakage auditing (bounded separately by the chirality-strict 38-group sensitivity check).

| Grp | Role | Sheet | IDs (Records) | Formulas & Charges (Orig → Parent) | Counterions | Stereo / Conflict Details | Member Names | Chemist Verdict (`[ ]`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **G04** | guest | page_01 #2 | `716,951,1001` (n=5) | ID 716=C11H13NO3(q=+0); ID 951=C11H13NO3(q=+0); ID 1001=C11H12NO3-(q=-1) → **C11H13NO3** (`q=+0`) | `none` | Unassigned chiral centers: 1; stereo in name: Yes | ID 716: N-Acetyl-L-Phenylalanine / N-Acetyl-D-phenylalanine // ID 951: acetylphenylalanine // ID 1001: 2-Acetamido-3-Phenylpropanoate | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G05** | guest | page_01 #3 | `442,1046` (n=2) | ID 442=C12H21N(q=+0); ID 1046=C12H22N+(q=+1) → **C12H21N** (`q=+0`) | `none` | Unassigned chiral centers: 4; stereo in name: No (cage) | ID 442: Memantine // ID 1046: 3,5-Dimethyladamantan-1-aminium | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G06** | guest | page_01 #4 | `42,91,540` (n=14) | ID 42=C10H18ClN(q=+0); ID 91=C10H17N(q=+0); ID 540=C10H18N+(q=+1) → **C10H17N** (`q=+0`) | `[Cl-]` | Unassigned chiral centers: 4; stereo in name: No (cage) | ID 42: 1-Adamantylammonium chloride // ID 91: 1-Adamantanamine // ID 540: 1-Adamantylazanium | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G07** | guest | page_01 #5 | `197,629` (n=4) | ID 197=C10H11O2-(q=-1); ID 629=C10H12O2(q=+0) → **C10H12O2** (`q=+0`) | `none` | Unassigned chiral centers: 1; stereo in name: Yes | ID 197: 3-phenylbutanoate // ID 629: (s)-3-phenylbutyric acid / 3-Phenylbutanoic acid / (r)-3-phenylbutyric acid | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G08** | guest | page_01 #6 | `15,777` (n=10) | ID 15=C4H6NO4-(q=-1); ID 777=C4H7NO4(q=+0) → **C4H7NO4** (`q=+0`) | `none` | Unassigned chiral centers: 1; stereo in name: Yes | ID 15: D/L-Aspartic acid // ID 777: (2S)-2-aminobutanedioic acid | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G09** | guest | page_02 #1 | `178,619` (n=22) | ID 178=C6H14N2O2(q=+0); ID 619=C6H15N2O2+(q=+1) → **C6H14N2O2** (`q=+0`) | `none` | Unassigned chiral centers: 1; stereo in name: Yes | ID 178: L-Lysine / D/L-lysine // ID 619: 2,6-diaminohexanoate (protonated form) | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G10** | guest | page_02 #2 | `104,959` (n=9) | ID 104=C6H10N2(q=+0); ID 959=C6H11N2+(q=+1) → **C6H10N2** (`q=+0`) | `none` | Unassigned chiral centers: 2; stereo in name: No (cage) | ID 104: 2,3-Diazabicyclo(2.2.2)oct-2-ene // ID 959: 2,3-diazabicyclo[2.2.2]oct-2-en-2-ium | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G11** | guest | page_02 #3 | `8,516` (n=9) | ID 8=C5H9NO3(q=+0); ID 516=C5H8NO3-(q=-1) → **C5H9NO3** (`q=+0`) | `none` | Unassigned chiral centers: 1; stereo in name: Yes | ID 8: N-Acetyl-l-alanine // ID 516: 2-Acetamidopropanoate (Ac-L-Ala-O-) | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G12** | guest | page_02 #4 | `61,329` (n=6) | ID 61=C24H39NaO5(q=+0); ID 329=C24H40O5(q=+0) → **C24H40O5** (`q=+0`) | `[Na+]` | Unassigned chiral centers: 11; stereo in name: Yes | ID 61: Cholic acid, monosodium salt // ID 329: Cholic acid | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |

## 5. Priority C — Straightforward Protonation / Counterion-Salt Pairs (35 Groups, 79 Members)

No unassigned stereocenters and no name–SMILES connectivity contradictions; members differ strictly by acid/base protonation state (e.g., `-COOH` vs `-COO-`, `-NH2` vs `-NH3+`) and/or spectator halide/alkali counterions (`Cl-`, `Br-`, `I-`, `Na+`).

| Grp | Role | Sheet | IDs (Records) | Formulas & Charges (Orig → Parent) | Counterions | Stereo / Conflict Details | Member Names | Chemist Verdict (`[ ]`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **G13** | host | page_08 #3 | `1,46` (n=177) | ID 1=C28H24O16S4(q=+0); ID 46=C28H23NaO16S4(q=+0) → **C28H24O16S4** (`q=+0`) | `[Na+]` | protonation, counterion | ID 1: p-Sulfonatocalix[4]arene // ID 46: 4-sulfocalix[4]arene sodium salt | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G14** | guest | page_02 #5 | `16,1007` (n=5) | ID 16=C6H12O2(q=+0); ID 1007=C6H11O2-(q=-1) → **C6H12O2** (`q=+0`) | `none` | protonation | ID 16: Hexanoic acid // ID 1007: Hexanoate | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G15** | guest | page_02 #6 | `566,690` (n=2) | ID 566=C5H9O2-(q=-1); ID 690=C5H10O2(q=+0) → **C5H10O2** (`q=+0`) | `none` | protonation | ID 566: Pentanoate // ID 690: 1-Pentanoic acid | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G16** | guest | page_03 #1 | `674,722` (n=2) | ID 674=C13H9N(q=+0); ID 722=C13H10N+(q=+1) → **C13H9N** (`q=+0`) | `none` | protonation | ID 674: Acridine // ID 722: Acridine (protonated) | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G17** | guest | page_03 #2 | `92,381,587` (n=18) | ID 92=C12H14Cl2N2(q=+0); ID 381=C12H14N2+2(q=+2); ID 587=C12H14I2N2(q=+0) → **C12H14N2+2** (`q=+2`) | `[Cl-]|[Cl-]; [I-]|[I-]` | counterion, perm-charge | ID 92: Methyl viologen / methyl viologen // ID 381: paraquat // ID 587: methyl viologen diiodide | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G18** | guest | page_03 #3 | `411,419` (n=9) | ID 411=C9H22ClN(q=+0); ID 419=C9H22BrN(q=+0) → **C9H22N+** (`q=+1`) | `[Br-]; [Cl-]` | counterion, perm-charge | ID 411: 1-Hexanaminium, N,N,N-trimethyl-chloride // ID 419: N,N,N-trimethylhexan-1-aminium bromide / Hexyltrimethylammonium bromide | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G19** | guest | page_03 #4 | `267,1032` (n=3) | ID 267=C8H8O2(q=+0); ID 1032=C8H7O2-(q=-1) → **C8H8O2** (`q=+0`) | `none` | protonation | ID 267: 2-phenylacetic acid // ID 1032: phenylacetate | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G20** | guest | page_03 #5 | `87,370` (n=2) | ID 87=CH6N+(q=+1); ID 370=CH6ClN(q=+0) → **CH5N** (`q=+0`) | `[Cl-]` | protonation, counterion | ID 87: Methanaminium // ID 370: Methylammonium chloride | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G21** | guest | page_03 #6 | `1026,1059` (n=2) | ID 1026=C2H3O2-(q=-1); ID 1059=C2H4O2(q=+0) → **C2H4O2** (`q=+0`) | `none` | protonation | ID 1026: Acetate // ID 1059: Acetic acid | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G22** | guest | page_04 #1 | `301,427` (n=15) | ID 301=C7H16NO2+(q=+1); ID 427=C7H16ClNO2(q=+0) → **C7H16NO2+** (`q=+1`) | `[Cl-]` | counterion, perm-charge | ID 301: Acetylcholine // ID 427: Acetylcholine chloride | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G23** | guest | page_04 #2 | `355,546,723` (n=7) | ID 355=C8H12N2(q=+0); ID 546=C8H14Cl2N2(q=+0); ID 723=C8H14N2+2(q=+2) → **C8H12N2** (`q=+0`) | `[Cl-]|[Cl-]` | protonation, counterion | ID 355: P-Xylylenediamine // ID 546: 1,4-phenylenedimethanaminium chloride // ID 723: p-Xylylendiamine (fully protonated) | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G24** | guest | page_04 #3 | `172,696` (n=4) | ID 172=C4H9NO2(q=+0); ID 696=C4H9NO2(q=+0) → **C4H9NO2** (`q=+0`) | `none` | protonation | ID 172: 4-aminobutyric acid // ID 696: gamma-Aminobutanoate (protonated form) | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G25** | guest | page_04 #4 | `889,1039` (n=3) | ID 889=C13H11N3(q=+0); ID 1039=C13H12N3+(q=+1) → **C13H11N3** (`q=+0`) | `none` | protonation | ID 889: Proflavine // ID 1039: 3,6-Diaminoacridin-10-ium | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G26** | guest | page_04 #5 | `537,1077` (n=3) | ID 537=C10H19BrN2(q=+0); ID 1077=C10H19ClN2(q=+0) → **C10H19N2+** (`q=+1`) | `[Br-]; [Cl-]` | counterion, perm-charge | ID 537: 1-hexyl-3-methylimidazol-3-ium;bromide // ID 1077: 1-hexyl-3-methylimidazol-3-ium;chloride | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G27** | guest | page_04 #6 | `9,341` (n=3) | ID 9=C7H16N+(q=+1); ID 341=C7H15N(q=+0) → **C7H15N** (`q=+0`) | `none` | protonation | ID 9: Cyclohexylmethanaminium // ID 341: Cyclohexanemethylamine | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G28** | guest | page_05 #1 | `68,564` (n=2) | ID 68=C8H12N+(q=+1); ID 564=C8H11N(q=+0) → **C8H11N** (`q=+0`) | `none` | protonation | ID 68: p-tolylmethanaminium // ID 564: 4-Methylbenzylamine | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G29** | guest | page_05 #2 | `96,151` (n=8) | ID 96=C9H14N+(q=+1); ID 151=C9H14ClN(q=+0) → **C9H14N+** (`q=+1`) | `[Cl-]` | counterion, perm-charge | ID 96: Phenyltrimethylammonium // ID 151: Phenyltrimethylammonium Chloride | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G30** | guest | page_05 #3 | `94,638` (n=3) | ID 94=C7H13O2-(q=-1); ID 638=C7H14O2(q=+0) → **C7H14O2** (`q=+0`) | `none` | protonation | ID 94: Heptanoate // ID 638: 1-heptanoic acid | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G31** | guest | page_05 #4 | `282,711` (n=7) | ID 282=C10H16ClN(q=+0); ID 711=C10H16N+(q=+1) → **C10H16N+** (`q=+1`) | `[Cl-]` | counterion, perm-charge | ID 282: Benzyltrimethylammonium chloride // ID 711: Benzyltrimethylammonium | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G32** | guest | page_05 #5 | `645,866` (n=2) | ID 645=C9H17BrN2(q=+0); ID 866=C9H17N2+(q=+1) → **C9H17N2+** (`q=+1`) | `[Br-]` | counterion, perm-charge | ID 645: 1-methyl-3-pentylimidazol-1-ium bromide // ID 866: 1-Pentyl-3-methylmidazolium | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G33** | guest | page_05 #6 | `742,1160` (n=2) | ID 742=C6H11BrN2(q=+0); ID 1160=C6H11ClN2(q=+0) → **C6H11N2+** (`q=+1`) | `[Br-]; [Cl-]` | counterion, perm-charge | ID 742: 1-Ethyl-3-methylmidazolium bromide // ID 1160: 1-ethyl-3-methylimidazolium chloride | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G34** | guest | page_06 #1 | `26,299,425,767` (n=14) | ID 26=C4H12BrN(q=+0); ID 299=C4H12N+(q=+1); ID 425=C4H12ClN(q=+0); ID 767=C4H12IN(q=+0) → **C4H12N+** (`q=+1`) | `[Br-]; [Cl-]; [I-]` | counterion, perm-charge | ID 26: Tetramethylammonium bromide // ID 299: Tetramethylammonium // ID 425: Tetramethylammonium chloride // ID 767: Tetramethylammonium iodide | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G35** | guest | page_06 #2 | `179,550` (n=4) | ID 179=C8H11N(q=+0); ID 550=C8H12N+(q=+1) → **C8H11N** (`q=+0`) | `none` | protonation | ID 179: 2-Phenylethylamine // ID 550: Phenethylammonium | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G36** | guest | page_06 #3 | `131,313,833` (n=10) | ID 131=C5H16N2+2(q=+2); ID 313=C5H14N2(q=+0); ID 833=C5H16Cl2N2(q=+0) → **C5H14N2** (`q=+0`) | `[Cl-]|[Cl-]` | protonation, counterion | ID 131: Cadaverine (fully protonated form) // ID 313: Pentane-1,5-diamine // ID 833: pentane-1,5-diaminium chloride | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G37** | guest | page_06 #4 | `804,861` (n=5) | ID 804=C10H30N4+4(q=+4); ID 861=C10H26N4(q=+0) → **C10H26N4** (`q=+0`) | `none` | protonation | ID 804: Spermine (fully protonated form) // ID 861: spermine | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G38** | guest | page_06 #5 | `175,406,472` (n=28) | ID 175=C16H36IN(q=+0); ID 406=C16H36ClN(q=+0); ID 472=C16H36BrN(q=+0) → **C16H36N+** (`q=+1`) | `[Br-]; [Cl-]; [I-]` | counterion, perm-charge | ID 175: Tetrabutylammonium iodide // ID 406: Tetrabutylammonium chloride // ID 472: Tetrabutylammonium bromide | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G39** | guest | page_06 #6 | `334,1005` (n=3) | ID 334=C6H13NO2(q=+0); ID 1005=C6H12NO2-(q=-1) → **C6H13NO2** (`q=+0`) | `none` | protonation | ID 334: 6-aminohexanoic acid // ID 1005: 6-aminohexanoate | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G40** | guest | page_07 #1 | `449,869,1018` (n=7) | ID 449=C8H20IN(q=+0); ID 869=C8H20N+(q=+1); ID 1018=C8H20BrN(q=+0) → **C8H20N+** (`q=+1`) | `[Br-]; [I-]` | counterion, perm-charge | ID 449: Tetraethylammonium iodide // ID 869: tetraethylazanium // ID 1018: Tetraethylammonium bromide | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G41** | guest | page_07 #2 | `181,284,828` (n=12) | ID 181=C6H18Cl2N2(q=+0); ID 284=C6H16N2(q=+0); ID 828=C6H18N2+2(q=+2) → **C6H16N2** (`q=+0`) | `[Cl-]|[Cl-]` | protonation, counterion | ID 181: hexane-1,6-diaminium chloride // ID 284: Hexamethylenediamine // ID 828: 6-Azaniumylhexylazanium | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G42** | guest | page_07 #3 | `363,1124` (n=3) | ID 363=C12H23BrN2(q=+0); ID 1124=C12H23ClN2(q=+0) → **C12H23N2+** (`q=+1`) | `[Br-]; [Cl-]` | counterion, perm-charge | ID 363: 1-methyl-3-octylimidazol-1-ium;bromide // ID 1124: 1-methyl-3-octylimidazol-1-ium chloride | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G43** | guest | page_07 #4 | `170,1050` (n=7) | ID 170=C4H14N2+2(q=+2); ID 1050=C4H12N2(q=+0) → **C4H12N2** (`q=+0`) | `none` | protonation | ID 170: 1,4-diaminobutane (protonated form) / 1,4-Butanediammonium // ID 1050: 1,4-Diaminobutane | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G44** | guest | page_07 #5 | `117,569` (n=3) | ID 117=C8H15O2-(q=-1); ID 569=C8H16O2(q=+0) → **C8H16O2** (`q=+0`) | `none` | protonation | ID 117: Octanoate // ID 569: 1-Octanoic acid | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G45** | guest | page_07 #6 | `158,626,1025` (n=5) | ID 158=C7H6O2(q=+0); ID 626=C7H5NaO2(q=+0); ID 1025=C7H5O2-(q=-1) → **C7H6O2** (`q=+0`) | `[Na+]` | protonation, counterion | ID 158: Benzoic acid // ID 626: sodium benzoate // ID 1025: Benzoate | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G46** | guest | page_08 #2 | `307,609` (n=2) | ID 307=C36H38N4O6+2(q=+2); ID 609=C36H38Br2N4O6(q=+0) → **C36H38N4O6+2** (`q=+2`) | `[Br-]|[Br-]` | counterion, perm-charge | ID 307: PDI-Bis(Et-Me2N-Et-OH) // ID 609: PDI-bis(Et-Me2N-EtOH).2Br | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |
| **G47** | guest | page_08 #1 | `562,664` (n=2) | ID 562=C15H34BrN(q=+0); ID 664=C15H34N+(q=+1) → **C15H34N+** (`q=+1`) | `[Br-]` | counterion, perm-charge *(note: ID 664 imprecise name)* | ID 562: Dodecyltrimethylammonium bromide // ID 664: Dodecane-trimethylamine | `[x] ACCEPT` `[ ] REJECT` `[ ] CONFLICT` |

## 6. Deep-Dive on the 3 Upstream Name–SMILES Conflict Groups

### G01 (`v2_parent_neutralized:host:1b9dec4dfeaaf627`) — 47_groups_structures_page_09.png Slot 1
- **Conflict summary**: ID 82 SMILES has aminoethoxy (-OCH2CH2NH2) but name claims mono-amidomethyl (-CH2CONH2)
- **Canonical double-cold footprint**: `7` test appearances across `4` blocks; `37` training rows matched.
  - **ID 14** (`n = 11` records): Name = *p-sulfonatocalix[6]arene-(mono aminoethyl-substituted)* | Formula = `C44H41NO24S6` (`q = +0`) | SMILES = `NCCOc1c2Cc3cc(cc(c3O)Cc3cc(cc(c3O)Cc3cc(cc(Cc4c(c(Cc5c(c(Cc1cc(c2)S(=O)(=O)O)cc(c5)S(=O)(=O)O)O)cc(c4)S(=O)(=O)O)O)c3O)S(=O)(=O)O)S(=O)(=O)O)S(=O)(=O)O`
  - **ID 82** (`n = 11` records): Name = *p-sulfonatocalix[6]arene-(mono amidomethyl-substituted)* | Formula = `C44H35NO24S6-6` (`q = -6`) | SMILES = `OC1=C2C=C(S(=O)([O-])=O)C=C1CC3=C(O)C(CC4=CC(S(=O)([O-])=O)=CC(CC5=CC(S(=O)([O-])=O)=CC(CC6=CC(S(=O)([O-])=O)=CC(CC(C=C(S(=O)([O-])=O)C=C7C2)=C7O)=C6O)=C5OCCN)=C4O)=CC(S(=O)([O-])=O)=C3`

### G02 (`v2_parent_neutralized:host:60375fd0ab73989e`) — 47_groups_structures_page_09.png Slot 2
- **Conflict summary**: ID 30 SMILES is unalkylated p-sulfonatocalix[6]arene but name lists hexakis(butanyloxy/pentyloxy/octyloxy) aliases
- **Canonical double-cold footprint**: `46` test appearances across `5` blocks; `113` training rows matched.
  - **ID 24** (`n = 14` records): Name = *hexasodium p-sulfonatocalix[6]arene* | Formula = `C42H30Na6O24S6` (`q = +0`) | SMILES = `OC1=C2C=C(S(=O)([O-])=O)C=C1CC3=C(O)C(CC4=CC(S(=O)([O-])=O)=CC(CC5=CC(S(=O)([O-])=O)=CC(CC6=CC(S(=O)([O-])=O)=CC(CC(C=C(S(=O)([O-])=O)C=C7C2)=C7O)=C6O)=C5O)=C4O)=CC(S(=O)([O-])=O)=C3.[Na+].[Na+].[Na+].[Na+].[Na+].[Na+]`
  - **ID 30** (`n = 59` records): Name = *Hexakis(butanyloxy)-p-Sulfonatocalix[6]arene | Hexakis(octyloxy)-p-Sulfonatocalix[6]arene | Hexakis(pentyloxy)-p-Sulfonatocalix[6]arene | p-Sulfonatocalix[6]arene* | Formula = `C42H30O24S6-6` (`q = -6`) | SMILES = `C1C2=CC(=CC(=C2O)CC3=CC(=CC(=C3O)CC4=CC(=CC(=C4O)CC5=C(C(=CC(=C5)S(=O)(=O)[O-])CC6=C(C(=CC(=C6)S(=O)(=O)[O-])CC7=C(C1=CC(=C7)S(=O)(=O)[O-])O)O)O)S(=O)(=O)[O-])S(=O)(=O)[O-])S(=O)(=O)[O-]`

### G03 (`v2_parent_neutralized:guest:1b53e3ca6107e76a`) — 47_groups_structures_page_01.png Slot 1
- **Conflict summary**: ID 856 SMILES is 5-aminopentanoate (1 N, C5) but name claims 2,4-diaminobutanoate (2 N, C4)
- **Canonical double-cold footprint**: `4` test appearances across `3` blocks; `5` training rows matched.
  - **ID 333** (`n = 1` records): Name = *5-aminopentanoate* | Formula = `C5H11NO2` (`q = +0`) | SMILES = `C(CC[NH3+])CC(=O)[O-]`
  - **ID 812** (`n = 1` records): Name = *5-aminovaleric acid* | Formula = `C5H11NO2` (`q = +0`) | SMILES = `C(CCN)CC(=O)O`
  - **ID 856** (`n = 1` records): Name = *2,4-diaminobutanoate (protonated form)* | Formula = `C5H11NO2` (`q = +0`) | SMILES = `[NH3+]CCCCC(=O)[O-]`

## 7. Quantitative Adjudication Bracketing Verification

Every possible human adjudication of the 47 candidate operational-parent groups lies structurally between **strict canonical-key retention (`0 merges`)** and **full operational-parent merging (`47 merges`, including the 3 conflicts)**, with the finalized chemist-adjudicated **`44 merges`** (`G01–G03` kept separate) and **chirality-strict `38 merges`** (also keeping stereo-named `G04, G07–G09, G11, G12` separate) sitting inside that interval.

### 7.1 Revised Strictly Inductive Tuned Bracketing & Fixed-Test Purge (`Table 3` and `Table S6`, Standard Unguarded $R^2$)
- **Canonical `host_cold` (pooled)**: Descriptor-RF $\Delta R^2$ spans **`+0.150`** (`0 merges`, $n=2,383$) $\to$ **`+0.148`** (`44 merges`, $n=2,206$) $\to$ **`+0.137`** (`47 merges`, $n=2,111$).
- **Canonical `guest_cold` (pooled)**: Descriptor-RF $\Delta R^2$ spans **`+0.107`** (`0 merges`, $n=2,383$) $\to$ **`+0.105`** (`44 merges`, $n=2,172$) $\to$ **`+0.105`** (`47 merges`, $n=2,169$).
- **Canonical `double_cold` (equal-block)**: Descriptor-RF $\Delta R^2_{\text{eq}}$ spans **`+0.085`** (`0 merges`, $n=1,716$, `10–11/12` positive blocks) $\to$ **`+0.092`** (`44 merges`, $n=1,516$, `10–11/12` positive) $\to$ **`+0.092`** (`47 merges`, $n=1,463$, `10–11/12` positive). Under **chirality-strict `38 merges`** ($n=1,531$), Descriptor-RF achieves $R^2 = 0.355$ and $\Delta R^2_{\text{eq}} = \mathbf{+0.091}$; under **member-level sub-merging of `G03` `{333, 812}` with conflict `856` isolated** ($n=1,513$), Descriptor-RF achieves $R^2 = 0.356$ and $\Delta R^2_{\text{eq}} = \mathbf{+0.092}$.
- **Fixed-test canonical `double_cold` training purge ($1,716$ test appearances fixed, $-37.0$ parent-matched training rows/block)**: Descriptor-RF maintains $\Delta R^2_{\text{eq}} = \mathbf{+0.092}$ under fixed outer-block tuned HPO (vs. `+0.090` baseline and `+0.082` across 3 random-purge arms) and **`+0.077`** under per-arm retuned inner double-cold HPO (`Table S6`).

- **Scope footprint note**: Across the entire corpus, the **3 name-SMILES conflicts touch only `53` canonical double-cold appearances** (`1,516` vs. `1,463`) and the **9 stereochemistry-omitted groups touch `38` canonical double-cold appearances** (`35` in the 6 stereo-named groups).

## 8. Audit of All 189 Host-Family Assignments & Clean Relabeling of `other`

- **Raw hosts audited**: `189` raw host SMILES → **`188` unique canonical host keys** (RDKit canonical isomeric SMILES).
- **Cross-family collisions (raw host level)**: **`0`** (every raw host belongs to exactly one family across all 2,383 records).
- **Cross-family collisions (canonical host key level)**: **`0`** (verified zero cross-family canonical-host collisions!).
- **Cross-family collisions (operational-parent host group level)**: **`0`** (all 3 host operational-parent groups `G01`, `G02`, `G13` lie strictly within `calixarene`).
- **Single canonical-SMILES host alias pair**: `HOST_CAN_0092` merges ID 172 (`cucurbituril`, n=1, *Acyclic di-(sodium(3-((4-(2-azidoethoxy)naphthalen-1-yl)oxy)propane-1-sulfonate) Cucurbituril (tetrametic glycourilunit)sodium*); ID 182 (`cucurbituril`, n=1, *Acyclic di-(sodium(3-((4-(2-azidoethoxy)naphthalen-1-yl)oxy)propane-1-sulfonate)-functionalizedCucurbiturils (tetrameric glycourilunit)*) — both carry identical family label `cucurbituril`.

### 8.1 Host-Family Summary Table (with Revised Terminology)

| Original Label | Revised Manuscript Label | Category Tier | Raw Hosts | Canonical Hosts | Records | Target log *K*<sub>a</sub> Mean ± SD | Range |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cucurbituril` | **cucurbituril** | Major coherent macrocyclic family | 19 | 18 | 733 | 5.136 ± 2.337 | [0.00, 15.08] |
| `other` | **miscellaneous hosts (n = 88)** | Heterogeneous catch-all (relabelled) | 88 | 88 | 581 | 3.398 ± 1.758 | [0.00, 11.15] |
| `calixarene` | **calixarene** | Major coherent macrocyclic family | 49 | 49 | 536 | 3.564 ± 1.522 | [0.66, 8.20] |
| `cyclodextrin` | **cyclodextrin** | Major coherent macrocyclic family | 21 | 21 | 352 | 2.716 ± 1.115 | [0.44, 8.99] |
| `cavitand` | **cavitand** | Minor macrocyclic family (limited support) | 3 | 3 | 79 | 3.617 ± 1.568 | [0.95, 8.00] |
| `pillararene` | **pillararene** | Minor macrocyclic family (limited support) | 4 | 4 | 57 | 6.526 ± 1.036 | [4.71, 10.57] |
| `cyclophane` | **cyclophane** | Minor macrocyclic family (limited support) | 2 | 2 | 28 | 4.549 ± 1.027 | [2.13, 6.43] |
| `crown_ether` | **crown ether** | Minor macrocyclic family (limited support) | 3 | 3 | 17 | 2.218 ± 1.193 | [0.40, 4.90] |

### 8.2 Composition of `miscellaneous hosts (n = 88)` (formerly `other`, 581 records)

Because the operational name-matching rules leave 88 chemically diverse receptors outside the seven named macrocyclic classes, relabeling `other` as **`miscellaneous hosts (n = 88)`** prevents misinterpreting this heterogeneous cohort as a unified chemical family while centering cross-family physicochemical interpretation on the three well-supported macrocyclic families (**cucurbituril**, **calixarene**, **cyclodextrin**):

| Keyword-Based Structural Subtype (Descriptive) | Raw Hosts | Records |
| --- | ---: | ---: |
| other synthetic / small-molecule receptors | 33 | 192 |
| molecular clip / tweezer / cleft / receptor | 20 | 113 |
| metal-organic cage / coordination complex (Pd/Pt/Fe/Zn) | 16 | 115 |
| aromatic amide / urea / squaramide / guanidinium / foldamer | 10 | 100 |
| macrocycle / cryptand / aza-crown / cyclam / cyclen | 7 | 56 |
| resorcinarene / pyrogallolarene / basket / container | 2 | 5 |

Full 189-host audit table saved to `host_family_audit.tsv`.
