# Calibration: where every number comes from

The search engine and the simulator both make assumptions about people with dementia who go missing. This page lists each assumption, its source, and how confident we are. P = primary source (paper, dataset), S = secondary (press release, the organisation's own claims).

## Sources
- **[A]** Koester, *Lost Person Behavior* (2008), dementia chapter, ISRID 1.0. https://www.dbs-sar.com/LPB/Dementia.pdf (P)
- **[B]** Koester, ICAR 2025 slides, ISRID 2.0. https://www.alpine-rescue.org/system/production/article/documents/file/005/312/a4507c99bbf7f6ade0b44cd1068b2354b42ae1dd3748ad1612445944f372f92c/20251009-1130-ICAR_2025_LPB_Koester.pdf (P)
- **[C]** Koester & Stooksbury 1995, Virginia, n=42. https://dbs-sar.com/SAR_Research/WEM_article.htm (P)
- **[D]** Koester 1998, Virginia, n=87. https://www.dbs-sar.com/SAR_Research/ALZ.pdf (P)
- **[E]** Rowe et al. 2011, *BMC Geriatrics*, 325 cases. https://bmcgeriatr.biomedcentral.com/articles/10.1186/1471-2318-11-28 (P)
- **[F]** Rowe & Glover 2001, Safe Return, n=675 (read through a university press release). (S)
- **[G]** Puthusseryppady et al. 2019, Norfolk police, n=210. https://ueaeprints.uea.ac.uk/72669/1/Accepted_Manuscript.pdf (P)
- **[H]** Bantry White & Montgomery 2015, UK police, n=281. https://doi.org/10.1080/13607863.2014.924091 (P)
- **[I]** Allali et al. 2016, GOOD study, n=1719, gait. https://doi.org/10.1111/ene.12882 (P)
- **[J]** Peel et al. 2019, gait meta-analysis. https://pubmed.ncbi.nlm.nih.gov/29917045/ (P)
- **[K]** Rowe et al. 2012, *JAGS*, drivers, n=156. https://pmc.ncbi.nlm.nih.gov/articles/PMC3827978/ (P)

## What the data says, and how we use it

| Quantity | Data | Used as |
|---|---|---|
| Walking speed | Usual pace: 0.74±0.19 m/s for mild Alzheimer's; 0.62–0.68 m/s for moderate dementia [I]. Healthy older adults walk 1.05 m/s. | Engine: log-normal, median 0.72 m/s, log-σ 0.27. Truth: the same distribution, clipped to 0.3–1.3 m/s. |
| Distance from last-seen point, urban | 25/50/75/95% = 0.3 / 1.1 / 3.2 / 12.6 km [A, n=336]. People on foot: 53% within 1 mile [E]. | Calibration targets for the engine's prior (`scripts/calibrate.py`). The map is 3.5 km in radius, so far walkers aren't cut off. |
| Direction | Deviation from the initial direction of travel: median 23°, 75th percentile 66° [A]. "Go until they get stuck." | Engine: turn concentration κ, plus a share of particles that travel directly toward an unknown destination. |
| Time mobile | "Half … mobile for less than an hour"; hours mobile 25/50/75% = 0 / 0.25 / 3.8 h [A, small n]. | Engine: settle rate varies per particle (log-normal). Truth: log-uniform between 0.003 and 0.06 per minute. |
| Heading somewhere familiar | 8% headed for a former home, workplace or relative [E]. Half of those found in a house had gone to a previous residence [D]. | Places the family names (Herbert Protocol) become goal particles. 40% of simulated people head to a destination the family may not know. |
| Mode of travel | 84% on foot, 5.6% by car, ~10% by public transport [F]. 27% of cases with a known mode used a vehicle [G]. | **Limitation:** only walking is modelled. Vehicle and transit cases are out of scope for this version. |
| Who finds them | Non-searchers make 35% of finds [D]. Among drivers, only 2.3% were found by the public because of an alert [K]. | This is why the project exists: bystanders find people, and one-way alerts rarely trigger it. |
| Time to find | Median 55 min [G]; median 2.5 h [H]; 46% within 5 h [F]. | Simulation horizon is 4 h. |
| Risk over time | Deaths: 0% when found within 12 h, 20% after 12 h, 32% after 24 h [D]. Alive: 95% when found within 24 h vs 77% after [A]. | Context for the headline metric (found within 1 h). |
| Where found, urban | Road 36%, structure 35%, linear feature 9%, water 6% [A]. | A third are inside or at buildings, which is where store staff can see them. |

## Assumptions that have no published number (tested by sensitivity runs instead)
- **How likely staff are to notice someone in view.** Recall 0.35, looking now 0.70, camera 0.85, watching 0.55, each with a time-in-view constant. In the simulator, the truth scales these by a random 0.6–1.3 per place, so the engine is always somewhat wrong.
- **False sightings.** Learned per search (prior median 5%, wide); the truth draws 1–6% per place. A mistaken report matches the description on each feature with probability q = 0.5 (`engine/matching.py`), an assumption with no published number.
- **Answer rates and camera presence by business category.** These are in `geo/osm.py`, and the truth perturbs answer rates by ×0.7–1.2.
- **How often witnesses get attributes right.** These are in `engine/matching.py`.

## A child with autism (second profile)

Same engine, different person. Everything that depends on who is missing lives in `engine/subjects.py`; the dementia profile is unchanged (its incidents and runs are byte-identical to the published evaluation).

Sources:
- **[L]** Koester 2020, *Journal of Search and Rescue* 4(1), ISRID autism vs typical children. https://journalofsar.com/wp-content/uploads/2020/04/v4-8-Koester-ASD-vTD.pdf.pdf (P)
- **[M]** Anderson et al. 2012, "Occurrence and family impact of elopement in children with autism spectrum disorders", *Pediatrics* 130(5):870–877. (P)
- **[N]** NCMEC 2021, missing children on the autism spectrum. https://www.missingkids.org/content/dam/missingkids/pdfs/ncmec-analysis/missing-children-on-autism-spectrum-2021.pdf (P)
- **[O]** National Autism Association 2012, lethal outcomes in autism spectrum disorders. http://nationalautismassociation.org/wp-content/uploads/2012/01/Lethal-Outcomes-In-Autism-Spectrum-Disorders_2012.pdf (P)
- **[P]** CDC ADDM network, 2023 report: autism identified 3.8 times as often in boys as in girls. (P)

| Quantity | Data | Used as |
|---|---|---|
| Distance from last-seen point, urban | 25/50/75/95% = 0.4 / 1.0 / 2.1 / 6.4 km, n=31 [L]. Typical urban children: 0.2 / 0.5 / 1.6 / 5.2 km. | Calibration targets for both the engine's prior (`scripts/calibrate_autism.py`: 417 / 930 / 2018 m) and the simulated truth (`scripts/calibrate_child_truth.py`: 484 / 1096 / 1996 m), at 2 h. |
| Where found, urban | Structures 45%, roads 28%, water 14% [L]. Drowning is most deaths of children with autism who wander (63–91%) [N, O]. | Water features from OpenStreetMap, only those a child can reach (no culverts, reservoirs, wastewater): 36 in this town (`scripts/fetch_water.py`). Both engine and truth are fitted to 14% at water. |
| Heading somewhere | Half of elopements are "focused, with intent to go somewhere" [M]. | Engine: half the particles head for a destination; truth: half the children do. |
| Mostly water, or somewhere else | Not reported. | Fitted, and differently on purpose: engine 90% of goal-directed particles head for water with a log-normal distance preference; truth 40% with an exponential one (scale 2.5 km), other goals uniform 0.3–5 km. The fit pins the share only loosely, because this part of San Francisco has little water. |
| Walking speed | No published number for children who wander; a school-age child's self-selected gait is about 1.15 m/s. | Engine: log-normal, median 1.15 m/s, log-σ 0.25. Truth: the same, clipped to 0.6–1.9 m/s. |
| Sex | [P] | Truth: 80% boys. |
| Missing for | Mean 41.5 min [M]. | Parents are assumed to call sooner than for an adult: the search starts 10 min after last seen (dementia: 20 min). |

Assumptions with no published number: children are a tenth of the people a witness notices on a commercial street, and an adult reports a child as a child 90% of the time (`engine/matching.py`); a mistaken sighting is of another child. Staff noticing a child in view uses the same detection model as for an adult.

The call script changes for a child: it says the child is autistic and may not answer to their name, asks people not to chase or grab the child, and asks them to check any water near them first [N, O].

Results on 60 held-out incidents are in `results/eval_v4_child.md`: found within an hour 90% of the time with Searchlight, 45% with today's robocall.
