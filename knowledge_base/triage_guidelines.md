# Mass-Casualty Triage Guidelines for Search and Rescue

## Purpose

This document specifies the casualty triage methodology used at search and rescue scenes when responders encounter multiple potential patients. It documents the START (Simple Triage and Rapid Treatment) algorithm and its paediatric counterpart JumpSTART, alongside the colour-coded priority categories used in mass-casualty incidents (MCIs). It also describes how detected human postures observed from drone imagery map to triage priorities for the purposes of the SAR Agentic RAG pipeline. All material is drawn from publicly available standards published by the United States Federal Emergency Management Agency, the World Health Organization Mass Casualty Management Toolkit, and peer-reviewed emergency-medicine references.

## Triage Priority Categories

Mass-casualty triage in the United States, the United Kingdom, and most NATO partner nations uses four priority categories, each with a colour code corresponding to a triage tag:

| Category | Colour | Meaning |
|---|---|---|
| Immediate | Red | Life-threatening but salvageable injury; requires intervention now |
| Delayed | Yellow | Serious but not immediately life-threatening; treatment can wait |
| Minor | Green | Walking wounded; minor injuries; can self-evacuate |
| Expectant or Deceased | Black | Injuries incompatible with survival in current resource environment, or no signs of life |

A fifth category, "White" or "uninjured", is sometimes used in civil defence contexts to track bystanders. In contemporary doctrine, "Expectant" and "Deceased" are usually distinguished on the tag itself; the colour is the same.

Triage is dynamic. A casualty's category can change as their condition evolves or as resources expand. Reassessment is mandatory at handover and at any change in scene status.

## START Algorithm for Adults

START is designed to triage one adult casualty in approximately thirty to sixty seconds. The algorithm uses three observations: respiratory rate, perfusion, and mental status. The decision tree is as follows.

1. Direct all ambulatory victims to a designated assembly area. Anyone who can walk is initially Green (Minor).
2. For each remaining casualty, observe respirations.
   - If not breathing, open the airway. If still not breathing, tag Black (Expectant or Deceased).
   - If breathing only after airway opening, tag Red (Immediate).
   - If respirations exceed thirty per minute, tag Red.
   - If respirations are at or below thirty per minute, proceed to perfusion.
3. Assess perfusion by capillary refill or radial pulse.
   - If capillary refill exceeds two seconds, or radial pulse is absent, tag Red.
   - Otherwise, proceed to mental status.
4. Assess mental status by simple commands ("squeeze my hand").
   - If casualty fails to obey commands, tag Red.
   - If casualty obeys commands, tag Yellow (Delayed).

After tagging, casualties are moved to the appropriate treatment area. Reassessment occurs at the treatment area and again at evacuation handoff.

## JumpSTART Algorithm for Paediatric Casualties

For paediatric casualties (apparent age below eight, or weight below approximately forty kilograms), JumpSTART modifies the START algorithm to account for paediatric physiology. Key differences are:

1. A child who is not breathing receives five rescue breaths before being declared Black, because paediatric arrest is more often respiratory in origin and rescue breathing may restore spontaneous respiration.
2. Respiratory thresholds are fifteen to forty-five per minute for Yellow; outside that range is Red.
3. Mental status uses the AVPU scale (Alert, Verbal, Painful, Unresponsive). A child who responds to verbal or painful stimuli but is not alert is tagged Red.

JumpSTART is widely accepted in the United States and is cited in the U.S. National Disaster Medical System protocols.

## Posture-to-Priority Mapping for Aerial Detection

The Phase 1 detector (YOLOv11 fine-tuned on SARD 2) classifies detected humans into postures that include standing, walking, running, sitting, lying down, and not-defined. The Phase 3 reasoning agent uses these postures, combined with operator context, to assign an initial triage priority. The mapping below is not a substitute for ground-truth examination; it is a heuristic used to prioritise ground-team dispatch and is documented as such in every recommendation.

| Detected posture | Initial priority hypothesis | Rationale |
|---|---|---|
| Lying down | High (Red) | Highest a-priori probability of unconsciousness, severe injury, or hypothermia; warrants immediate ground intervention |
| Not-defined | High (Red) | Posture ambiguity may indicate occlusion or unusual configuration; treat as suspected casualty until ruled out |
| Sitting | Medium (Yellow) | May indicate fatigue, mild injury, or rest; warrants ground assessment but not first-priority |
| Standing | Low (Green) | Suggests ambulatory; instruct ground team to make verbal contact |
| Walking | Low (Green) | Likely self-evacuating; observe and direct to assembly point |
| Running | Low to Medium | Could indicate distress, escape behaviour, or fitness; coordinator should review context |

If the operator query indicates injury or distress (for example "person trapped" or "hiker fell"), the reasoning agent escalates priority by one level, regardless of detected posture. Confidence below the model's calibrated threshold downgrades the priority to None and flags the detection for human review.

## Resource Allocation Under Triage

The Operations Section uses the triage outputs to allocate ground teams, medical assets, and air evacuation. The standard allocation rules are:

- Red casualties receive immediate medical intervention and the next available transport.
- Yellow casualties are stabilised at the treatment area and transported once Red casualties are clear.
- Green casualties are gathered, monitored, and may be transported by lower-priority assets such as buses.
- Black casualties are documented and recovered after life-saving operations conclude.

Where transport is constrained (for example, in remote terrain with a single helicopter), the IC may invoke field-level reverse triage, advancing Yellow to Red if delay would degrade outcome, or holding Red as Black if survival is incompatible with available resources. These decisions are documented and reviewed in the After-Action Report.

## Documentation and Communication

Every triaged casualty receives a tag bearing a unique sequential number, the triage colour, vital signs at triage, and the triage time. The number is recorded by Operations on the casualty manifest. Updates are logged at every reassessment. When the recommendation system used by SAR coordinators provides triage hypotheses, those hypotheses are presented as advisory and labelled clearly as derived from aerial detection rather than from medical examination.

## Sources

- Newkirk, T. M. and Super, G. START: Simple Triage and Rapid Treatment. Hoag Hospital and Newport Beach Fire Department, 1983. Method documented at https://www.citmt.org/start/.
- Romig, L. E. Pediatric Triage: A System to JumpSTART Your Triage of Young Patients at MCIs. Journal of Emergency Medical Services, 2002. https://www.jumpstarttriage.com/
- World Health Organization. Mass Casualty Management Systems: Strategies and Guidelines for Building Health Sector Capacity. https://www.who.int/publications/i/item/9789241596053
- Federal Emergency Management Agency. Multi-Casualty Incident Management Course Materials. https://emilms.fema.gov/
- American College of Surgeons Committee on Trauma. Disaster Management and Emergency Preparedness Course. https://www.facs.org/
