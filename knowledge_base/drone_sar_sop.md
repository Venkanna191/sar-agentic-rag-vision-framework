# Standard Operating Procedures for Drone Use in Search and Rescue

## Purpose

This document specifies the operational doctrine for unmanned aerial systems (UAS) deployed in search and rescue. Procedures align with the National Institute of Standards and Technology (NIST) work on public-safety UAS, the United States Federal Aviation Administration's Part 107 regulations and emergency provisions, the European Union Aviation Safety Agency (EASA) Open and Specific category regulations, and the International Commission for Alpine Rescue UAS recommendations. Operators in any jurisdiction must layer this guidance over their local regulatory requirements.

## Mission Classification

Drone tasking in SAR falls into four broad mission classes, each with characteristic altitude, sensor, and sortie profiles.

### Hasty area search

The objective is rapid coverage of high-probability area or trail segments. Typical altitude is one hundred to one hundred fifty metres above ground level, balancing pixel resolution against field of view. Visual electro-optical sensors are primary; thermal sensors may be used at dusk or for known cold-environment subjects. A single sortie covers approximately five to twenty hectares depending on platform and overlap. Output is georeferenced imagery for human or automated review.

### Targeted close-range identification

After a candidate detection, a focused sortie at lower altitude (twenty to fifty metres) confirms or refutes the candidate. The drone orbits or holds station around the target with multiple camera angles. The Phase 1 model's confidence is expected to rise on closer-range imagery; a second negative inference at close range is strong evidence the candidate was a false positive.

### Communications and signalling relay

Drones can extend communications between ground teams in radio-shadowed terrain or relay signals from beacons. This role is rarely the primary mission but may overlap with reconnaissance.

### Logistics delivery

In some jurisdictions, drones deliver small payloads such as automated external defibrillators, signalling aids, or personal flotation devices. Payload missions are heavily regulated and require specific platform certification.

## Altitude Doctrine

Altitude selection is a trade-off between resolution at the target, sensor field of view, regulatory compliance, and operational risk. The following defaults are starting points and are revised per terrain and target.

| Mission | Default altitude (above ground level) | Notes |
|---|---|---|
| Wide-area scoping | 120 m | Maximises coverage; resolution sufficient for human-shape detection |
| Trail and drainage search | 60 to 80 m | Balances coverage and detail under canopy gaps |
| Targeted identification | 20 to 30 m | High resolution; risk of disturbing subject if conscious |
| Thermal sweep | 80 to 100 m | Larger swath but reduced thermal resolution; requires good sky conditions |
| Confined-area inspection | 5 to 15 m | Inside small platforms only; specialised crew |

The Phase 1 detector was trained on imagery captured at altitudes typical of public-safety SAR. Performance is best at altitudes that produce subject pixel sizes consistent with the training distribution. Detection at very high altitudes loses resolution; very low altitudes change subject shape and may degrade performance.

## Lighting and Weather Constraints

Visual sensors operate well in daylight with non-harsh shadow conditions. Subjects in deep shadow, against high-contrast backgrounds, or partially occluded by vegetation will be detected less reliably. Coordinators should plan flight windows around favourable lighting where possible and request thermal sensor use in low-light conditions.

Thermal sensors operate well when ambient ground temperature differs significantly from body temperature. Performance degrades around dawn and dusk when ground and body temperatures briefly equalise, and during precipitation. Snow-covered terrain provides excellent thermal contrast. Ground heated by direct sun may produce false positives.

Wind constrains flight envelope. Each platform has a manufacturer-specified maximum wind. Operators apply a margin to account for sustained gusts. Mountain and ridge environments produce localised wind shear that exceeds free-air values; conservative altitude selection mitigates this. Precipitation, particularly above light rain, generally precludes flight on consumer-grade platforms; many enterprise SAR platforms tolerate light rain with appropriate ingress protection.

## Sensor Selection

The standard sensor mix for SAR drones includes:

- **Electro-optical (EO) RGB camera.** Primary sensor for visual identification. Twelve-megapixel or higher recommended. Shutter speed and ISO settings tuned to flight speed.
- **Long-wave infrared (LWIR) thermal camera.** Resolution at least 640 by 512 pixels for credible long-range detection. Calibrated for SAR temperature range.
- **Spotlight.** Useful for night signalling and for ground-team illumination.
- **Speaker.** Two-way speaker with line-of-sight to subject enables verbal contact.

Sensor selection is mission-dependent. Daylight wide-area scoping uses EO. Night wide-area uses thermal. Targeted identification typically uses both, with EO for confirmation if light permits.

## Pre-Flight, In-Flight, and Post-Flight Checks

A standard SAR mission cycle includes:

1. **Pre-flight planning.** Confirm airspace status, weather, mission objective, sensor selection, payload, fuel or battery state, and crew assignments. File any temporary flight restrictions or notifications required locally.
2. **Pre-flight inspection.** Visual inspection of airframe, propellers, payload mounts, sensors, batteries, and ground station. Confirm software versions and firmware updates as appropriate.
3. **Crew brief.** Pilot, visual observer, sensor operator, and incident liaison brief on objectives, communications, no-fly zones, and emergency procedures including lost-link, return-to-launch, and forced-landing options.
4. **Take-off and ascent.** Standard procedures with go and no-go decision gates at each major altitude.
5. **In-flight monitoring.** Continuous monitoring of battery, link, GPS health, weather, and airspace. Sensor operator manages camera framing and data flow to the agentic pipeline if real-time analysis is in use.
6. **Approach and recovery.** Controlled descent to landing site with a final visual sweep for hazards.
7. **Post-flight.** Inspection, battery management, data offload to the agentic pipeline (or to a SD card for offline ingestion), and crew debrief.

## Safety and Privacy

SAR drone operations follow general public-safety doctrine: maintain visual line of sight where required, avoid flight over uninvolved persons, respect privacy by collecting only mission-relevant imagery, retain imagery only as long as needed for the response, and brief ground teams when drones overhead so visual signalling is reciprocal. Where automated detection systems are used, operators retain final authority over the recommendation and disclose to oversight bodies the nature of automated assistance employed.

## Sources

- United States Federal Aviation Administration. Part 107 Small Unmanned Aircraft Systems. https://www.faa.gov/uas/commercial_operators/part_107
- United States Federal Aviation Administration. Emergency Procedures and Public Safety Operations. https://www.faa.gov/uas/public_safety_gov
- National Institute of Standards and Technology. Public Safety Communications Research Program: Unmanned Aircraft Systems. https://www.nist.gov/ctl/pscr
- European Union Aviation Safety Agency. Civil Drones (Unmanned Aircraft) Regulatory Framework. https://www.easa.europa.eu/domains/civil-drones
- International Commission for Alpine Rescue. Recommendations for the Use of UAVs in Mountain Rescue. https://www.alpine-rescue.org/icar-cisa/
