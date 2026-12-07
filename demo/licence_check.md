# Licence re-check of the demo inputs

Every image came from a research bot with a sidecar claiming its licence. Each claim was re-checked on 6 December 2026
by opening the sidecar's `license_evidence_url`: for Wikimedia Commons, the file page and the file's licence metadata
and wikitext through the Commons API (`LicenseShortName`, licence templates, categories); for OpenGameArt, the
page's "License(s)" field. Rules: keep only CC0, public domain, CC BY or CC BY-SA stated for that specific work; drop
anything NC, ND, unstated, fan art of a franchise, AI-generated, or whose creator or host objects to AI processing.
No page or category flagged AI generation; the creators' own sites that could be fetched (Hacktoon, Nina Paley's blog and a kijetesantakalu blog page)
state no objection to AI processing; bevouliin.com and partiallyclips.com returned nothing to an automated fetch.

Files were also checked as data: real PNG/JPEG by magic bytes and a full decode, width 500–900 px, and the SHA-256
recomputed and matched against the sidecar. All 30 passed those checks.

**Result: 29 kept, 1 dropped.**

| ID | Creator | Claimed | Found on the evidence page | Decision | Reason |
|---|---|---|---|---|---|
| 01_mimi-eunice-ip-censure | Nina Paley; English adaptation by Juan @ Derecho a Leer | CC BY-SA 2.5 | [CC BY-SA 2.5](https://commons.wikimedia.org/wiki/File:IP_day_censure_en.png) | **KEEP** | Page states CC BY-SA 2.5 for this file. Scores only, per the brief (not a showcase image). |
| 02_mimi-eunice-ip-balance | Nina Paley; English adaptation by Juan @ Derecho a Leer | CC BY-SA 2.5 | [CC BY-SA 2.5](https://commons.wikimedia.org/wiki/File:IP_day_balance_en.png) | **KEEP** | Page states CC BY-SA 2.5 for this file. Scores only, per the brief (not a showcase image). |
| 03_mimi-eunice-ip-surveillance | Nina Paley; English adaptation by Juan @ Derecho a Leer | CC BY-SA 2.5 | [CC BY-SA 2.5](https://commons.wikimedia.org/wiki/File:IP_day_surveillance_en.png) | **KEEP** | Page states CC BY-SA 2.5 for this file. Scores only, per the brief (not a showcase image). |
| 04_kijetesantakalu-ep06 | Ret Samys (jan Ke Tami) | CC BY 4.0 | [CC BY 4.0](https://commons.wikimedia.org/wiki/File:Kijetesantakalu_o!_-_ep06.png) | **KEEP** | Page states CC BY 4.0 for this file. |
| 05_zen-of-python | Karlisson M. Bezerra (Hacktoon) | CC BY 4.0 | [CC BY 4.0](https://commons.wikimedia.org/wiki/File:The_Zen_of_Python_illustrated.png) | **KEEP** | Page states CC BY 4.0 for this file. |
| 06_wikimillennials-ep2 | The NEB studio | CC BY-SA 4.0 | [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:WikiMillennials_The_NEB_studio_webcomic_excerpt_2.jpg) | **KEEP** | Page states CC BY-SA 4.0 for this file. |
| 07_dead-ends-strip | Cosmo Ryan (Cosryan) | CC BY-SA 3.0 | [CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:DeadEndsExampleComic.JPG) | **KEEP** | Page states CC BY-SA 3.0 for this file. |
| 08_partiallyclips-king-jester | Robert T. Balder | Public domain (released by author; notice in image) | [Public domain](https://commons.wikimedia.org/wiki/File:PartiallyClips_KingAndJester.png) | **KEEP** | Page states Public domain for this file. |
| 09_gunston-street | Cof425 (Gunston Street creator) | CC BY-SA 3.0 (dual-licensed with GFDL) | [CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Gunston_Street_comic_about_collateral_damage.png) | **KEEP** | Page states CC BY-SA 3.0 for this file. Scores only, per the brief (not a showcase image). |
| 10_carriage-return-3 | Marcin Wichary | CC BY 2.0 | [CC BY 2.0](https://commons.wikimedia.org/wiki/File:Carriage_Return_-3_Vicious_Speccy_(2224633983).png) | **KEEP** | Page states CC BY 2.0 for this file. |
| 11_boots-and-pup | John Yuskaitis Jr. | CC BY-SA 4.0 | [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Boots_and_Pup_artwork.jpg) | **KEEP** | Page states CC BY-SA 4.0 for this file. |
| 12_chibi-wikipe-tan-mopping | ObserveOwl (Wikipe-tan design by Kasuga) | CC BY-SA 4.0 | [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Chibi_Wikipe-tan_mopping.png) | **KEEP** | Page states CC BY-SA 4.0 for this file. |
| 13_wikipe-tan-time-capsule | Печальный демон (Wikipe-tan design by Kasuga) | CC BY-SA 4.0 | [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Wikipe-tan_-_time_capsule.png) | **KEEP** | Page states CC BY-SA 4.0 for this file. |
| 14_wikipe-tan-head | Kasuga | GFDL / CC BY-SA 3.0 (migrated) / CC BY-SA 2.5, 2.0, 1.0 (multi-licensed; use CC BY-SA 3.0) | [CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Wikipe-tan_head.png) | **KEEP** | Page states CC BY-SA 3.0 for this file. Multi-licensed (GFDL, CC BY-SA 3.0, 2.5, 2.0, 1.0); used under CC BY-SA 3.0. |
| 15_uncle-wikipe-tan | Kasuga; derivative by Mikael Häggström | GFDL / CC BY-SA 3.0 (migrated) / CC BY-SA 2.5, 2.0, 1.0 (multi-licensed; use CC BY-SA 3.0) | [CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Uncle_Wikipe-tan_(show_some_WIKILOVE).png) | **KEEP** | Page states CC BY-SA 3.0 for this file. Multi-licensed (GFDL, CC BY-SA 3.0, 2.5, 2.0, 1.0); used under CC BY-SA 3.0. |
| 16_wikipe-tan-25-danierun | DJ Baguio / danierun (Wikipe-tan design by Kasuga) | CC BY-SA 4.0 | [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Wikipedia_25_Wikipe-tan_artwork_by_danierun_-_1.png) | **DROP** | Dropped: Commons files it under "Fan art". Licence itself is CC BY-SA 4.0. |
| 17_oga-flappy-dragon | bevouliin.com | CC0 1.0 | [CC0 (OpenGameArt "License(s): CC0" field)](https://opengameart.org/content/flappy-dragon-sprite-sheets) | **KEEP** | Page states CC0 (OpenGameArt "License(s): CC0" field) for this file. |
| 18_oga-mascot-run | bevouliin.com | CC0 1.0 | [CC0 (OpenGameArt "License(s): CC0" field)](https://opengameart.org/content/bevouliin-free-game-sprites-crocodile-mascot-running-and-jumping-boy-game-character) | **KEEP** | Page states CC0 (OpenGameArt "License(s): CC0" field) for this file. |
| 19_road-sign-bwlch-llan | Roger Kidd | CC BY-SA 2.0 | [CC BY-SA 2.0](https://commons.wikimedia.org/wiki/File:Old_road_sign_near_Bwlch-Llan,_Ceredigion_-_geograph.org.uk_-_3239763.jpg) | **KEEP** | Page states CC BY-SA 2.0 for this file. |
| 20_pre-worboys-sign-b4343 | Phil Champion | CC BY-SA 2.0 | [CC BY-SA 2.0](https://commons.wikimedia.org/wiki/File:Pre-Worboys_roads_sign_on_the_B4343_at_Pontrhydygroes_-_geograph.org.uk_-_2727743.jpg) | **KEEP** | Page states CC BY-SA 2.0 for this file. |
| 21_bath-road-attractions-sign | Jaggery | CC BY-SA 2.0 | [CC BY-SA 2.0](https://commons.wikimedia.org/wiki/File:Attractions_listed_on_a_sign_near_the_NW_end_of_Bath_Road,_Bristol_-_geograph.org.uk_-_3867546.jpg) | **KEEP** | Page states CC BY-SA 2.0 for this file. |
| 22_damaged-sign-stockholm | Anders Sandberg | CC BY 2.0 | [CC BY 2.0](https://commons.wikimedia.org/wiki/File:Damaged_road_sign_in_Stockholm.jpg) | **KEEP** | Page states CC BY 2.0 for this file. |
| 23_sonic-neon-sign | Kevin from Oklahoma, USA (Flickr 17021192@N00) | CC BY 2.0 (Flickr); Commons also marks the sign design as PD-ineligible | [Public domain](https://commons.wikimedia.org/wiki/File:Sonic_Neon_Sign,_OK_History_Center.jpg) | **KEEP** | Page states Public domain for this file. Commons also tags it "With trademark" (a restaurant chain sign): kept for scores only, not used in the showcase. |
| 24_cat-on-tile | PlotagonNoah | CC BY-SA 4.0 | [CC BY-SA 4.0](https://commons.wikimedia.org/wiki/File:Cat_sitting_on_tile.jpg) | **KEEP** | Page states CC BY-SA 4.0 for this file. |
| 25_little-cat-sitting | The Maddest | Public domain (PD-self) | [Public domain](https://commons.wikimedia.org/wiki/File:Little_cat_sitting.jpg) | **KEEP** | Page states Public domain for this file. |
| 26_cat-pisho6 | Cano58 | CC BY-SA 3.0 | [CC BY-SA 3.0](https://commons.wikimedia.org/wiki/File:Cat_Pisho6.JPG) | **KEEP** | Page states CC BY-SA 3.0 for this file. |
| 27_typewriter-keys | April Killingsworth | CC BY 2.0 | [CC BY 2.0](https://commons.wikimedia.org/wiki/File:Typewriter_-_Flickr_-_aprillynn77.jpg) | **KEEP** | Page states CC BY 2.0 for this file. |
| 28_peterborough-cathedral | Richard Croft | CC BY-SA 2.0 | [CC BY-SA 2.0](https://commons.wikimedia.org/wiki/File:Peterborough_Cathedral_-_geograph.org.uk_-_3865251.jpg) | **KEEP** | Page states CC BY-SA 2.0 for this file. |
| 29_ardnamurchan-lighthouse | JThomas | CC BY-SA 2.0 | [CC BY-SA 2.0](https://commons.wikimedia.org/wiki/File:Ardnamurchan_lighthouse_-_geograph.org.uk_-_1695096.jpg) | **KEEP** | Page states CC BY-SA 2.0 for this file. |
| 30_montreal-at-night-iss | NASA Earth Observatory / ISS Expedition 26 crew (NASA JSC) | Public domain (US Government work, PD-USGov-NASA); also tagged CC BY 2.0 from Flickr | [Public domain](https://commons.wikimedia.org/wiki/File:Montreal_at_Night_-_NASA_Earth_Observatory.jpg) | **KEEP** | Page states Public domain for this file. US Government work (NASA); the Flickr copy is also tagged CC BY 2.0. |
