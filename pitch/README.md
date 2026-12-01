# Chitti.ai pitch decks

This folder holds the source files of two pitch decks. The decks use the Chitti brand from `Chitti.ai Pitch 1 (2).pdf`: cream, navy and amber, set in Poppins.

| Deck | Audience | Slides | Live deck (private) |
|---|---|---|---|
| `tisc/` | TISC 2026, Energy Department, Problem Statement 11 | 18 | [MaterialCheck · TISC 2026](https://claude.ai/artifact/Nd1qTsZyJ88AS3fyt2C2qk) |
| `olympus/` | Olympus working session, medical manufacturing | 12 | [Chitti.ai × Olympus](https://claude.ai/artifact/V8dw5CAsVCuBLEQzENNpXN) |

The live decks are private. Share them from the deck's **Share** menu. Export to PowerPoint or PDF from the same menu.

For the full research, with sources and a change log for each deck, see [`RESEARCH.md`](RESEARCH.md).

## PowerPoint files

- `tisc/Chitti-MaterialCheck-TISC-2026.pptx` (18 slides)
- `olympus/Chitti-Olympus.pptx` (12 slides)

All text, cards and tables are editable shapes, not pictures. The speaker notes are in each slide's notes. The decks use the Poppins font. On a computer without Poppins, PowerPoint uses a substitute font and some lines can wrap differently. Install Poppins from Google Fonts before you present.

To build the files again after you change a slide:

1. In `tools/`, run `npm install`.
2. For each deck, run `node build_preview.js ../tisc tisc.html`, then `node convert.js tisc.html ../tisc/project/deck.json ../tisc/Chitti-MaterialCheck-TISC-2026.pptx`. Use `../olympus` and `Chitti-Olympus.pptx` for the Olympus deck.
3. To check the result, run `powershell -File render.ps1 <deck.pptx> render`, then `node compare.js tisc.html render cmp`. Each sheet shows the HTML slide on the left and the PowerPoint slide on the right.

`convert.js` needs Google Chrome and an internet connection (to load Poppins). `render.ps1` needs PowerPoint.

## Files

- `project/deck.json` gives the slide order and the sections.
- `project/deck.css` holds the shared styles.
- `project/slides/<id>.html` holds one slide. The `<aside>` in each slide holds the speaker notes.
- `assets/` holds the images. In the slide files, `/_blob/<id>` refers to these images:
  - `chitti-logo.png`: `/_blob/0b5722a1379c064bf69c8e869cbfa7e8` (Olympus deck) and `/_blob/4bd560c19ab3dde139fb8c95b1151ddf` (TISC deck).
  - `insulator.png`: `/_blob/a87bbc7423fd1d70027f05d080f3e182` (TISC deck).

## Fill in before you present

- TISC slide 16 and Olympus slide 11: the pilot length, `[__] weeks`.
- TISC slide 18 and Olympus slide 12: `[email]` and `[phone]`.
- The status words for the pilots: medical furniture is a pilot, fasteners is exploratory, and the capture workflows and dashboard are ready to deploy. Correct them if they are wrong.

## Sources used in the TISC deck

| Claim | Source |
|---|---|
| FY 2026-27 approved capex: TGSPDCL ₹2,608.03 cr, TGNPDCL ₹1,658.39 cr | TGERC order, 28 Mar 2026, tables 4-5 and 4-6 (text examined) |
| About 1.3 million distribution transformer failures a year, 90% from moisture | Mercom India, 28 Nov 2025 (headline and subtitle) |
| ₹15.02 cr of conductor, cable and poles accepted on visual examination | CAG Report 1 of 2023, Jharkhand (JBVNL) |
| TSSPDCL transformer failure rate 13.01% (2014) to 8.58% (2022) | Telangana Today, 16 Aug 2022 |
| Nameplate OCR 94–99% character accuracy | Frontiers in Energy Research (2021) and related papers |
| About 95% insulator defect accuracy on drone images | CIGRE D1-10516 (2026), POWERGRID |
| SAP QM inspection lot at goods receipt, usage decision | SAP Learning and SAP Help |
| Data moats and vertical AI defensibility | a16z, Bessemer |

## Estimates, not facts

The TAM, SAM and SOM on TISC slide 12 come from assumptions:

- 72 discoms
- 15 central stores for each discom
- ₹6 lakh for each store each year

Get the real count of stores and annual receipts from the department before you change these numbers.

## Not used

These claims were not confirmed, so they are not on the slides:

- The national 10% transformer failure rate. The article is behind a paywall.
- The CEA quality assurance notice of 21 Feb 2023. The link returns 404.
