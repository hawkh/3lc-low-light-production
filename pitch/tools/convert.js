// Convert an HTML slide preview (one <section> per 1920x1080 slide) into an editable .pptx.
// Usage: node convert.js <preview.html> <deck.json> <out.pptx>
const path = require("path");
const fs = require("fs");
const puppeteer = require("puppeteer-core");
const pptxgen = require("pptxgenjs");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const Pi = require("react-icons/pi");
const sharp = require("sharp");

const CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const PX = 1 / 144; // inches per CSS px (1920 px = 13.333 in)
const PT = 0.5; // points per CSS px

const [, , htmlPath, deckJsonPath, outPath] = process.argv;

// Runs in the page. Returns one entry per <section>.
function extract() {
  const parseColor = (c) => {
    const m = c && c.match(/rgba?\(([^)]+)\)/);
    if (!m) return null;
    const [r, g, b, a = "1"] = m[1].split(/[ ,/]+/).filter(Boolean);
    const alpha = parseFloat(a);
    if (alpha === 0) return null;
    const hex = [r, g, b].map((v) => (+v).toString(16).padStart(2, "0")).join("").toUpperCase();
    return { hex, alpha };
  };
  const isInline = (n) =>
    n.nodeType === 3 ||
    (n.nodeType === 1 && n.tagName !== "X-ICON" && n.tagName !== "IMG" && getComputedStyle(n).display === "inline") ||
    (n.nodeType === 1 && n.tagName === "BR");
  const hasText = (el) => el.textContent.replace(/\s+/g, "").length > 0;

  return [...document.querySelectorAll("body > section")].map((sec) => {
    const sr = sec.getBoundingClientRect();
    const rel = (r) => ({ x: r.left - sr.left, y: r.top - sr.top, w: r.width, h: r.height });
    const items = [];
    const notes = (sec.querySelector("aside") || {}).textContent || "";

    const walk = (el) => {
      for (const child of el.children) {
        if (child.tagName === "ASIDE") continue;
        const cs = getComputedStyle(child);
        if (cs.display === "none" || cs.visibility === "hidden") continue;
        const r = rel(child.getBoundingClientRect());
        if (r.w === 0 || r.h === 0) continue;

        if (child.tagName === "X-ICON") {
          items.push({ t: "icon", ...r, name: child.getAttribute("name"), color: parseColor(cs.color) });
          continue;
        }
        if (child.tagName === "X-SHAPE") {
          items.push({ t: "arrow", ...r, fill: parseColor(cs.backgroundColor) });
          continue;
        }
        if (child.tagName === "IMG") {
          const nw = child.naturalWidth, nh = child.naturalHeight;
          const s = Math.min(r.w / nw, r.h / nh);
          const w = nw * s, h = nh * s;
          items.push({ t: "img", x: r.x + (r.w - w) / 2, y: r.y + (r.h - h) / 2, w, h, src: child.getAttribute("src"), alt: child.alt });
          continue;
        }

        // Box: background and borders.
        const fill = parseColor(cs.backgroundColor);
        const bw = ["Top", "Right", "Bottom", "Left"].map((s) => parseFloat(cs["border" + s + "Width"]) || 0);
        const bc = ["Top", "Right", "Bottom", "Left"].map((s) => parseColor(cs["border" + s + "Color"]));
        const radius = parseFloat(cs.borderTopLeftRadius) || 0;
        const uniform = bw.every((v) => v === bw[0]) && bw[0] > 0 && bc[0];
        if (fill || uniform) {
          items.push({ t: "box", ...r, fill, line: uniform ? { color: bc[0], w: bw[0] } : null, radius });
        }
        if (!uniform) {
          // Partial borders (table cells): draw each side as a thin bar.
          bw.forEach((w, i) => {
            if (!w || !bc[i]) return;
            const side = [
              { x: r.x, y: r.y, w: r.w, h: w },
              { x: r.x + r.w - w, y: r.y, w, h: r.h },
              { x: r.x, y: r.y + r.h - w, w: r.w, h: w },
              { x: r.x, y: r.y, w, h: r.h },
            ][i];
            items.push({ t: "box", ...side, fill: bc[i], line: null, radius: 0 });
          });
        }

        // Text block: every child node is inline and there is text.
        const kids = [...child.childNodes];
        if (hasText(child) && kids.every(isInline)) {
          const runs = [];
          const collect = (node) => {
            if (node.nodeType === 3) {
              const text = node.textContent.replace(/\s+/g, " ");
              if (!text) return;
              const ps = getComputedStyle(node.parentElement);
              runs.push({
                text,
                bold: parseInt(ps.fontWeight, 10) >= 600,
                italic: ps.fontStyle === "italic",
                color: parseColor(ps.color),
                size: parseFloat(ps.fontSize),
              });
            } else if (node.tagName === "BR") {
              runs.push({ br: true });
            } else {
              node.childNodes.forEach(collect);
            }
          };
          kids.forEach(collect);
          // Trim leading and trailing spaces of the block.
          if (runs.length && runs[0].text) runs[0].text = runs[0].text.replace(/^ /, "");
          const last = runs[runs.length - 1];
          if (last && last.text) last.text = last.text.replace(/ $/, "");
          const pad = ["Top", "Right", "Bottom", "Left"].map((s) => parseFloat(cs["padding" + s]) || 0);
          const fs = parseFloat(cs.fontSize);
          const lh = cs.lineHeight === "normal" ? fs * 1.2 : parseFloat(cs.lineHeight);
          const lines = Math.max(1, Math.round((r.h - pad[0] - pad[2] - bw[0] - bw[2]) / lh));
          items.push({
            t: "text",
            x: r.x + pad[3] + bw[3],
            y: r.y + pad[0] + bw[0],
            w: r.w - pad[1] - pad[3] - bw[1] - bw[3],
            h: r.h - pad[0] - pad[2] - bw[0] - bw[2],
            runs,
            align: { start: "left", left: "left", center: "center", right: "right", end: "right", justify: "justify" }[cs.textAlign] || "left",
            lh,
            lines,
            spacing: parseFloat(cs.letterSpacing) || 0,
            tag: child.tagName,
            // List items: the marker sits in the list's left padding.
            bulletIndent: child.tagName === "LI" ? parseFloat(getComputedStyle(child.parentElement).paddingLeft) || 0 : 0,
          });
          continue; // Inline children are already in the runs.
        }
        walk(child);
      }
    };
    walk(sec);
    return { id: sec.id, bg: parseColor(getComputedStyle(sec).backgroundColor), items, notes: notes.trim() };
  });
}

async function iconPng(name, hex, sizePx) {
  const Comp = Pi["Pi" + name];
  if (!Comp) throw new Error("No icon for " + name);
  const svg = renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: 256 }));
  const buf = await sharp(Buffer.from(svg)).resize(Math.max(256, sizePx * 4)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--allow-file-access-from-files"] });
  const page = await browser.newPage();
  await page.setViewport({ width: 2000, height: 1200 });
  await page.goto("file:///" + path.resolve(htmlPath).replace(/\\/g, "/"), { waitUntil: "networkidle0" });
  await page.evaluate(() => document.fonts.ready);
  const fontOk = await page.evaluate(() => document.fonts.check("700 56px Poppins"));
  if (!fontOk) throw new Error("Poppins did not load: layout would not match the deck");
  const slides = await page.evaluate(extract);
  await browser.close();

  const deck = JSON.parse(fs.readFileSync(deckJsonPath, "utf8"));
  const sectionStart = {};
  Object.values(deck.sections || {}).forEach((s, i) => (sectionStart[s.start] = s.description || "Section " + (i + 1)));

  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.title = deck.title;
  pres.author = "Chitti.ai";
  pres.theme = { headFontFace: "Poppins", bodyFontFace: "Poppins" };

  const baseDir = path.dirname(path.resolve(htmlPath));
  let sectionTitle = null;
  let n = 0;
  for (const s of slides) {
    if (sectionStart[s.id]) {
      n += 1;
      sectionTitle = "Part " + n;
      pres.addSection({ title: sectionTitle });
    }
    const slide = pres.addSlide(sectionTitle ? { sectionTitle } : {});
    if (s.bg) slide.background = { color: s.bg.hex };
    for (const it of s.items) {
      const pos = { x: it.x * PX, y: it.y * PX, w: it.w * PX, h: it.h * PX };
      if (it.t === "box") {
        const opts = { ...pos };
        opts.fill = it.fill ? { color: it.fill.hex, transparency: Math.round((1 - it.fill.alpha) * 100) } : { type: "none" };
        opts.line = it.line ? { color: it.line.color.hex, width: it.line.w * PT, transparency: Math.round((1 - it.line.color.alpha) * 100) } : { type: "none" };
        let shape = pres.ShapeType.rect;
        if (it.radius > 0) {
          shape = pres.ShapeType.roundRect;
          opts.rectRadius = Math.min(it.radius * PX, Math.min(pos.w, pos.h) / 2);
        }
        slide.addShape(shape, opts);
      } else if (it.t === "arrow") {
        slide.addShape(pres.ShapeType.rightArrow, { ...pos, fill: { color: it.fill.hex }, line: { type: "none" } });
      } else if (it.t === "img") {
        const src = it.src.startsWith("file:///") ? decodeURI(it.src.slice(8)) : path.join(baseDir, it.src);
        slide.addImage({ path: src, ...pos, altText: it.alt });
      } else if (it.t === "icon") {
        slide.addImage({ data: await iconPng(it.name, it.color.hex, it.w), ...pos, altText: it.name + " icon" });
      } else if (it.t === "text") {
        const runs = [];
        it.runs.forEach((r, i) => {
          if (r.br) {
            if (runs.length) runs[runs.length - 1].options.breakLine = true;
            return;
          }
          runs.push({
            text: r.text,
            options: {
              bold: r.bold,
              italic: r.italic,
              color: r.color ? r.color.hex : "3E4862",
              fontSize: r.size * PT,
              charSpacing: it.spacing ? it.spacing * PT : undefined,
            },
          });
        });
        // A little extra width absorbs font-metric differences between Chrome and PowerPoint.
        // Centred and right-aligned text grows on both sides or to the left, so its anchor stays put.
        // Left-aligned text keeps a small margin so it cannot run past its card.
        const extra = (it.align === "center" ? Math.max(8, it.w * 0.06) : 8) * PX;
        const shift = it.align === "center" ? extra / 2 : it.align === "right" ? extra : 0;
        const ind = it.bulletIndent * PX;
        if (ind) runs.forEach((r) => (r.options.bullet = { indent: it.bulletIndent * PT }));
        slide.addText(runs, {
          x: pos.x - ind - shift,
          y: pos.y,
          w: pos.w + extra + ind,
          h: pos.h,
          margin: 0,
          fontFace: "Poppins",
          align: it.align,
          valign: "top",
          lineSpacing: it.lh * PT,
          isTextBox: true,
          fit: "none",
          wrap: true,
        });
      }
    }
    if (s.notes) slide.addNotes(s.notes);
  }
  // Drop the folder entries pptxgenjs writes: cloud storage can fail to open files that have them.
  const JSZip = require("jszip");
  // (JSZip's remove() on a folder also removes its files, so copy the files into a new archive.)
  const src = await JSZip.loadAsync(await pres.write({ outputType: "nodebuffer" }));
  const out = new JSZip();
  for (const [name, entry] of Object.entries(src.files)) {
    if (!entry.dir) out.file(name, await entry.async("nodebuffer"), { createFolders: false });
  }
  fs.writeFileSync(outPath, await out.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", outPath, "slides:", slides.length);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
