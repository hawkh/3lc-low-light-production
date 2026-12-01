// Screenshot each HTML slide and pair it with the PowerPoint render, 3 pairs per sheet.
// Usage: node compare.js <preview.html> <renderDir> <outPrefix>
const path = require("path");
const fs = require("fs");
const puppeteer = require("puppeteer-core");
const sharp = require("sharp");

const [, , htmlPath, renderDir, prefix] = process.argv;
(async () => {
  const browser = await puppeteer.launch({ executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe", headless: true });
  const page = await browser.newPage();
  await page.setViewport({ width: 1920, height: 1080 });
  await page.goto("file:///" + path.resolve(htmlPath).replace(/\\/g, "/"), { waitUntil: "networkidle0" });
  await page.evaluate(() => document.fonts.ready);
  const secs = await page.$$("body > section");
  const W = 800, H = 450;
  const pairs = [];
  for (let i = 0; i < secs.length; i++) {
    const html = await sharp(await secs[i].screenshot()).resize(W, H).png().toBuffer();
    const ppt = await sharp(path.join(renderDir, `slide-${String(i + 1).padStart(2, "0")}.png`)).resize(W, H).png().toBuffer();
    pairs.push([html, ppt]);
  }
  await browser.close();
  for (let s = 0; s * 3 < pairs.length; s++) {
    const chunk = pairs.slice(s * 3, s * 3 + 3);
    const comp = [];
    chunk.forEach(([a, b], r) => {
      comp.push({ input: a, left: 0, top: r * (H + 10) });
      comp.push({ input: b, left: W + 10, top: r * (H + 10) });
    });
    const out = `${prefix}-${s + 1}.png`;
    await sharp({ create: { width: 2 * W + 10, height: chunk.length * (H + 10), channels: 3, background: "#FF00FF" } })
      .composite(comp).png().toFile(out);
    console.log(path.resolve(out));
  }
})();
