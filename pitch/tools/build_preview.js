// Build a static preview page from a Slides project folder, for convert.js.
// Usage: node build_preview.js <deckDir> <out.html>
// <deckDir> holds project/deck.json, project/deck.css, project/slides/*.html and assets/.
const fs = require("fs");
const path = require("path");

const [, , deckDir, outPath] = process.argv;
const deck = JSON.parse(fs.readFileSync(path.join(deckDir, "project/deck.json"), "utf8"));
const css = fs.readFileSync(path.join(deckDir, "project/deck.css"), "utf8");

// Map blob ids to asset files (see pitch/README.md).
const BLOBS = {
  "0b5722a1379c064bf69c8e869cbfa7e8": "chitti-logo.png",
  "4bd560c19ab3dde139fb8c95b1151ddf": "chitti-logo.png",
  a87bbc7423fd1d70027f05d080f3e182: "insulator.png",
};
const assets = path.join(deckDir, "assets").replace(/\\/g, "/");

const slides = deck.order.map((id) => {
  let html = fs.readFileSync(path.join(deckDir, "project/slides", id + ".html"), "utf8");
  html = html.replace(/\/_blob\/([0-9a-f]{32})/g, (m, b) => {
    if (!BLOBS[b]) throw new Error("Unknown blob " + b + " in " + id);
    return "file:///" + assets + "/" + BLOBS[b];
  });
  return html;
});

const head = `<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Poppins:ital,wght@0,400;0,500;0,600;0,700;1,400;1,600&display=swap">
<style>* { margin: 0 } body { font: 32px/1.2 sans-serif; }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate; }
aside { display: none !important } h1{font-size:96px;font-weight:600} h2{font-size:64px;font-weight:600} h3{font-size:44px;font-weight:600}
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 } x-shape, x-icon { display: block }
ul, ol { padding-left: 1.2em }
</style><style>${css}</style><style>*{animation:none!important}</style></head><body>`;

fs.writeFileSync(outPath, head + slides.join("\n") + "</body></html>");
console.log("preview:", outPath, slides.length, "slides");
