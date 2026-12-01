# Export every slide of a .pptx to PNG through PowerPoint, for visual checks.
# Usage: powershell -File render.ps1 <deck.pptx> <outDir>
param([string]$Deck, [string]$OutDir)
$Deck = (Resolve-Path $Deck).Path
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
$app = New-Object -ComObject PowerPoint.Application
try {
    # Open read-only, untitled, without a window.
    $pres = $app.Presentations.Open($Deck, -1, 0, 0)
    $i = 0
    foreach ($s in $pres.Slides) {
        $i++
        $s.Export((Join-Path $OutDir ("slide-{0:D2}.png" -f $i)), "PNG", 1600, 900)
    }
    $pres.Close()
    Write-Output "exported $i slides to $OutDir"
} finally {
    $app.Quit()
}
