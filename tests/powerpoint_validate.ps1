param(
    [Parameter(Mandatory = $true)][string]$InputPptx,
    [Parameter(Mandatory = $true)][string]$OutputPptx,
    [Parameter(Mandatory = $true)][string]$ExportDir
)

$source = (Resolve-Path -LiteralPath $InputPptx).Path
$output = [System.IO.Path]::GetFullPath($OutputPptx)
$exports = [System.IO.Path]::GetFullPath($ExportDir)
New-Item -ItemType Directory -Path $exports -Force | Out-Null
$ppt = $null
$presentation = $null
try {
    $ppt = New-Object -ComObject PowerPoint.Application
    $presentation = $ppt.Presentations.Open($source, $false, $false, $false)
    try { $presentation.DoNotCompressPictures = $true } catch {}
    $presentation.SaveAs($output, 24)
    foreach ($page in @(1, 8, 17, 30)) {
        $slide = $presentation.Slides.Item($page)
        $png = Join-Path $exports ('slide-{0:D2}.png' -f $page)
        $slide.Export($png, 'PNG', 3840, 2160)
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($slide)
    }
    [pscustomobject]@{
        SlideCount = $presentation.Slides.Count
        SlideWidthPoints = $presentation.PageSetup.SlideWidth
        SlideHeightPoints = $presentation.PageSetup.SlideHeight
        Output = $output
        OutputBytes = (Get-Item -LiteralPath $output).Length
        ExportCount = (Get-ChildItem -LiteralPath $exports -Filter '*.png' -File).Count
    }
}
finally {
    if ($presentation) {
        $presentation.Close()
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($presentation)
    }
    if ($ppt) {
        $ppt.Quit()
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($ppt)
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
