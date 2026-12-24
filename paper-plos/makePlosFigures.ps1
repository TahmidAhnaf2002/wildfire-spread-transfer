# Turn the paper's figure PDFs into the TIFF files PLOS asks for:
# 300 dpi, RGB, flattened on white, LZW compression, named Fig4 and Fig5.
# Fig1-Fig3 are drawn by makePlosCharts.py; run both.
# PLOS limits: width 6.68-19.05 cm, height at most 22.23 cm, 10 MB a file.
# We aim for 13.2 cm wide, which is the width of the PLOS text column.

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$out  = Join-Path $PSScriptRoot 'figures'
New-Item -ItemType Directory -Force -Path $out | Out-Null

# Fig number -> source PDF, in the order they are cited in the manuscript.
$figures = [ordered]@{
  'Fig4' = 'paper-rsase\figures\fig10-calibration-sharp.pdf'
  'Fig5' = 'paper-rsase\figures\fig8-example-tiles-sharp.pdf'
}

$dpi       = 300
$widthCm   = 13.2
$maxHeight = [int][math]::Floor(22.23 / 2.54 * $dpi)   # 2625 px
$widthPx   = [int][math]::Round($widthCm / 2.54 * $dpi) # 1559 px

Add-Type -AssemblyName System.Runtime.WindowsRuntime
Add-Type -AssemblyName System.Drawing
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() |
  Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
                 $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$asTaskAction = ([System.WindowsRuntimeSystemExtensions].GetMethods() |
  Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
                 $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' })[0]
function Await($op, $type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(); $t.Result }
function AwaitAction($op)  { $asTaskAction.Invoke($null, @($op)).Wait() }

[Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType = WindowsRuntime] | Out-Null
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null

$tiffCodec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() |
             Where-Object { $_.MimeType -eq 'image/tiff' }

foreach ($name in $figures.Keys) {
  $src = Join-Path $repo $figures[$name]
  if (-not (Test-Path $src)) { throw "missing source: $src" }

  $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($src)) ([Windows.Storage.StorageFile])
  $pdf  = Await ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
  if ($pdf.PageCount -ne 1) { throw "$name has $($pdf.PageCount) pages; a PLOS figure must be one page" }
  $page = $pdf.GetPage(0)

  # render to PNG at the target pixel width
  $tmpPath = Join-Path $env:TEMP "$name-plos.png"
  $tmp  = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync((New-Item -ItemType File -Path $tmpPath -Force).FullName)) ([Windows.Storage.StorageFile])
  $stream = Await ($tmp.OpenAsync([Windows.Storage.FileAccessMode]::ReadWrite)) ([Windows.Storage.Streams.IRandomAccessStream])
  $opts = New-Object Windows.Data.Pdf.PdfPageRenderOptions
  $opts.DestinationWidth = $widthPx
  AwaitAction ($page.RenderToStreamAsync($stream, $opts))
  $stream.Dispose()

  # flatten onto white, drop the alpha channel, tag 300 dpi, save as LZW TIFF
  $png  = [System.Drawing.Image]::FromFile($tmpPath)
  $flat = New-Object System.Drawing.Bitmap($png.Width, $png.Height, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
  $flat.SetResolution($dpi, $dpi)
  $g = [System.Drawing.Graphics]::FromImage($flat)
  $g.Clear([System.Drawing.Color]::White)
  $g.DrawImage($png, 0, 0, $png.Width, $png.Height)
  $g.Dispose(); $png.Dispose()

  if ($flat.Height -gt $maxHeight) { throw "$name is $($flat.Height) px tall, over the PLOS limit of $maxHeight" }

  $params = New-Object System.Drawing.Imaging.EncoderParameters(1)
  $params.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter(
      [System.Drawing.Imaging.Encoder]::Compression,
      [long][System.Drawing.Imaging.EncoderValue]::CompressionLZW)
  $dest = Join-Path $out "$name.tif"
  $flat.Save($dest, $tiffCodec, $params)
  $size = (Get-Item $dest).Length
  "{0}: {1} x {2} px, {3:N1} x {4:N1} cm at {5} dpi, {6:N1} MB" -f `
    $name, $flat.Width, $flat.Height, ($flat.Width / $dpi * 2.54), ($flat.Height / $dpi * 2.54), $dpi, ($size / 1MB)
  if ($size -gt 10MB) { throw "$name is over the 10 MB PLOS limit" }
  $flat.Dispose()
  Remove-Item $tmpPath -Force
}
