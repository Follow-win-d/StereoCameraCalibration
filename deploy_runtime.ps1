param(
    [string]$QtBin = "D:\Qt\Qt5.13.0\5.13.0\msvc2017_64\bin",
    [string]$QtPlugins = "D:\Qt\Qt5.13.0\5.13.0\msvc2017_64\plugins",
    [string]$OpenCvBin = ".\third_party\opencv\x64\vc16\bin",
    [string]$Target = ".\bin"
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $Target | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Target "platforms") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $Target "imageformats") | Out-Null

$qtDlls = @("Qt5Core.dll", "Qt5Gui.dll", "Qt5Widgets.dll")
foreach ($dll in $qtDlls) {
    Copy-Item -LiteralPath (Join-Path $QtBin $dll) -Destination (Join-Path $Target $dll) -Force
}

Copy-Item -LiteralPath (Join-Path $QtPlugins "platforms\qwindows.dll") -Destination (Join-Path $Target "platforms\qwindows.dll") -Force

$imageDlls = @("qjpeg.dll", "qgif.dll", "qico.dll")
foreach ($dll in $imageDlls) {
    $source = Join-Path $QtPlugins ("imageformats\" + $dll)
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination (Join-Path $Target ("imageformats\" + $dll)) -Force
    }
}

Copy-Item -LiteralPath (Join-Path $OpenCvBin "opencv_world4100.dll") -Destination (Join-Path $Target "opencv_world4100.dll") -Force

Write-Host "Runtime files copied to $Target"
