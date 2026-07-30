param([switch]$Install)

if (-not $Install) {
    Write-Host '为保护现有桌面版本，本脚本默认不执行任何修改。'
    Write-Host '确认要让桌面快捷方式指向此 V2 工作副本时，请运行：'
    Write-Host '.\更新桌面快捷方式.ps1 -Install'
    exit 0
}

$WshShell = New-Object -ComObject WScript.Shell
$Desktop = [Environment]::GetFolderPath('Desktop')
$Shortcut = $WshShell.CreateShortcut((Join-Path $Desktop 'EDSR AI 图像增强 V2.lnk'))
$Shortcut.TargetPath = Join-Path $PSScriptRoot '启动EDSR.bat'
$Shortcut.WorkingDirectory = $PSScriptRoot
$Shortcut.IconLocation = Join-Path $PSScriptRoot 'edsr_icon.ico'
$Shortcut.Description = 'EDSR V2 图片型PPT高清增强'
$Shortcut.Save()
Write-Host '已创建独立的 V2 快捷方式；原快捷方式未覆盖。'
