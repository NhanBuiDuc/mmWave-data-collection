# make_unidentified_private.ps1 - run ONCE (asks for Administrator).
#
# Windows puts every "Unidentified network" (like the direct cable to the DCA1000) in the Public
# profile after each replug, and the Public profile drops the DCA1000's UDP replies. This sets the
# local policy "Network List Manager Policies > Unidentified Networks > Location type = Private"
# (the registry form of that policy, since Windows Home has no secpol.msc). Identified networks
# (home / cafe Wi-Fi) keep their own profile.
#
#   powershell -ExecutionPolicy Bypass -File scripts\make_unidentified_private.ps1          # apply
#   powershell -ExecutionPolicy Bypass -File scripts\make_unidentified_private.ps1 -Undo    # revert
param([switch]$Undo)

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-NoExit', '-File', "`"$PSCommandPath`"")
    if ($Undo) { $a += '-Undo' }
    Start-Process powershell.exe -Verb RunAs -ArgumentList $a
    return
}

# well-known signature key of the "Unidentified Networks" policy entry
$key = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows NT\CurrentVersion\NetworkList\Signatures\' +
       '010103000F0000F0010000000F0000F0C967A3643C3AD745950DA7859209176EF5B87C875FA20DF21951640E807D7C24'
if ($Undo) {
    Remove-Item -Path $key -Recurse -ErrorAction SilentlyContinue
    Write-Host 'Policy removed: unidentified networks use the Windows default (Public) again.' -ForegroundColor Yellow
    return
}
New-Item -Path $key -Force | Out-Null
New-ItemProperty -Path $key -Name Category -PropertyType DWord -Value 1 -Force | Out-Null   # 1 = Private
New-ItemProperty -Path $key -Name CategoryReadOnly -PropertyType DWord -Value 0 -Force | Out-Null
Get-NetConnectionProfile | Where-Object { $_.Name -eq 'Unidentified network' } |
    ForEach-Object { Set-NetConnectionProfile -InterfaceIndex $_.InterfaceIndex -NetworkCategory Private }
Get-NetConnectionProfile | Format-Table InterfaceAlias, Name, NetworkCategory -AutoSize
Write-Host 'Done: unidentified networks (the DCA1000 cable) are Private from now on, also after replugging.' -ForegroundColor Green
