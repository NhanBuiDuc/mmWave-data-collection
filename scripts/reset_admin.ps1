# reset_admin.ps1 - Administrator part of the radar reset (radarpipe reset does the rest).
#
#   powershell -ExecutionPolicy Bypass -File scripts\reset_admin.ps1 [-RemoveGhosts] [-NoUsbRestart]
#
# 1. Ethernet: IP 192.168.33.30/24 on the adapter the DCA1000 is plugged into, network profile
#    Private (Windows resets it to Public after every replug and then drops the DCA1000 replies)
# 2. Firewall: inbound UDP from 192.168.33.180 to ports 4096/4098 ("DCA1000 UDP")
# 3. USB: restart the radar CP2105 and the DCA1000 FTDI devices (frees stuck COM handles)
# 4. -RemoveGhosts: delete COM ports of devices that are no longer present (COM7..COM16 ...)
param([switch]$RemoveGhosts, [switch]$NoUsbRestart, [string]$EthAlias = 'Ethernet')

$PcIp, $DcaIp, $Rule = '192.168.33.30', '192.168.33.180', 'DCA1000 UDP'
$UsbIds = '^USB\\VID_10C4&PID_EA70\\|^USB\\VID_0451&PID_FD03\\'        # radar CP2105, DCA1000 FTDI
$GhostIds = 'VID_10C4&PID_EA70|VID_0451&PID_FD03|VID_0451.PID_FD03|VID_0403&PID_6010|VID_0403.PID_6010'

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    $args2 = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-NoExit', '-File', "`"$PSCommandPath`"", '-EthAlias', $EthAlias)
    if ($RemoveGhosts) { $args2 += '-RemoveGhosts' }
    if ($NoUsbRestart) { $args2 += '-NoUsbRestart' }
    Write-Host 'Asking for Administrator rights (UAC)...' -ForegroundColor Yellow
    Start-Process powershell.exe -Verb RunAs -ArgumentList $args2
    return
}
function Say($ok, $text) { Write-Host ("  [{0}] {1}" -f $(if ($ok) { 'OK  ' } else { 'FAIL' }), $text) -ForegroundColor $(if ($ok) { 'Green' } else { 'Red' }) }

Write-Host "`n=== 1. Ethernet ($EthAlias)" -ForegroundColor Cyan
$nic = Get-NetAdapter -Name $EthAlias -ErrorAction SilentlyContinue
if (-not $nic) { Say $false "no adapter named $EthAlias (use -EthAlias)"; return }
Say ($nic.Status -eq 'Up') "link $($nic.Status) $($nic.LinkSpeed)"
if (-not (Get-NetIPAddress -InterfaceAlias $EthAlias -IPAddress $PcIp -ErrorAction SilentlyContinue)) {
    New-NetIPAddress -InterfaceAlias $EthAlias -IPAddress $PcIp -PrefixLength 24 | Out-Null
}
Say $true "IP $PcIp/24"
Set-NetConnectionProfile -InterfaceAlias $EthAlias -NetworkCategory Private -ErrorAction SilentlyContinue
$cat = (Get-NetConnectionProfile -InterfaceAlias $EthAlias -ErrorAction SilentlyContinue).NetworkCategory
Say ($cat -eq 'Private') "network profile $cat"

Write-Host "`n=== 2. Firewall" -ForegroundColor Cyan
if (-not (Get-NetFirewallRule -DisplayName $Rule -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName $Rule -Direction Inbound -Protocol UDP -LocalPort 4096, 4098 `
        -RemoteAddress $DcaIp -Action Allow -Profile Any | Out-Null
}
Say $true "rule '$Rule' (inbound UDP 4096/4098 from $DcaIp)"

if (-not $NoUsbRestart) {
    Write-Host "`n=== 3. USB restart" -ForegroundColor Cyan
    Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match $UsbIds } | ForEach-Object {
        $r = pnputil /restart-device "$($_.InstanceId)" 2>&1
        Say ($LASTEXITCODE -eq 0) "$($_.FriendlyName)"
    }
    Start-Sleep -Seconds 3
}

if ($RemoveGhosts) {
    Write-Host "`n=== 4. Remove ghost devices" -ForegroundColor Cyan
    Get-PnpDevice | Where-Object { -not $_.Present -and $_.InstanceId -match $GhostIds } | ForEach-Object {
        pnputil /remove-device "$($_.InstanceId)" | Out-Null
        Say ($LASTEXITCODE -eq 0) "removed $($_.FriendlyName)"
    }
}

Write-Host "`nDone. Next (normal window): radarpipe reset, then radarpipe live --cfg configs\base_line.cfg" -ForegroundColor Cyan
