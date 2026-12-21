# Shared by the installer and portable builder. Full preserves the legacy defaults.
function Get-MangaEngineProfile {
    param([ValidateSet("Full", "MTU", "Koharu", "Lite")][string]$Name = "Full")
    $mtu = $Name -in @("Full", "MTU")
    $koharu = $Name -in @("Full", "Koharu")
    $dirs = @("agent-harness")
    if ($koharu) { $dirs += "koharu-harness" }
    if ($mtu) { $dirs += "manga_translator" }
    [pscustomobject]@{ Name = $Name; MTU = $mtu; Koharu = $koharu; CodeDirs = $dirs }
}
