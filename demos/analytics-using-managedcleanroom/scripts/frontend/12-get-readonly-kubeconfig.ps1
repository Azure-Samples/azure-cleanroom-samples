<#
.SYNOPSIS
    Step 12.1 [OWNER] - Get the read-only kubeconfig for Grafana access.

.DESCRIPTION
    Calls the ARM *action* getReadonlyKubeConfig on the collaboration and writes
    a decoded kubeconfig to disk. Unlike Steps 03-11 (frontend/dataplane), this
    is an ARM control-plane action, so it uses `az rest` against management.azure.com
    and needs the ARM collaboration coordinates (resource group + name).

    After this, open Grafana with the existing demo script:
        ./scripts/12-open-grafana-dashboard.ps1 -KubeConfigPath ./readonly.kubeconfig

    Mirrors README-API.md Step 12.1 "Get Readonly Kubeconfig".

.PARAMETER resourceGroup
    Resource group of the collaboration ARM resource ($collabRg).

.PARAMETER collaborationName
    ARM collaboration resource name ($collabName).

.PARAMETER OutFile
    Path to write the decoded kubeconfig (default: ./readonly.kubeconfig).

.PARAMETER apiVersion
    Microsoft.CleanRoom ARM API version (default: 2026-12-31-preview).

.EXAMPLE
    ./12-get-readonly-kubeconfig.ps1 -resourceGroup cr-collab-rg -collaborationName collab1
#>
param(
    [Parameter(Mandatory)][string]$resourceGroup,
    [Parameter(Mandatory)][string]$collaborationName,
    [string]$OutFile = "./readonly.kubeconfig",
    [string]$Subscription,
    [string]$apiVersion = "2026-12-31-preview",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot/../common/Invoke-Collaboration.ps1"
$context = Get-CollaborationContext -ResourceGroup $resourceGroup `
    -CollaborationName $collaborationName -Subscription $Subscription `
    -ApiVersion $apiVersion -DryRun:$DryRun

$kc = Invoke-Collaboration -Context $context -Method POST -Action getReadonlyKubeConfig -Body @{}
if ($DryRun) {
    Write-Host "[DRY-RUN] Would decode kubeconfig and write to $OutFile"
    return
}
if ([string]::IsNullOrWhiteSpace($kc.kubeconfig)) {
    throw "ARM returned no read-only kubeconfig."
}

$bytes = [Convert]::FromBase64String($kc.kubeconfig)
[System.Text.Encoding]::UTF8.GetString($bytes) | Out-File $OutFile -Encoding utf8

Write-Host "Read-only kubeconfig written to $OutFile"
Write-Host "Next: ./scripts/12-open-grafana-dashboard.ps1 -KubeConfigPath $OutFile"
