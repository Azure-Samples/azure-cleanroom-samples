# Big Data Analytics — REST API (`az rest` + `Invoke-RestMethod`)

For reusable wrappers covering this guide's ARM and frontend operations, see
[Fast Setup Scripts](scripts/README-SCRIPTS.md) and the
[frontend script reference](scripts/frontend/README.md).

This guide uses **`az rest`** for ARM collaboration operations and
**`Invoke-RestMethod`** for frontend service operations, with the same helper
scripts for Azure resource provisioning.

For the CLI variant using `az managedcleanroom`, see [README-CLI.md](README-CLI.md).

---

## Scenario

Woodgrove is an advertiser that wants to generate target audience segments by
performing an overlap analysis with a media publisher, Northwind. Both parties
contribute sensitive datasets to an
[Azure Confidential Clean Room](https://learn.microsoft.com/en-us/azure/confidential-computing/confidential-clean-rooms)
where a Spark SQL query joins the data, computes the overlap, and writes the
results — all without either party exposing raw data to the other.

This is only a sample scenario. You can try any scenario of your choice by
providing your own data and query.

## Overview

| Aspect | Details |
|---|---|
| **API mode** | `az rest` (ARM) + `Invoke-RestMethod` (frontend) |
| **Data Encryption** | SSE (Microsoft Managed Keys) or [CPK](https://learn.microsoft.com/en-us/azure/storage/common/storage-service-encryption#about-encryption-key-management) (Customer Provided Keys) |
| **Parties** | Woodgrove (owner / advertiser), Northwind (publisher) |
| **Data format** | CSV (Parquet and JSON also supported) |
| **Query engine** | Confidential Spark SQL |

### Parties Involved

| Party | Role |
|:---|:---|
| **Woodgrove** | Clean room **owner** — creates the collaboration, invites Northwind, publishes the query, runs it, and retrieves results. Also contributes sensitive first-party user data. |
| **Northwind** | Data **publisher** — accepts the invitation and contributes sensitive subscriber data which can be matched with Woodgrove's data to identify common users. |

### Which Party Runs Which Step?

| Step | Woodgrove | Northwind | Notes |
|:-----|:---------:|:---------:|:------|
| 01 — Prerequisites | &#10003; | &#10003; | Both authenticate and set variables |
| 02 — Create collaboration | &#10003; | | Owner only (ARM) |
| 03 — Accept invitation | | &#10003; | Each invited collaborator |
| 04 — Provision resources | &#10003; | &#10003; | Independent resource groups |
| 05 — OIDC identity | &#10003; | &#10003; | Federated credential per collaborator |
| 06 — Publish datasets | &#10003; (input + output) | &#10003; (input only) | Woodgrove also publishes output |
| 07 — Publish query | &#10003; | | Woodgrove proposes queries |
| 08 — Approve query | &#10003; | &#10003; | All affected collaborators vote |
| 09 — Execute query | &#10003; | | Woodgrove triggers execution |
| 10 — Monitor query | &#10003; | &#10003; | Any collaborator can poll |
| 11 — Results & audit | &#10003; | &#10003; | Woodgrove downloads; both view audit |
| 12 — Grafana dashboards | &#10003; | | Owner monitors via admin credentials |

---

## Table of Contents

- [Scenario](#scenario)
- [Overview](#overview)
- [Step 01: Prerequisites](#step-01-prerequisites) `[ALL]`
  - [1.1 Requirements](#11-requirements)
    - [IMPORTANT: Capacity planning for query execution](#important-capacity-planning-for-query-execution)
  - [1.2 Terminal T1 (Owner) — Variables](#12-terminal-t1-owner--variables)
  - [1.3 One-Time Owner Setup](#13-one-time-owner-setup)
  - [1.4 Each Collaborator Terminal — Variables](#14-each-collaborator-terminal--variables)
  - [1.5 Acquire Token & Extract OID](#15-acquire-token--extract-oid-each-collaborator) `[EACH COLLABORATOR]`
- [Step 02: Create Collaboration](#step-02-create-collaboration) `[OWNER]`
  - [2.1 Create Resource Group](#21-create-resource-group)
  - [2.2 Create Collaboration](#22-create-collaboration)
  - [2.3 Enable Analytics Workload](#23-enable-analytics-workload)
  - [2.4 Add More Collaborators (Optional)](#24-add-more-collaborators-optional)
- [Step 03: Accept Invitations](#step-03-accept-invitations) `[EACH COLLABORATOR]`
- [Step 04: Provision Resources & Upload Data](#step-04-provision-resources--upload-data) `[EACH COLLABORATOR]`
- [Step 05: OIDC Identity & Access](#step-05-oidc-identity--access) `[EACH COLLABORATOR]`
- [Step 06: Publish Datasets](#step-06-publish-datasets) `[EACH COLLABORATOR]`
  - [6.1 Build Dataset Body JSON](#61-build-dataset-body-json)
  - [6.2 Publish Input Dataset](#62-publish-input-dataset)
  - [6.3 Publish Output Dataset (Woodgrove only)](#63-publish-output-dataset-woodgrove-only)
  - [6.4 Prepare CPK Keys (CPK mode only)](#64-prepare-cpk-keys-cpk-mode-only)
- [Step 07: Publish Query](#step-07-publish-query) `[WOODGROVE]`
- [Step 08: Approve Query](#step-08-approve-query) `[EACH COLLABORATOR]`
- [Step 09: Execute Query](#step-09-execute-query) `[WOODGROVE]`
- [Cancel a Query](#cancel-a-query) `[WOODGROVE]`
- [Step 10: Monitor Query](#step-10-monitor-query) `[ANY]`
  - [10.1 Query execution troubleshooting](#101-query-execution-troubleshooting)
- [Step 11: Results & Audit](#step-11-results--audit) `[WOODGROVE]`
- [Step 12: Grafana Dashboards](#step-12-grafana-dashboards) `[OWNER]`
- [Appendix A: Federated Credential Subject Reference](#appendix-a-federated-credential-subject-reference)
- [Appendix B: Troubleshooting](#appendix-b-troubleshooting)
- [Appendix C: CPK Deep Dive](#appendix-c-cpk-deep-dive)
- [Appendix D: Dataset Schema Reference](#appendix-d-dataset-schema-reference)
- [Appendix E: Query Structure Reference](#appendix-e-query-structure-reference)
- [Appendix F: REST API Endpoint Reference](#appendix-f-rest-api-endpoint-reference)
- [Appendix G: Collaboration Management](#appendix-g-collaboration-management)
    - [Get Collaboration State and Versions](#get-collaboration-state-and-versions)
    - [Upgrade to the Latest Available Version](#upgrade-to-the-latest-available-version)
    - [Force Recover](#force-recover)
    - [Delete Collaboration](#delete-collaboration)
- [Appendix: App-Based Authentication (SPN)](#appendix-app-based-authentication-spn)

---

## Step 01: Prerequisites `[ALL]`

### 1.1 Requirements

| Requirement | Details |
|---|---|
| Azure CLI | 2.75.0+ |
| PowerShell | 7.x+ |
| MSAL.PS module | `Install-Module MSAL.PS -Scope CurrentUser -Force` |
| azcopy | v10+ (CPK mode only) |
| kubectl | Latest stable |

> The `managedcleanroom` CLI extension is **not required** for this guide.

#### IMPORTANT: Capacity planning for query execution

Complete capacity planning in `$resourceLocation` before creating the
collaboration. The AKS SKU and node-pool size are creation-time settings and
cannot be updated later.

Two distinct quota checks apply:

- **Collaboration creation requires:**
  - 12 Ddsv5 vCPUs for AKS.
  - 4 Confidential ACI vCPUs.
  - 2 Confidential container groups.
  - 1 Standard ACI vCPU.
  - 1 Standard container group.
- **Query execution:** Requires additional Confidential ACI vCPU and container
  group quota based on the selected `scaleSku` and planned query concurrency.

The regional Confidential ACI placement failure described in the
troubleshooting section primarily affects query runs. It is distinct from a
collaboration creation failure caused by insufficient AKS or consortium CACI
quota.

**1. Select a query scale SKU based on input data size.**

| Input data processed by the query | `scaleSku` |
|---|---|
| Less than 300 GB | `small` |
| 300–600 GB | `medium` |
| More than 600 GB | `large` |

> **Preview:** `large` is not ready for production use. Validate it with your
> workload before relying on it.

**2. Review the supported collaboration capacity.**

The service derives the internal scheduling capacity from `$aksSku` and
`$nodePoolSize`. The currently supported configuration is
`Standard_D4ds_v5` with three nodes. You can omit these settings to use their
defaults or set them explicitly when creating the collaboration. Ensure that
12 Ddsv5 vCPUs and the consortium-provisioning ACI quotas listed above are
available in the subscription in `$resourceLocation`. Also confirm that the
maximum parallel queries for the `scaleSku` chosen in step 1 meets your
requirement:

| `aksSku` | `nodePoolSize` | Max `small` queries | Max `medium` queries | Max `large` queries | Required Ddsv5 quota |
|---|---:|---:|---:|---:|---:|
| `Standard_D4ds_v5` | 3 | 10 | 5 | 3 | 12 vCPUs |

> [!IMPORTANT]
> Higher configurations with larger AKS SKUs and `nodePoolSize` values are
> possible but are not yet supported. Upcoming updates will enable greater
> parallelism and higher scale.

**3. Calculate the Confidential ACI quota required for query execution.**

Let `N` be the maximum number of parallel queries you plan to run. Ensure the
subscription has the following Confidential ACI quota in `$resourceLocation`:

| `scaleSku` | Pods per query | Confidential vCPUs per query | Required Confidential vCPU quota | Required Confidential Container Groups quota |
|---|---:|---:|---:|---:|
| `small` | 6 | 34 | `34 × N` | `6 × N` |
| `medium` | 11 | 64 | `64 × N` | `11 × N` |
| `large` | 21 | 124 | `124 × N` | `21 × N` |

Actual runnable parallelism is the lower of the collaboration capacity above and
the available Confidential ACI quota. Leave headroom for retries,
terminating pods, other subscription workloads, and regional Confidential ACI
availability; these values are planning ceilings, not throughput guarantees.

The examples below target the **production RP and frontend** in `westus`, with
collaboration resources in `westus`. Choose a supported resource region where your
subscription has sufficient quota. ARM requests use `2026-12-31-preview`;
the frontend API version is separate and remains `2026-03-01-preview`.

### 1.2 Terminal T1 (Owner) — Variables

```powershell
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
az login
az account set --subscription "<owner-subscription-id>"
$account = az account show -o json | ConvertFrom-Json
$subscription = $account.id
$tenantId = $account.tenantId

$rpLocation = "westus"
$resourceLocation = "westus"   # Location where AKS, Container Groups, and all required resources are created
$aksSku = "Standard_D4ds_v5"
$nodePoolSize = 3
# Supported resourceLocation values:
# centralindia, eastasia, eastus, eastus2, germanywestcentral, italynorth,
# japaneast, northeurope, southcentralus, southeastasia, switzerlandnorth,
# uaenorth, westeurope, westus, westus2
$collabName = "<collaboration-name>"
$collabRg = "<collaboration-resource-group>"

# ARM API
$armEndpoint = "https://management.azure.com"
$armApiVersion = "2026-12-31-preview"
$collabArmUrl = "$armEndpoint/subscriptions/$subscription/resourceGroups/$collabRg/providers/Microsoft.CleanRoom/Collaborations/$collabName"
```

### 1.3 One-Time Owner Setup

Register the resource provider (only needed once per subscription):

```powershell
az provider register --namespace Microsoft.CleanRoom
az provider register --namespace Microsoft.ContainerService
```

### 1.4 Each Collaborator Terminal — Variables

Select the subscription that owns this persona's storage, Key Vault, and managed identity
before acquiring the frontend JWT. Different personas can use different subscriptions and
directories. If the directory is known, use `az login --tenant "<resource-tenant-id>"`.

```powershell
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
az login
az account set --subscription "<persona-subscription-id>"
$account = az account show -o json | ConvertFrom-Json
$subscription = $account.id
$tenantId = $account.tenantId

$location = "westus"
$EncryptionMode = "SSE"    # "SSE" or "CPK"
$iteration = 0

$persona = "woodgrove"                # "woodgrove" or "northwind"
$personaRg = "cr-e2e-$persona-rg"
$personaEmail = "<your-email>"

az group create --name $personaRg --location $location -o none 2>$null

$frontend = "https://prod-nonattested.workload-frontendwestus.cleanroom.cloudapp.azure.net"
$feApiVersion = "2026-03-01-preview"
$oidcStorageUrl = "https://cleanroomoidc.z22.web.core.windows.net"   # Required for tenants where Federated Identity Credentials with MI are blocked by policy; specify a whitelisted pre-provisioned storage account name. For other tenants, leave blank ("") and a new storage account will be provisioned by the scripts.

# Helper for all frontend REST calls (used throughout this guide)
function Invoke-Frontend {
    param([string]$Method = "GET", [string]$Path, [object]$Body)
    $feToken = (Get-Content $personaTokenFile -Raw).Trim()
    $headers = @{ Authorization = "Bearer $feToken"; "Content-Type" = "application/json" }
    $url = if ($Path) { "$frontend/collaborations/$Path" } else { "$frontend/collaborations" }
    if ($url -notmatch '\?') { $url += "?api-version=$feApiVersion" }
    else { $url += "&api-version=$feApiVersion" }
    $params = @{ Uri = $url; Method = $Method; Headers = $headers }
    if ($Body) {
        $params.Body = if ($Body -is [string]) { $Body } else { $Body | ConvertTo-Json -Depth 20 }
        $params.ContentType = "application/json"
    }
    return Invoke-RestMethod @params
}
```

> The `-nonattested` frontend uses standard, CA-issued TLS. Keep certificate
> verification enabled. TLS terminates outside the TEE at this endpoint, so it
> does not provide the attestation guarantee of the primary frontend endpoint.
> If you want TLS termination inside the TEE, set `$frontend` to the original
> production frontend endpoint:
> `https://prod.workload-frontendwestus.cleanroom.cloudapp.azure.net`.

### 1.5 Acquire Token & Extract OID `[EACH COLLABORATOR]`

#### 1.5.1 Acquire Token

For this walkthrough, use the selected resource subscription's `$tenantId` for frontend sign-in.
External / MSA users must have access to that directory as a member or guest. Selecting another
CLI subscription does not change an existing frontend token file; acquire the token after selection.

**Option A — MSAL device-code flow** (external / MSA accounts):

```powershell
$token = Get-MsalToken -ClientId "8a3849c1-81c5-4d62-b83e-3bb2bb11251a" `
    -TenantId $tenantId -Scopes "User.Read" -DeviceCode
$personaTokenFile = Join-Path ([System.IO.Path]::GetTempPath()) "msal-idtoken-$persona.txt"
$token.IdToken | Out-File -FilePath $personaTokenFile -NoNewline
```

**Option B — `az login`** (corporate @microsoft.com accounts):

```powershell
$personaTokenFile = Join-Path ([System.IO.Path]::GetTempPath()) "msal-idtoken-$persona.txt"
az account get-access-token --subscription $subscription `
    --resource "https://management.azure.com/" --query accessToken -o tsv |
    Out-File -FilePath $personaTokenFile -NoNewline
```

#### 1.5.2 Extract OID from Token

```powershell
$tokenB64 = (Get-Content $personaTokenFile -Raw).Split('.')[1].Replace('-', '+').Replace('_', '/')
$padLen = (4 - $tokenB64.Length % 4) % 4
$padded = $tokenB64 + ('=' * $padLen)
$claims = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($padded)) | ConvertFrom-Json
if ($claims.tid -ne $tenantId) {
    throw "Frontend JWT tenant does not match the selected resource tenant. Repeat Step 1.5.1."
}
$personaOid = $claims.oid
Write-Host "JWT tenant: $($claims.tid)"
Write-Host "JWT oid: $personaOid"
```

> **CRITICAL**: Always use the JWT `oid`, NOT `az ad signed-in-user show --query id`.
> Different sign-in directories can produce different OIDs for the same person.
> Use the same OID and tenant identity for invitation acceptance and all later frontend calls.
> See [Appendix A](#appendix-a-federated-credential-subject-reference).

---

## Step 02: Create Collaboration `[OWNER]`

> **Terminal: T1 (Owner)**

### 2.1 Create Resource Group

```powershell
az group create --name $collabRg --location $rpLocation -o none
```

### 2.2 Create Collaboration

```powershell
$collaboratorEmail = "<woodgrove-email>"
$createBody = @{
    location = $rpLocation
    properties = @{
        collaborators = @(@{ userIdentifier = $collaboratorEmail })
        resourceLocation = $resourceLocation
        targetResourceConfiguration = @{
            aksSku = $aksSku
            nodePoolSize = $nodePoolSize
        }
    }
} | ConvertTo-Json -Depth 5
[System.IO.File]::WriteAllText("$PWD/body.json", $createBody)
az rest --method PUT `
    --url "$collabArmUrl`?api-version=$armApiVersion" `
    --resource $armEndpoint `
    --headers "Content-Type=application/json" `
    --body "@body.json"
```

> The `collaborators` array adds collaborators at creation time itself.
> To add more collaborators later, see [Step 2.4](#24-add-more-collaborators-optional).

> **NOTE**: `location` is the ARM RP location (`$rpLocation`). `resourceLocation` controls where
> actual resources (AKS cluster, CACI instances) are deployed — set via `$resourceLocation`.

The `properties.targetResourceConfiguration` object controls the AKS node pool
at creation time:

| Property | Default / supported value |
|---|---|
| `aksSku` | `Standard_D4ds_v5` |
| `nodePoolSize` | `3` |

Both `aksSku` and `nodePoolSize` are optional. When omitted, they default to
`Standard_D4ds_v5` and `3`, respectively. These are creation-time settings, not
collaboration-update arguments.

#### Optional public IP tagging

The same target configuration can also accept `iPTagConfiguration`, with both
`type` and `value`, to tag public IP resources created for the collaboration.
These are networking IP tags, not ordinary ARM resource tags.

| Type | Example value | Intended use |
|---|---|---|
| `FirstPartyUsage` | `/AzureCleanRoomsProd` | Approved Microsoft first-party production usage |
| `FirstPartyUsage` | `/AzureCleanRoomsNonProd` | Approved Microsoft first-party non-production usage |

Use only IP-tag values approved for your subscription and scenario. To create a
collaboration with IP tags, use the following value for
`properties.targetResourceConfiguration` in the creation body:

```json
{
  "iPTagConfiguration": {
    "type": "FirstPartyUsage",
    "value": "/AzureCleanRoomsProd"
  }
}
```

The JSON property name `iPTagConfiguration` is case-sensitive.

**Runtime**: ~25 minutes. Poll `provisioningState` until `Succeeded`:

```powershell
do {
    $collab = az rest --method GET --url "$collabArmUrl`?api-version=$armApiVersion" --resource $armEndpoint -o json | ConvertFrom-Json
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] provisioningState: $($collab.properties.provisioningState)"
    Start-Sleep -Seconds 60
} while ($collab.properties.provisioningState -notin @("Succeeded", "Failed"))
```

### 2.3 Enable Analytics Workload

```powershell
$enableBody = @{ workloadType = "Analytics" } | ConvertTo-Json
[System.IO.File]::WriteAllText("$PWD/body.json", $enableBody)
az rest --method POST `
    --url "$collabArmUrl/enableWorkload`?api-version=$armApiVersion" `
    --resource $armEndpoint `
    --headers "Content-Type=application/json" `
    --body "@body.json"
```

**Runtime**: ~7 minutes. Poll until the workload endpoint is populated:

```powershell
do {
    $collab = az rest --method GET --url "$collabArmUrl`?api-version=$armApiVersion" --resource $armEndpoint -o json | ConvertFrom-Json
    $wl = $collab.properties.workloads | Where-Object { $_.workloadType -eq "Analytics" }
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] provisioningState: $($collab.properties.provisioningState) | workload endpoint: $($wl.endpoint)"
    Start-Sleep -Seconds 30
} while (-not $wl.endpoint -and $collab.properties.provisioningState -ne "Failed")
```

Then wait for `healthState` to become `Ok`:

```powershell
do {
    $collab = az rest --method GET --url "$collabArmUrl`?api-version=$armApiVersion" --resource $armEndpoint -o json | ConvertFrom-Json
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] healthState: $($collab.properties.health.healthState)"
    if ($collab.properties.health.healthState -ne "Ok" -and $collab.properties.health.healthIssues) {
        $collab.properties.health.healthIssues | ForEach-Object { Write-Host "  Issue: $($_ | ConvertTo-Json -Compress)" }
    }
    Start-Sleep -Seconds 30
} while ($collab.properties.health.healthState -ne "Ok")
```

### 2.4 Add More Collaborators (Optional)

> The owner was already added as a collaborator during `create` (Step 2.2).
> Use this step to invite additional collaborators (e.g. Northwind in a multi-party scenario).

> To add Service Principals (SPNs) instead of user email IDs for automation, see
> [Appendix: App-Based Authentication (SPN)](#appendix-app-based-authentication-spn).

```powershell
# Add Northwind
$collaboratorEmail = "<northwind-email>"
$addBody = @{ collaborator = @{ userIdentifier = $collaboratorEmail } } | ConvertTo-Json
[System.IO.File]::WriteAllText("$PWD/body.json", $addBody)
az rest --method POST `
    --url "$collabArmUrl/addCollaborator`?api-version=$armApiVersion" `
    --resource $armEndpoint `
    --headers "Content-Type=application/json" `
    --body "@body.json"
```

> **IMPORTANT**: The body requires **camelCase** keys (`collaborator`, `userIdentifier`).
> We use `[System.IO.File]::WriteAllText()` to write body files (avoids BOM encoding issues).

**Verify**:
```powershell
az rest --method GET --url "$collabArmUrl`?api-version=$armApiVersion" --resource $armEndpoint -o json
```

---

## Step 03: Accept Invitations `[EACH COLLABORATOR]`

### 3.1 Get Collaboration UUID

```powershell
$collabs = (Invoke-Frontend -Path "" -Method GET).collaborations
$collabs | Format-Table @{L='#';E={[array]::IndexOf($collabs,$_)+1}}, collaborationName, collaborationId, userStatus

$choice = Read-Host "Enter the number of your collaboration"
$collabId = $collabs[[int]$choice - 1].collaborationId
Write-Host "Selected: $collabId"
```

### 3.2 Accept Invitation

```powershell
$invitations = (Invoke-Frontend -Path "$collabId/invitations?pendingOnly=true" -Method GET).invitations
$invitations | Format-Table invitationId, accountType, status

if ($invitations) {
    $invitationId = $invitations[0].invitationId
    Invoke-Frontend -Path "$collabId/invitations/$invitationId/accept" -Method POST
} elseif (($collabs | Where-Object collaborationId -eq $collabId).userStatus -ne "Active") {
    throw "No pending invitation and collaborator is not Active."
}
```

List the active frontend collaborators:

```powershell
(Invoke-Frontend -Path "$collabId/collaborators" -Method GET).collaborators |
    Format-Table
```

---

## Step 04: Provision Resources & Upload Data `[EACH COLLABORATOR]`

> Run Steps 04-06 in **each collaborator terminal**. Commands are identical —
> only `$persona` differs. In multi-collaborator mode, Woodgrove and
> Northwind run these steps **in parallel** (independent resource groups).

### 4.1 Prepare Resources

```powershell
./scripts/04-prepare-resources.ps1 -resourceGroup $personaRg -persona $persona -location $location
```

> This script provisions a storage account, Key Vault (premium), and managed identity.
> It also assigns RBAC roles to the caller:
> - **Storage Blob Data Contributor** on the storage account (required to upload data)
> - **Key Vault Crypto Officer** and **Key Vault Secrets Officer** on the Key Vault (required for CPK mode)

### 4.2 Generate Sample Data

```powershell
./demos/generate-data.ps1 -persona $persona
```

### 4.3 Set Dataset Names

```powershell
$iteration++
$suffix = if ($EncryptionMode -eq "CPK") { "-cpk-v$iteration" } else { "-v$iteration" }
$queryName = "query1$suffix"
Write-Host "Iteration: $iteration | Suffix: '$suffix' | Query: '$queryName'"
```

Use a distinct suffix for each dataset iteration. The scripts preserve
datastore metadata by suffix so earlier outputs can still be downloaded.

### 4.4 Upload Data

```powershell
$variant = if ($EncryptionMode -eq "CPK") { "cpk" } else { "sse" }
./scripts/05-prepare-data.ps1 -resourceGroup $personaRg `
    -variant $variant -persona $persona `
    -dataDir "./generated/datasource/$persona/csv" `
    -datasetSuffix "$suffix"
```

---

## Step 05: OIDC Identity & Access `[EACH COLLABORATOR]`

> **How OIDC works**: The clean room has no credentials of its own. At runtime it
> proves its identity via hardware attestation, receives a signed JWT from CGS, and
> exchanges it for an Azure AD token. The OIDC issuer URL makes this exchange work.

Complete this bootstrap **before creating CPK KEKs**. One collaborator publishes
the CGS discovery documents and JWKS, then shares the full issuer URL with the
other collaborators in this collaboration. Each collaborator, including those
in different tenants, registers that exact URL using their own frontend token
and configures their own federated credentials and resource access. Their tenant
policy must allow the shared issuer URL. Reuse the registration for later datasets.

Set this in each collaborator's terminal:

```powershell
# Recipients: set $reuseIssuerUrl to the publisher's full issuer-url.txt value first.
# Default to publication only when no value has been supplied.
$reuseIssuerUrl ??= ""
```

### 5.1 Fetch JWKS from Frontend

```powershell
if (-not $reuseIssuerUrl) {
    $jwksDir = "generated/$personaRg"
    New-Item -ItemType Directory -Path $jwksDir -Force | Out-Null

    $jwks = Invoke-Frontend -Path "$collabId/oidc/keys" -Method GET
    $jwks | ConvertTo-Json -Depth 10 | Out-File "$jwksDir/jwks.json" -Encoding utf8
}
```

### 5.2 Publish or Reuse OIDC Documents

```powershell
$oidcParams = @{
    resourceGroup   = $personaRg
    persona         = $persona
    collaborationId = $collabId
}
if ($reuseIssuerUrl) {
    $oidcParams.ReuseIssuerUrl = $reuseIssuerUrl
} else {
    $oidcParams.JwksFile = "generated/$personaRg/jwks.json"
    if ($oidcStorageUrl) { $oidcParams.OidcStorageUrl = $oidcStorageUrl }
}

./scripts/06-setup-oidc-storage.ps1 @oidcParams
```

The publisher shares `generated/$personaRg/issuer-url.txt`, including its path.
`-ReuseIssuerUrl` saves each recipient's identity metadata without reading or
writing the publisher's storage; no cross-tenant storage permissions are needed.
`-OidcStorageUrl` instead selects an account for publication, not an existing issuer.

### 5.3 Register Issuer URL with Frontend

```powershell
$issuerUrl = (Get-Content "generated/$personaRg/issuer-url.txt" -Raw).Trim()

Invoke-Frontend -Path "$collabId/oidc/setIssuerUrl" -Method POST `
    -Body @{ url = $issuerUrl }
```

### 5.4 Grant Access & Create Federated Credentials

```powershell
./scripts/07-grant-access.ps1 -resourceGroup $personaRg `
    -collaborationId $collabId -contractId "Analytics" `
    -userId $personaOid -EncryptionMode $EncryptionMode
```

> **CRITICAL**: `contractId` must be `"Analytics"` (capital A). `-userId` must be
> the JWT `oid` from Step 1.5.2.

**Verify**:
```powershell
. "generated/$personaRg/names.generated.ps1"
az identity federated-credential list `
    --identity-name $MANAGED_IDENTITY_NAME `
    --resource-group $personaRg -o table
```

---

## Step 06: Publish Datasets `[EACH COLLABORATOR]`

> Woodgrove publishes input + output datasets. Northwind publishes input only.
> See [Appendix D](#appendix-d-dataset-schema-reference) for schema details.

### 6.1 Build Dataset Body JSON

```powershell
if ($persona -eq "woodgrove") {
    # Scope Woodgrove's input dataset to a subfolder inside its container.
    ./scripts/08-build-dataset-body.ps1 -resourceGroup $personaRg -persona $persona `
        -subdirectory "2025-09-01"
} else {
    # Northwind's input dataset maps to the entire container.
    ./scripts/08-build-dataset-body.ps1 -resourceGroup $personaRg -persona $persona
}
```

> [!IMPORTANT]
> The Woodgrove branch above passes `-subdirectory "2025-09-01"` so its input
> dataset is scoped to a single date folder inside the container. Northwind's
> input dataset is left at the container root and sees all four days produced
> by `generate-data.ps1`. Omit `-subdirectory` to use the entire container.
> For the full parameter reference, see
> [Optional dataset parameters](#optional-dataset-parameters) in Appendix D.

> **Bring your own data**: If you want to provide your own datasets, upload your data directly to the
> storage accounts created for your persona and update `datasetSchema` and `datasetAccessPolicy` in the dataset
> body files: `generated/publish/$persona-input-dataset.json` and `generated/publish/$persona-output-dataset.json`.

### 6.2 Publish Input Dataset

```powershell
$inputBody = Get-Content "generated/publish/$persona-input-dataset.json" -Raw

Invoke-Frontend -Path "$collabId/analytics/datasets/$persona-input-csv$suffix/publish" `
    -Method POST -Body $inputBody
```

### 6.3 Publish Output Dataset (Woodgrove only)

```powershell
if ($persona -eq "woodgrove") {
    $outputBody = Get-Content "generated/publish/woodgrove-output-dataset.json" -Raw

    Invoke-Frontend -Path "$collabId/analytics/datasets/woodgrove-output-csv$suffix/publish" `
        -Method POST -Body $outputBody
}
```

> Execution consent is enabled by default at publish time. To revoke or re-enable later:
> ```powershell
> Invoke-Frontend -Path "$collabId/consent/<document-name>" `
>     -Method PUT -Body @{ consentAction = "disable" }   # or "enable"
> ```

### 6.4 Prepare CPK Keys (CPK mode only)

> Complete Step 05 before creating keys. The script fetches the **Analytics
> contract-scoped** CGS SKR policy once for all this persona's dataset KEKs;
> dataset publication is not a prerequisite for policy retrieval.
> It preserves the returned issuer and contract claims without modification.
> If the issuer differs from the saved URL, correct the registration rather
> than rewriting the policy. Complete key preparation before running queries.
>
> Requires **Key Vault Crypto Officer** and **Key Vault Secrets Officer** roles
> (assigned by `04-prepare-resources.ps1` in Step 4.1), a Premium Key Vault,
> and **exportable RSA-HSM** KEKs.

```powershell
if ($EncryptionMode -eq "CPK") {
    ./scripts/08-prepare-dataset-keys.ps1 -collaborationId $collabId `
        -resourceGroup $personaRg -persona $persona `
        -frontendEndpoint $frontend -TokenFile $personaTokenFile
}
```

**Verify**:
```powershell
Invoke-Frontend -Path "$collabId/analytics/datasets/$persona-input-csv$suffix" | ConvertTo-Json -Depth 10
```

---

## Step 07: Publish Query `[WOODGROVE]`

> See [Appendix E](#appendix-e-query-structure-reference) for query format details.

### 7.1 Build Query Body

**Single-collaborator** (Woodgrove data only — both views point to the same dataset):

```powershell
./scripts/09-build-query-body.ps1 -queryName $queryName `
    -queryDir "./demos/query/woodgrove/query1" `
    -publisherInputDataset "woodgrove-input-csv$suffix" `
    -consumerInputDataset "woodgrove-input-csv$suffix" `
    -outputDataset "woodgrove-output-csv$suffix"
```

**Multi-collaborator** (cross-dataset JOIN — Northwind + Woodgrove):

> Get Northwind's exact dataset name (Northwind's suffix may differ from yours):
> ```powershell
> $datasets = Invoke-Frontend -Path "$collabId/analytics/datasets" -Method GET
> $datasets.value | Where-Object { $_.id -match "northwind" } | ForEach-Object { Write-Host $_.id }
> ```

```powershell
$northwindDataset = "<northwind-input-csv-suffix>"   # e.g., "northwind-input-csv-v1"
$queryName = "query2$suffix"   # Update queryName for multi-collaborator
./scripts/09-build-query-body.ps1 -queryName $queryName `
    -queryDir "./demos/query/woodgrove/query2" `
    -publisherInputDataset $northwindDataset `
    -consumerInputDataset "woodgrove-input-csv$suffix" `
    -outputDataset "woodgrove-output-csv$suffix"
```

> **Bring your own query**: If you want to use a custom query, update `generated/publish/$queryName.json` with your required query segments before publishing.

### 7.2 Publish Query

```powershell
$queryBody = Get-Content "generated/publish/$queryName.json" -Raw

Invoke-Frontend -Path "$collabId/analytics/queries/$queryName/publish" `
    -Method POST -Body $queryBody
```

---

## Step 08: Approve Query `[EACH COLLABORATOR]`

> **Single-collaborator**: Publishing casts Woodgrove's accept vote; no separate vote is required.
>
> **Multi-collaborator**: Only the remaining affected collaborators must vote. Northwind needs the
> `$queryName` from Woodgrove (or list queries to find it).

Each collaborator runs in their own terminal:

```powershell
# View query and get proposal ID
$queryInfo = Invoke-Frontend -Path "$collabId/analytics/queries/$queryName"
$queryInfo.data.queryData | Format-Table executionSequence, preConditions, postFilters, data -Wrap
$proposalId = $queryInfo.proposalId
Write-Host "Proposal ID: $proposalId"

# Vote
if ($persona -ne "woodgrove" -and $queryInfo.state -ne "Accepted") {
    Invoke-Frontend -Path "$collabId/analytics/queries/$queryName/vote" `
        -Method POST -Body @{ voteAction = "accept"; proposalId = $proposalId }
}
```

> **Northwind**: If you don't have `$queryName`, list published queries and set it:
> ```powershell
> $queries = Invoke-Frontend -Path "$collabId/analytics/queries" -Method GET
> $queries | ConvertTo-Json -Depth 5
>
> $queryName = "<query-name-from-list>"   # e.g., "query2-v1"
> ```

**Verify**: Query state should be `"Accepted"` after all required votes.

```powershell
$state = (Invoke-Frontend -Path "$collabId/analytics/queries/$queryName").state
Write-Host "Query state: $state"
```

---

## Step 09: Execute Query `[WOODGROVE]`

Set `scaleSku` in the run request to `small`, `medium`, or `large`. The service
defaults to `small` when omitted. This query setting is separate from the AKS
VM SKU and node count fixed when creating the collaboration.

```powershell
$scaleSku = "small"
$runBody = @{
    runId = [guid]::NewGuid().ToString()
    scaleSku = $scaleSku
}
$runResult = Invoke-Frontend -Path "$collabId/analytics/queries/$queryName/run" `
    -Method POST -Body $runBody

$jobId = $runResult.id
Write-Host "Job ID: $jobId"
```

> `"status": "success"` means accepted for scheduling, not completed. Takes 10-20 min.

### Scale SKU configuration

The current Spark frontend profiles map the run's `scaleSku` as follows:

| `scaleSku` | Driver memory | Memory per executor | Maximum executors |
|---|---|---|---:|
| `small` (default) | `4g` | `8g` | 5 |
| `medium` | `8g` | `16g` | 10 |
| `large` | `12g` | `24g` | 20 |

Use [capacity planning](#important-capacity-planning-for-query-execution) to
select the `scaleSku` and confirm that the supported collaboration capacity
meets the required concurrency.

Memory values use Spark's notation. Driver cores, executor cores, and minimum
executors are inherited from the deployment configuration, not set by these
profiles. The chart defaults are **1 driver core, 1 core per executor, and
1 minimum executor**; deployments can override them. Maximum executors is a
scaling limit, not a fixed count. Spark container cores do not represent the
Confidential ACI group quota used in the capacity calculation above. Account for
memory overhead and available regional capacity in addition to CPU quota.

To inspect the effective settings without executing the query, send
`dryRun: true` in the same request body and inspect `skuSettings` in the response.
Omit `dryRun` (or set it to `false`) for actual execution.

> **Network connectivity**: This step requires the ACCR Frontend Service to reach the Analytics Endpoint of the Collaboration. It can time out due to tenant-specific network configurations:
>
> 1. **NSG (Network Security Group)**: If your tenant has NSGs blocking inbound internet access to the AKS Analytics endpoint on port 443, the query will fail. Contact the ACCR team with the `tenantId` of the collaboration so we can whitelist your tenant — an NSG rule will be updated to allow port 443 access to the AKS cluster.
> 2. **[AVNM (Azure Virtual Network Manager)](https://learn.microsoft.com/en-us/azure/virtual-network-manager/)**: This is a tenant-level policy. Your tenant admin needs to create an AVNM rule to allow port 443 access from the internet by following the documentation linked above.

> **Date-range filtering**: To read datasets within a specific date range,
> include `startDate` and `endDate` alongside `scaleSku` in the request body:
>
> ```powershell
> $runBody = @{
>     runId = [guid]::NewGuid().ToString()
>     scaleSku = $scaleSku
>     startDate = "2025-09-01"
>     endDate = "2025-09-02"
> }
> $runResult = Invoke-Frontend -Path "$collabId/analytics/queries/$queryName/run" `
>     -Method POST -Body $runBody
> $jobId = $runResult.id
> ```

---

## Cancel a Query

> **Persona:** Woodgrove

Cancel a non-terminal query when a persistent fatal error prevents progress or
when its capacity should be released before the job timeout. Do not cancel a run
for a single transient warning such as an early `FailedMount`.

Use the full job ID returned by the run response or run history, such as
`cl-spark-<uuid>`.

```powershell
$cancelResult = Invoke-Frontend `
    -Path "$collabId/analytics/queries/$queryName/runs/$jobId/cancel" `
    -Method POST

$cancelResult | ConvertTo-Json -Depth 5
```

For an active run, successful cancellation returns the full job ID with
`status: "cancelled"` and deletes
the Spark application so its driver and executor capacity can be released.

---

## Step 10: Monitor Query `[ANY]`

```powershell
do {
    $result = Invoke-Frontend -Path "$collabId/analytics/runs/$jobId"
    $state = $result.status.applicationState.state
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] State: $state"
    Start-Sleep -Seconds 30
} while ($state -notin @("COMPLETED", "FAILED", "SUBMISSION_FAILED"))

$result | ConvertTo-Json -Depth 10
```

| Time | State | Key Events |
|---|---|---|
| +0 min | `SUBMITTED` | `SparkApplicationSubmitted` |
| +5-8 min | `RUNNING` | `SparkDriverRunning` |
| +10-15 min | `RUNNING` | `QUERY_SEGMENT_EXECUTION_*` |
| +15-20 min | `COMPLETED` | `SparkDriverCompleted` |

> `PENDING_RERUN` is normal — transitions to `SUBMITTED` automatically.

### 10.1 Query execution troubleshooting

If a query remains in `SUBMITTED` or `RUNNING` beyond its expected duration, or
transitions to `FAILED` or `SUBMISSION_FAILED`, inspect the run before retrying.
Use the detailed run-result response from the monitoring loop above, not the run
history response; run history is a summary and can omit `events[]`.

First, list the detailed query events to see execution progress, warnings, and
failures. Then inspect the application state and error:

```powershell
$result.events |
    Select-Object type, reason, message, firstTimestamp, lastTimestamp, count |
    Format-Table -Wrap

$result.status.applicationState | ConvertTo-Json -Depth 5
```

| Error or symptom | Likely cause | Resolution |
|---|---|---|
| `PENDING_RERUN` | Normal scheduling state | Keep polling; it transitions to `SUBMITTED` automatically. |
| One early `FailedMount` for `spark-drv-...-conf-map`, followed by progress | Transient driver-startup race | No action. Do not cancel or resubmit the run. |
| Driver or executor pod `Warning / FailedCreatePodSandBox` with underlying `ContainerGroupQuotaReached` or `quota ... exceeded`, including `Limit`, `Usage`, and `Requested` | The subscription has insufficient remaining Confidential ACI vCPU or container-group quota in the backing resource region. New driver or executor pods cannot be allocated. | Request additional **Confidential ACI vCPU and/or container-group quota** for the affected subscription and `$resourceLocation` through an [Azure support quota request](https://learn.microsoft.com/azure/container-instances/container-instances-resource-and-quota-limits#default-quota-limits). Include the exceeded quota name, region, limit, usage, and requested amount, and size the increase using [capacity planning](#important-capacity-planning-for-query-execution). Retry after the quota increase is applied, or reduce concurrent usage to fit the existing quota. Repeated retries alone do not increase quota. |
| Driver or executor pod `Warning / FailedCreatePodSandBox` with `resource is not available in the location ... Resource requested: N CPU M GB`; pods remain in `Init`/`PENDING` | During query execution, Confidential ACI platform capacity is unavailable for the requested container-group size in the region. This can occur even when subscription quota is sufficient and is distinct from the quota required to create the collaboration. The warning is surfaced as a query-pod warning in detailed `events[]`. | If the warning persists, [cancel the run](#cancel-a-query), reduce concurrent runs, verify the Confidential ACI quota calculated in [capacity planning](#important-capacity-planning-for-query-execution), and retry later. If a stuck run has no useful warning, check collaboration health and preserve the run ID. If the issue continues, contact the Azure Container Instances (ACI) team with the region, requested CPU/memory, AKS-VN2 resource ID, and event message. |
| `FailedScheduling: all schedulable Spark nodes are at their per-node pod limit` | Concurrent runs exceed the collaboration's query-scheduling capacity. | Reduce concurrent runs. The current release supports only `Standard_D4ds_v5` with three nodes. Upcoming updates will enable higher capacity, but an existing collaboration cannot be resized; create a new collaboration after the required configuration becomes supported. |
| Driver `ExitCode: 11`, all executors fail, or the error repeats `Initial job has not accepted any resources` | Executor starvation, which can result from insufficient Confidential ACI quota or unavailable regional capacity. | Check `events[]` for the underlying ACI error, then follow the quota or capacity resolution above. |
| `SPARK_JOB_FAILED: ExitCode 1` with `AADSTS700211: No matching federated identity record` | The dataset identity has an incorrect issuer or federated-credential subject. | Recreate the federated credential with subject `Analytics-$personaOid`, using the `oid` from the persona token, then republish the dataset if its issuer is stale. See [Appendix A](#appendix-a-federated-credential-subject-reference). |
| `java.io.IOException: No space left on device` during a wide join or shuffle | The selected `scaleSku` is too small for the query's shuffle/spill requirements. | Retry with `medium` when using `small`. `large` is preview-only and is not ready for production use. |
| Executor reaches `Running` and then fails with `ExitCode: 1` and no useful message | The executor started and then crashed; this alone does not prove a quota or capacity shortage. | Classify quota or capacity failures only when the underlying ACI error identifies them, not from `FailedCreatePodSandBox` alone. Retry once; if it recurs, preserve the run ID and events and contact support. |
| Persistent `Failed`/`BackOff`, image-pull, container-crash, or pod-init errors | Collaboration workload or service infrastructure failure. | Check collaboration health below. If the issue persists, preserve the run ID and `healthIssues` and contact support. |
| Query submission returns `AnalyticsRequestFailed` or a 100-second timeout, or no run appears in run history | The analytics endpoint is unreachable, an AKS workload is unhealthy, or NSG/AVNM policy blocks port 443. | Check collaboration health and the [network-connectivity requirements](#step-09-execute-query). Do not repeatedly submit the same query until you confirm whether a run was created. |

A single early warning is not necessarily fatal. Treat an issue as blocking when
the query stops making progress and the same warning persists or the run reaches
a terminal failure state.

Check collaboration-wide health after reviewing the run events:

```powershell
az rest --method GET --resource $armEndpoint `
    --url "$collabArmUrl`?api-version=$armApiVersion" `
    | ConvertFrom-Json | ForEach-Object { $_.properties.health } |
    ConvertTo-Json -Depth 5
```

- `healthState: Ok` means the collaboration workload is healthy; troubleshoot
  the individual run using its error and events.
- `healthState: Error` means `healthIssues` contains collaboration-wide pod,
  container, endpoint, or infrastructure failures. Preserve `healthIssues` and
  the run ID when contacting support.
- `AnalyticsEndpointUnreachable` indicates the analytics workload cannot be
  reached. Verify the documented NSG/AVNM requirements; if networking is not the
  cause and the health issue persists, contact support.

For any unresolved query-execution issue, contact the ACCR team and provide:

1. Collaboration resource ID.
2. Run ID.
3. Run events.
4. `healthIssues`, when available.
5. [Read-only kubeconfig](#121-get-readonly-kubeconfig) through an approved
   secure support channel.

---

## Step 11: Results & Audit `[WOODGROVE]`

### 11.1 Run History

```powershell
$history = Invoke-Frontend -Path "$collabId/analytics/queries/$queryName/runs"
$history | ConvertTo-Json -Depth 10
```

> The output includes execution stats such as **total rows read**, **total rows written**, and **duration** of the query.

### 11.2 Audit Events

```powershell
$audit = Invoke-Frontend -Path "$collabId/analytics/auditevents"
$audit | ConvertTo-Json -Depth 10
```

### 11.3 Download Output

Auto-detects SSE/CPK mode from suffix-specific output metadata and uses its
container and, for CPK, local DEK file. In both modes, `-JobId` selects the exact
run directory under `Analytics/<date>/<run-id>/` and downloads all its CSV
partitions. Blob paths are preserved under the output directory.

```powershell
./scripts/11-download-output.ps1 -resourceGroup $personaRg `
    -datasetSuffix "$suffix" -JobId $jobId `
    -OutputDir "./generated/output/$EncryptionMode-$jobId"
```

> Use a distinct `-OutputDir` for each run. Without `-JobId`, the
> script downloads all matching CSV outputs in the selected container.

---

## Step 12: Grafana Dashboards `[OWNER]`

> Grafana dashboards let the owner monitor Spark query execution,
> resource usage, and logs in real time.

### 12.1 Get Readonly Kubeconfig

```powershell
$kc = az rest --method POST `
    --url "$collabArmUrl/getReadonlyKubeConfig`?api-version=$armApiVersion" `
    --resource $armEndpoint -o json | ConvertFrom-Json

$bytes = [Convert]::FromBase64String($kc.kubeconfig)
[System.Text.Encoding]::UTF8.GetString($bytes) |
    Out-File "./readonly.kubeconfig" -Encoding utf8
```

### 12.2 Open Grafana Dashboard

Uses the read-only kubeconfig to access diagnostics through Grafana, prints the
URL to open manually in your browser, and port-forwards until you press Ctrl+C.

```powershell
./scripts/12-open-grafana-dashboard.ps1 -KubeConfigPath "./readonly.kubeconfig"
```

Login with `admin` and the password printed by the script.

---

## Appendix A: Federated Credential Subject Reference

Format: `{contractId}-{ownerId}` where `contractId` = `"Analytics"` (capital A)
and `ownerId` = JWT `oid` from Step 1.5.2.

MSA accounts: JWT `oid` ≠ `az ad signed-in-user show --query id`. Always use JWT `oid`.

**Fixing wrong subjects**:
```powershell
. "generated/$personaRg/names.generated.ps1"
az identity federated-credential delete --name "Analytics-$personaOid-federation" `
    --identity-name $MANAGED_IDENTITY_NAME --resource-group $personaRg --yes
az identity federated-credential create --name "Analytics-$personaOid-federation" `
    --identity-name $MANAGED_IDENTITY_NAME --resource-group $personaRg `
    --issuer "$(Get-Content generated/$personaRg/issuer-url.txt)" `
    --subject "Analytics-$personaOid" --audiences "api://AzureADTokenExchange"
```

---

## Appendix B: Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `SPARK_JOB_FAILED: ExitCode 1` | Federated credential subject mismatch | See [Appendix A](#appendix-a-federated-credential-subject-reference) |
| `AADSTS700211: No matching federated identity record` | Wrong issuer URL in dataset or stale FIC | Republish dataset; delete/recreate FIC |
| `SSL certificate verify failed` | Wrong frontend endpoint | Verify `$frontend` points to the non-attested endpoint; do not disable TLS verification |
| `404 Not Found` on frontend | Using ARM resource ID instead of frontend UUID | Use UUID from `Invoke-Frontend -Path ""` |
| `ContractNotFound` | Stale CCF endpoint | Create new collaboration |
| `Already voted / Conflict` | Publisher already voted | Check query state; skip an accept vote if already Accepted. Do not ignore other conflicts |
| `PENDING_RERUN` | Normal scheduling | Keep polling |

---

## Appendix C: CPK Deep Dive

| Aspect | SSE | CPK |
|---|---|---|
| Encryption | Azure-managed keys | Customer-provided keys per dataset |
| Key Vault | Not required | Required (Premium SKU with HSM) |
| Upload tool | `az storage blob upload-batch` | `azcopy copy --cpk-by-value` |
| Output download | `az storage blob download` | `azcopy copy --cpk-by-value` |

**Architecture**:
```
Upload:   plaintext CSV → azcopy --cpk-by-value → Azure Storage (encrypted with DEK)
Keys:     DEK → RSA-OAEP wrap with KEK → KV Secret (wrapped DEK)
          KEK (RSA-2048) → import as exportable RSA-HSM (CGS SKR policy) → KV Key
Runtime:  CGS SKR release → KEK private → unwrap DEK → CPK header → Storage → plaintext
```

> **CRITICAL**: CPK is server-side encryption. Do NOT manually encrypt files before upload.

CPK dataset bodies use the following KEK reference (SSE bodies omit `kek` and `dek`):

```json
{
  "kek": {
    "secretId": "<kek-name>",
    "keyVaultUrl": "https://<vault-name>.vault.azure.net",
    "authority": { "type": "CGS" }
  }
}
```

Fetch the CGS release policy with
`GET /collaborations/{collaborationId}/analytics/skrpolicy?api-version=2026-03-01-preview`.
Use the returned policy unchanged, including its exact issuer and Analytics
contract claims.
Changing the issuer requires corresponding backend registration and KEK release
policy updates, not just editing discovery documents.

---

## Appendix D: Dataset Schema Reference

| Dataset | Fields | Allowed Fields |
|---|---|---|
| **Northwind input** | `audience_id` (string), `hashed_email` (string), `annual_income` (long), `region` (string) | `hashed_email`, `annual_income`, `region` |
| **Woodgrove input** | `user_id` (string), `hashed_email` (string), `purchase_history` (string) | `user_id`, `hashed_email`, `purchase_history` |
| **Woodgrove output** | `user_id` (string) | `user_id` |

Fields not in `allowedFields` are excluded from query access — prevents PII exposure.
Supported formats: `csv`, `parquet`, `json`.

### Optional dataset parameters

| Parameter | Description |
|---|---|
| `subdirectory` | Prefix inside the dataset's container to scope the dataset to a subfolder (e.g. `2025-09-01`). Optional, defaults to `""` (entire container). Pass it via the `-subdirectory` parameter of `scripts/08-build-dataset-body.ps1` - see [Step 6.1](#61-build-dataset-body-json). |

---

## Appendix E: Query Structure Reference

| Section | Purpose |
|---|---|
| `queryData[]` | SQL segments with integer `executionSequence` and string `data`, `preConditions`, `postFilters` |
| `inputDatasets` | Comma-separated string of `datasetDocumentId:viewName` bindings |
| `outputDataset` | String: `datasetDocumentId:output` |

**Privacy controls**:

- **Pre-conditions** enforce a minimum row count per view. If any view has fewer rows than `minRowCount`, the query aborts.
- **Post-filters** remove groups from the output whose aggregation count is below a threshold, preventing identification of individuals.

Both are defined in the query segments. Edit the thresholds before publishing the query (Step 07).

---

## Appendix F: REST API Endpoint Reference

### ARM API (via `az rest`)

Base: `https://management.azure.com`
API version: `2026-12-31-preview`

| Operation | Method | URL |
|---|---|---|
| Create collaboration | PUT | `.../providers/Microsoft.CleanRoom/Collaborations/{name}` |
| Show collaboration | GET | `.../providers/Microsoft.CleanRoom/Collaborations/{name}` |
| Enable workload | POST | `.../Collaborations/{name}/enableWorkload` |
| Add collaborator | POST | `.../Collaborations/{name}/addCollaborator` |
| Upgrade to the latest service-available version | POST | `.../Collaborations/{name}/upgrade` |
| Recover collaboration | POST | `.../Collaborations/{name}/recover` |
| Get readonly kubeconfig | POST | `.../Collaborations/{name}/getReadonlyKubeConfig` |
| Delete collaboration | DELETE | `.../Collaborations/{name}` |

### Frontend API (via `Invoke-RestMethod`)

Base: `{frontendEndpoint}/collaborations`
API version: `2026-03-01-preview`

| Operation | Method | Path |
|---|---|---|
| List collaborations | GET | `/` |
| List invitations | GET | `/{id}/invitations` |
| Accept invitation | POST | `/{id}/invitations/{invId}/accept` |
| List collaborators | GET | `/{id}/collaborators` |
| OIDC keys | GET | `/{id}/oidc/keys` |
| Set issuer URL | POST | `/{id}/oidc/setIssuerUrl` |
| Analytics contract SKR policy | GET | `/{id}/analytics/skrpolicy` |
| Publish dataset | POST | `/{id}/analytics/datasets/{docId}/publish` |
| Show dataset | GET | `/{id}/analytics/datasets/{docId}` |
| Set consent | PUT | `/{id}/consent/{docId}` |
| Publish query | POST | `/{id}/analytics/queries/{docId}/publish` |
| Show query | GET | `/{id}/analytics/queries/{docId}` |
| Vote on query | POST | `/{id}/analytics/queries/{docId}/vote` |
| Run query | POST | `/{id}/analytics/queries/{docId}/run` |
| Run result | GET | `/{id}/analytics/runs/{jobId}` |
| Run history | GET | `/{id}/analytics/queries/{docId}/runs` |
| Cancel run | POST | `/{id}/analytics/queries/{docId}/runs/{jobId}/cancel` |
| Audit events | GET | `/{id}/analytics/auditevents` |

For **Cancel run** and **Run result**, `{jobId}` is the full ID returned by
query submission.

---

## Appendix G: Collaboration Management

### Get Collaboration State and Versions

Use the public ARM endpoint and the December API version configured in Step 1.2:

```powershell
az rest --method GET `
        --url "$collabArmUrl`?api-version=$armApiVersion" `
        --resource $armEndpoint `
        --query "properties.{provisioningState:provisioningState,version:version,upgradeInfo:upgradeInfo,health:health}" `
        -o json
```

The read-only `version` object reports the installed consortium and Analytics
release identifiers. `analyticsWorkloadVersion` is present after Analytics is
enabled. `upgradeInfo` describes the most recent upgrade attempt; it is absent
before the first attempt (the projection above then shows `null`).

The examples below use illustrative identifiers `release-a` and `release-b`;
actual identifiers are supplied by the service. They are not values to pass in
an upgrade request. A healthy collaboration before its first upgrade can return:

```json
{
    "provisioningState": "Succeeded",
    "version": {
        "consortiumVersion": "release-a",
        "analyticsWorkloadVersion": "release-a"
    },
    "upgradeInfo": null,
    "health": { "healthState": "Ok", "healthIssues": [] }
}
```

### Upgrade to the Latest Available Version

The service selects the latest release available to this collaboration. Submit
an empty JSON object; do not specify an image tag or target version. This action
upgrades the existing collaboration instead of deleting and recreating it.

Choose one submission method. For the raw ARM request:

```powershell
az rest --method POST `
        --url "$collabArmUrl/upgrade`?api-version=$armApiVersion" `
        --resource $armEndpoint `
        --headers "Content-Type=application/json" `
        --body '{}'
```

Alternatively, submit and wait for the ARM operation with the fast-run wrapper
instead of issuing the POST above:

```powershell
.\scripts\bicep\manage-collaboration.ps1 `
        -ResourceGroup $collabRg -CollaborationName $collabName `
        -Subscription $subscription -Action Upgrade -TimeoutMinutes 60
```

The wrapper follows the operation tracking URL. `-NoWait` submits without
waiting, and `-DryRun` previews without submitting. A timeout does not cancel
the operation; inspect its status before retrying. Do not rerun destructive
fast setup to upgrade an existing collaboration.

Run the GET above while the upgrade is in progress. For example:

```json
{
    "provisioningState": "Succeeded",
    "version": {
        "consortiumVersion": "release-a",
        "analyticsWorkloadVersion": "release-a"
    },
    "upgradeInfo": {
        "upgradeStatus": "upgrading",
        "startedAt": "2026-12-18T10:00:00Z"
    },
    "health": { "healthState": "Ok", "healthIssues": [] }
}
```

`provisioningState` can remain `Succeeded` during an upgrade. Use the submitted
ARM operation and `upgradeInfo.upgradeStatus`, not provisioning state alone,
to determine completion. Reported version identifiers can remain at the
previous release until the terminal upgrade result is published.

After the operation succeeds, the same GET shows the completed attempt and
the new versions, with the same `startedAt` for that attempt:

```json
{
    "provisioningState": "Succeeded",
    "version": {
        "consortiumVersion": "release-b",
        "analyticsWorkloadVersion": "release-b"
    },
    "upgradeInfo": {
        "upgradeStatus": "completed",
        "startedAt": "2026-12-18T10:00:00Z"
    },
    "health": { "healthState": "Ok", "healthIssues": [] }
}
```

If the collaboration is already on the service's current release, `/upgrade`
succeeds as a no-op: versions and any existing completed `upgradeInfo` remain
unchanged. If the operation fails or reports `upgradeStatus: "failed"`, inspect
the operation error rather than assuming the upgrade completed or submitting
the action repeatedly.

### Force Recover

If the collaboration becomes unresponsive (e.g., `ContractNotFound`, frontend errors on all operations):

```powershell
$recoverBody = @{ forceRecover = $true } | ConvertTo-Json
[System.IO.File]::WriteAllText("$PWD/body.json", $recoverBody)
az rest --method POST `
    --url "$collabArmUrl/recover`?api-version=$armApiVersion" `
    --resource $armEndpoint `
    --headers "Content-Type=application/json" `
    --body "@body.json"
```

> Last-resort operation. Resets internal state. Existing datasets and queries
> need not be republished after recovery.

### Delete Collaboration

```powershell
az rest --method DELETE `
    --url "$collabArmUrl`?api-version=$armApiVersion" `
    --resource $armEndpoint
```

> Permanently deletes the collaboration and all associated resources.

---

## Appendix: App-Based Authentication (SPN)

For CI/CD automation, service principals can replace interactive user login.

### Prerequisites

| Requirement | Details |
|---|---|
| Python 3 + `msal` + `cryptography` | `pip install msal cryptography` |
| App registration | With `serviceManagementReference` in MSFT tenant |
| OneCert certificate | Issued by integrated CA in a KV with OneCert issuer |
| `trustedCertificateSubjects` | Set in app manifest via Azure Portal |

### Token Acquisition

```powershell
# Use get-sp-token-sni.ps1 for MSAL SNI (x5c) auth
$token = ./scripts/common/get-sp-token-sni.ps1 `
    -appId "<clientAppId>" -tenantId "<tenantId>" -certPemPath "<cert.pem>"
$personaTokenFile = Join-Path ([System.IO.Path]::GetTempPath()) "msal-idtoken-$persona.txt"
$token | Out-File -FilePath $personaTokenFile -NoNewline
$env:CLEANROOM_FRONTEND_TOKEN = $token
```

Use this instead of interactive token acquisition in Step 1.5.1, then extract
the token's `oid` as shown in Step 1.5.2.

### Add SPN as Collaborator

```powershell
$addBody = @{
    collaborator = @{
        userIdentifier = "<clientAppId>"
        objectId = "<spObjectId>"
        tenantId = "<tenantId>"
    }
} | ConvertTo-Json -Depth 3
[System.IO.File]::WriteAllText("$PWD/body.json", $addBody)
az rest --method POST `
    --url "$collabArmUrl/addCollaborator`?api-version=$armApiVersion" `
    --resource $armEndpoint `
    --headers "Content-Type=application/json" `
    --body "@body.json"
```

> **Note**: `objectId` must be from the **Enterprise Application** (service principal), not the app registration. SPNs auto-activate — no invitation acceptance needed.

### Federated Credential Subject

Use the SP's Enterprise App object ID (same as the token's `oid` claim):

```
Analytics-{spObjectId}
```

### Troubleshooting

| Error | Fix |
|---|---|
| `AADSTS700027: certificate not registered` | Use Python MSAL with `public_certificate`, not `az login` |
| `Credential lifetime exceeds max value` | Use OneCert + `trustedCertificateSubjects` |
| `InvalidCollaboratorIdentifier` | Add `objectId` and `tenantId` to the `collaborator` object in the `addCollaborator` request |
| `is_schema_compatible: Missing field` | Output `allowedFields` must include all query output columns |
