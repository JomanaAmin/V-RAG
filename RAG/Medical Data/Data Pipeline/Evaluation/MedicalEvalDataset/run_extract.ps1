# run_extract.ps1
$Root       = "Y:\Grad\MedicalEvalDataset"
$Script     = Join-Path $Root "extract_adrd_qa.py"
$Datasets   = Join-Path $Root "datasets"
$OutputDir  = Join-Path $Root "output"

# Flip to $true when your local llama-server / LM Studio is running
$VerifyLLM  = $false
$LlmBaseUrl = "http://localhost:1234/v1"
$LlmModel   = "local-model"

# Build argument list
$ArgsList = @(
    $Script,
    "--datasets", "healthbench", "medicationqa", "mediqa", "meddialog", "pubmedqa", "bioasq",
    "--pubmedqa-configs", "pqa_labeled",
    "--stage1-mode", "any",
    "--output-dir", $OutputDir
)

# Automatically attach local folder paths for any dataset you downloaded
$LocalFolders = @{
    "healthbench"  = Join-Path $Datasets "healthbench"
    "medicationqa" = Join-Path $Datasets "medicationqa"
    "mediqa"       = Join-Path $Datasets "mediqa"
    "meddialog"    = Join-Path $Datasets "meddialog"
    "pubmedqa"     = Join-Path $Datasets "pubmedqa"
    "bioasq"       = Join-Path $Datasets "bioasq"
}

foreach ($name in $LocalFolders.Keys) {
    $folder = $LocalFolders[$name]
    if ((Test-Path $folder) -and ((Get-ChildItem $folder -File -Recurse).Count -gt 0)) {
        $ArgsList += "--$name-path"
        $ArgsList += $folder
        Write-Host "[LOCAL] $name -> $folder" -ForegroundColor Green
    } else {
        Write-Host "[AUTO ] $name -> not found locally; script will try auto-download" -ForegroundColor Yellow
    }
}

if ($VerifyLLM) {
    $ArgsList += @("--verify-llm", "--llm-base-url", $LlmBaseUrl, "--llm-model", $LlmModel)
}

python @ArgsList