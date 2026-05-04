param(
    [string]$RepoRoot = ".",
    [string]$OutputPath = "docs/LINE_BY_LINE_CODE_EXPLANATION.md"
)

Set-Location $RepoRoot

$files = @(
    "check_gpu.py",
    "setup.py",
    "test_environment.py",
    "docs/conf.py",
    "src/__init__.py",
    "src/data/__init__.py",
    "src/data/make_dataset.py",
    "src/data/enhance_compare.py",
    "src/features/__init__.py",
    "src/features/build_features.py",
    "src/models/__init__.py",
    "src/models/train_model.py",
    "src/models/predict_model.py",
    "src/visualization/__init__.py",
    "src/visualization/visualize.py"
)

function Get-Explanation([string]$line) {
    $t = $line.Trim()

    if ($t -eq "") { return "Blank line for readability and logical separation." }
    if ($t.StartsWith("#")) { return "Comment line documenting intent or usage." }
    if ($t.StartsWith("'''") -or $t.StartsWith('"""')) { return "Docstring content describing module/function behavior." }
    if ($t.StartsWith("from ")) { return "Imports specific symbols from another module." }
    if ($t.StartsWith("import ")) { return "Imports a dependency used later in this file." }
    if ($t.StartsWith("def ")) { return "Declares a function; its body below implements the described behavior." }
    if ($t.StartsWith("class ")) { return "Declares a class used to organize related behavior and state." }
    if ($t.Contains("__main__")) { return "Entry-point guard so code runs only when executed as a script." }
    if ($t.StartsWith("return")) { return "Returns a computed value to the caller." }
    if ($t.StartsWith("raise")) { return "Raises an exception when a validation or runtime check fails." }
    if ($t.StartsWith("for ")) { return "Starts a loop over a sequence or iterator." }
    if ($t.StartsWith("while ")) { return "Starts a while-loop under a runtime condition." }
    if ($t.StartsWith("if ")) { return "Begins a conditional branch." }
    if ($t.StartsWith("elif ")) { return "Alternative conditional branch if previous condition was false." }
    if ($t.StartsWith("else")) { return "Fallback branch when prior conditions are not met." }
    if ($t.StartsWith("try")) { return "Begins a guarded block to catch runtime failures." }
    if ($t.StartsWith("except")) { return "Handles exceptions raised in the preceding try block." }
    if ($t.StartsWith("with ")) { return "Creates a context-managed block for safe resource handling." }
    if ($t.StartsWith("logger.")) { return "Writes structured runtime information to logs." }
    if ($t.Contains("cv2.")) { return "Uses OpenCV for image/video processing." }
    if ($t.Contains("torch.")) { return "Uses PyTorch for tensors, devices, or data utilities." }
    if ($t.Contains("pd.")) { return "Uses pandas for tabular data loading or transformations." }
    if ($t.Contains("np.")) { return "Uses NumPy for numerical or array operations." }

    return "Implements part of the current function/class logic."
}

$out = New-Object System.Collections.Generic.List[string]
$out.Add("# Full Line-by-Line Code Explanation")
$out.Add("")
$out.Add("This document explains every line of project-owned Python code (including empty placeholder files).")
$out.Add("")

foreach ($f in $files) {
    if (-not (Test-Path $f)) {
        continue
    }

    $out.Add("## File: $f")
    $out.Add("")

    $lines = Get-Content $f

    if ($lines.Count -eq 0) {
        $out.Add("- This file exists but is currently empty.")
        $out.Add("")
        continue
    }

    $out.Add("| Line | Code | Explanation |")
    $out.Add("|---:|---|---|")

    for ($i = 0; $i -lt $lines.Count; $i++) {
        $lineNo = $i + 1
        $raw = [string]$lines[$i]
        $code = $raw.Replace("|", "\\|")

        if ($code.Length -gt 140) {
            $code = $code.Substring(0, 140) + " ..."
        }

        $explanation = (Get-Explanation $raw).Replace("|", "\\|")
        $out.Add("| $lineNo | $code | $explanation |")
    }

    $out.Add("")
}

$outDir = Split-Path -Path $OutputPath -Parent
if (-not [string]::IsNullOrWhiteSpace($outDir)) {
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null
}

$out | Set-Content -Path $OutputPath -Encoding UTF8
Write-Output "Generated $OutputPath"
