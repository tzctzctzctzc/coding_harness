$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot '.staging'
$file = Join-Path $dir 'Qwen2.5-Coder-7B.Q4_K_M.gguf'
$hash = '06464f568e707c24e1decee3827a0fae01071734f054892a1f3ec071099f1794'
$size = [long]4683073824
if (Test-Path -LiteralPath $file) {
    if ((Get-FileHash -LiteralPath $file).Hash -ne $hash) { throw 'Existing GGUF has a different digest' }
    return
}
$folder = Join-Path $dir 'air_q4_parts'
[void][IO.Directory]::CreateDirectory($folder)
$chunk = 8MB
$n = [int][Math]::Ceiling($size / $chunk)
$uri = 'https://huggingface.co/QuantFactory/Qwen2.5-Coder-7B-GGUF/resolve/16ba6b11abac189c8f28fa0ddfa5619c4243a0db/Qwen2.5-Coder-7B.Q4_K_M.gguf'
0..($n-1) | ForEach-Object -Parallel {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    $part = $_
    $start = [long]$part * $using:chunk
    $end = [Math]::Min($using:size-1, $start+$using:chunk-1)
    $dest = Join-Path $using:folder ('part{0:D4}' -f $part)
    $bytes = $end-$start+1
    if ((Test-Path -LiteralPath $dest) -and (Get-Item -LiteralPath $dest).Length -eq $bytes) { return }
    for ($attempt=0; $attempt -lt 4; $attempt++) {
        try {
            $url = $using:uri+'?download=true&offset='+$start+'&try='+$attempt
            $res = Invoke-WebRequest -Uri $url -Headers @{Range="bytes=$start-$end"} -OutFile ($dest+'.tmp') -PassThru -TimeoutSec 100
            if ($res.StatusCode -ne 206 -or [string]$res.Headers['Content-Range'] -ne "bytes $start-$end/$using:size" -or (Get-Item -LiteralPath ($dest+'.tmp')).Length -ne $bytes) {throw 'Invalid range response'}
            [IO.File]::Move(($dest+'.tmp'),$dest,$true)
            break
        } catch { if ($attempt -eq 3) { throw } }
    }
} -ThrottleLimit 6
$output = [IO.File]::Create($file+'.assembling')
try {
    for ($i=0; $i -lt $n; $i++) {
        $part = Join-Path $folder ('part{0:D4}' -f $i)
        $inputStream = [IO.File]::OpenRead($part)
        try { $inputStream.CopyTo($output) } finally { $inputStream.Close() }
    }
} finally { $output.Close() }
if ((Get-FileHash -LiteralPath ($file+'.assembling')).Hash -ne $hash) { throw 'Model SHA-256 mismatch' }
[IO.File]::Move(($file+'.assembling'),$file)
for ($i=0; $i -lt $n; $i++) {
    Remove-Item -LiteralPath (Join-Path $folder ('part{0:D4}' -f $i))
}
Write-Output ('Verified '+$file)
