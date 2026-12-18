# Yomi 2 laptop launcher (docs/remote-workers.md): keeps this PC on the hub's build, as game workers or engine checks.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File launcher.ps1 -Hub <hub address>:7788 -Token T [-N 7] [-Root DIR]
#   powershell -NoProfile -ExecutionPolicy Bypass -File launcher.ps1 -Hub <hub address>:7788 -Token T -Role check [-Jobs 3]
#
# -Role worker (the default). Loop: ask the hub for its build id (GET /build); if <Root>\versions\<id> is missing,
# download GET /worker.zip, check it (complete, a zip, buildid.txt inside = the hub's id), unzip it there and keep the
# last 2 versions; run that version's `Yomi.Headless.exe remote-workers`. It exits with code 3 when the hub refuses it
# as a different build (a publish), and the loop fetches the new one; with code 5 when the hub serves downloads only
# (WORKERS=off), and the loop asks again in 10 minutes. Hub unreachable or workers exited: wait (5 s doubling up to
# 60 s) and loop. A newer launcher inside a downloaded build replaces this file and takes over. Log: <Root>\launcher.log.
# With an NVIDIA GPU (and -Mode auto or gpu) it also downloads the hub's CUDA DLL package once (GET /cuda, /cuda.zip)
# to <Root>\cuda\<id>, so the workers play whole jobs on this GPU (GPU host); without one, every move goes to the hub.
#
# -Role check: never joins the hub as a worker. For each new hub build it downloads the worker zip and the engine
# check package (GET /check.zip: the same source built against the game's own rules DLL) and checks that the build
# the training uses plays exactly like the game: on fresh random seeds it compares per-game state digests
# (`enginebench --digestout`) of random games (rand), games against the built-in AI (ai: the engine's AI on both
# sides) and games against our port of the AI on the source engine versus the game's AI on the game's DLL (prod: what
# training plays), and runs `aicheck` in the DLL build (the ported Hard AI's moves against the game's). A first,
# larger batch runs for each new build, then smaller rounds on new random seeds keep going between publishes, all at
# Idle priority, -Jobs processes at a time. For a game whose digests differ it replays that seed move by move
# (`enginebench --moveout`) to find the first move where the two builds part. Reports (JSON: build, seeds checked,
# mismatches with seed and first differing move, errors) go to the hub (POST /report, kept in data\laptop-checks on
# the hub machine): the new-build batch at once, background rounds every 30 minutes, any mismatch or failed check at once.
# With no hub up it keeps checking the newest build it has and keeps reports in <Root>\reports\pending until a hub
# takes them. Mismatches are also written to <Root>\MISMATCHES.log. -Scale multiplies the games per round (the
# new-build batch: 5000 random games, 600 against the AI and 600 aicheck games; background rounds a fifth of that).
param(
    [Parameter(Mandatory = $true)][string]$Hub,
    [Parameter(Mandatory = $true)][string]$Token,
    [int]$N = 7,
    [string]$Root = "",
    [ValidateSet("auto", "gpu", "cpu")][string]$Mode = "auto",
    [ValidateSet("worker", "check")][string]$Role = "worker",
    [int]$Jobs = 3,
    [int]$PauseSec = 30,
    [double]$Scale = 1
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Self = $PSCommandPath
if (-not $Root) { $Root = Split-Path -Parent $Self }
$Versions = Join-Path $Root "versions"
$LogFile = Join-Path $Root "launcher.log"
New-Item -ItemType Directory -Force $Versions | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$Base = "http://$Hub"
$Q = "token=" + [Uri]::EscapeDataString($Token)

function Write-Log([string]$m) {
    $line = "{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $m
    Write-Host "launcher: $line"
    try {
        if ((Test-Path $LogFile) -and (Get-Item $LogFile).Length -gt 1MB) { Move-Item -Force $LogFile "$LogFile.old" }
        Add-Content -Path $LogFile -Value $line -Encoding UTF8
    } catch { }
}

function Get-HubText([string]$path) {
    $wc = New-Object System.Net.WebClient
    try { return $wc.DownloadString("$Base$path`?$Q").Trim() } finally { $wc.Dispose() }
}

# The CUDA DLL folder for GPU play (downloaded once per CUDA package), or "" (no NVIDIA GPU, or none to be had).
function Get-Cuda {
    if ($Mode -eq "cpu") { return "" }
    try {
        $gpus = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match "NVIDIA" })
        if ($gpus.Count -eq 0) { return "" }
        $cid = Get-HubText "/cuda"
        if ($cid -notmatch '^[0-9A-Fa-f]{12}$') { throw "the hub answered /cuda with '$cid'" }
        $cdir = Join-Path $Root "cuda\$cid"
        if (Test-Path (Join-Path $cdir "cudaid.txt")) { return $cdir }
        $zip = Join-Path $Root "cuda.zip"
        $tmp = "$cdir.tmp"
        Write-Log "downloading the CUDA DLLs ($cid, about 500 MB, once) for $($gpus[0].Name)"
        $t0 = Get-Date
        $wc = New-Object System.Net.WebClient
        try {
            $wc.DownloadFile("$Base/cuda.zip?$Q", $zip)
            $want = [int64]$wc.ResponseHeaders["Content-Length"]
        } finally { $wc.Dispose() }
        $got = (Get-Item $zip).Length
        if ($want -le 0 -or $got -ne $want) { throw "CUDA download incomplete: $got of $want bytes" }
        if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $tmp)
        if ((Get-Content (Join-Path $tmp "cudaid.txt")).Trim() -ne $cid) { throw "the CUDA package is not $cid" }
        if (Test-Path $cdir) { Remove-Item -Recurse -Force $cdir }
        Rename-Item $tmp $cid
        Remove-Item -Force -ErrorAction SilentlyContinue $zip
        Get-ChildItem -Directory (Join-Path $Root "cuda") | Where-Object { $_.Name -ne $cid } |
            ForEach-Object { try { Remove-Item -Recurse -Force $_.FullName } catch { } }
        Write-Log ("installed the CUDA DLLs in {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds)
        return $cdir
    } catch {
        Write-Log "no GPU play this time: $($_.Exception.Message)"
        return ""
    }
}

# Downloads GET $path (a zip whose $prefix/buildid.txt must say $id and which must hold $prefix/Yomi.Headless.exe)
# and unzips it to $dest (a folder that then holds $prefix). Returns the zip's size in bytes.
function Get-BuildZip([string]$path, [string]$id, [string]$prefix, [string]$dest) {
    $zip = Join-Path $Root "download.zip"
    Remove-Item -Force -ErrorAction SilentlyContinue $zip
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
    $wc = New-Object System.Net.WebClient
    try {
        $wc.DownloadFile("$Base$path`?$Q", $zip)
        $want = [int64]$wc.ResponseHeaders["Content-Length"]
        $hdr = $wc.ResponseHeaders["X-Yomi-Build"]
    } finally { $wc.Dispose() }
    $got = (Get-Item $zip).Length
    if ($want -le 0 -or $got -ne $want) { throw "download of $path incomplete: $got of $want bytes" }
    if ($hdr -ne $id) { throw "the hub sent build $hdr, not $id (a publish meanwhile?)" }
    $a = [System.IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $e = $a.GetEntry("$prefix/buildid.txt")
        if (-not $e) { throw "no $prefix/buildid.txt in the zip" }
        $r = New-Object System.IO.StreamReader($e.Open())
        try { $inside = $r.ReadToEnd().Trim() } finally { $r.Dispose() }
        if ($inside -ne $id) { throw "the zip is build $inside, the hub's is $id" }
        if (-not $a.GetEntry("$prefix/Yomi.Headless.exe")) { throw "no $prefix/Yomi.Headless.exe in the zip" }
    } finally { $a.Dispose() }
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $dest)
    Remove-Item -Force -ErrorAction SilentlyContinue $zip
    return $got
}

function Test-Installed([string]$id) {
    $ok = Test-Path (Join-Path $Versions "$id\yomi-worker\Yomi.Headless.exe")
    if ($Role -eq "check") { $ok = $ok -and (Test-Path (Join-Path $Versions "$id\yomi-check\Yomi.Headless.exe")) }
    return $ok
}

# Downloads and checks the hub's zip(s) for build $id, unzips them to versions\$id. Returns $true when installed.
function Install-Build([string]$id) {
    $dest = Join-Path $Versions $id
    Write-Log "downloading build $id from $Hub"
    $t0 = Get-Date
    $got = 0
    if (-not (Test-Path (Join-Path $dest "yomi-worker\Yomi.Headless.exe"))) {
        $tmp = Join-Path $Versions "$id.tmp"
        $got += Get-BuildZip "/worker.zip" $id "yomi-worker" $tmp
        if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }   # an incomplete earlier install
        Rename-Item $tmp $id
    }
    if ($Role -eq "check" -and -not (Test-Path (Join-Path $dest "yomi-check\Yomi.Headless.exe"))) {
        $tmp = Join-Path $Versions "$id.chk.tmp"
        $got += Get-BuildZip "/check.zip" $id "yomi-check" $tmp
        $cdest = Join-Path $dest "yomi-check"
        if (Test-Path $cdest) { Remove-Item -Recurse -Force $cdest }
        Move-Item (Join-Path $tmp "yomi-check") $cdest
        Remove-Item -Recurse -Force $tmp
    }
    Write-Log ("installed build {0} ({1:N0} MB in {2:N0} s)" -f $id, ($got / 1MB), ((Get-Date) - $t0).TotalSeconds)
    (Get-Item $dest).LastWriteTime = Get-Date
    # keep the last 2 versions
    Get-ChildItem -Directory $Versions | Where-Object { $_.Name -ne $id } | Sort-Object LastWriteTime -Descending |
        Select-Object -Skip 1 | ForEach-Object {
            try { Remove-Item -Recurse -Force $_.FullName; Write-Log "removed old build $($_.Name)" } catch { }
        }
    # a newer launcher in the build: replace this one and hand over to it
    $new = Join-Path $Versions "$id\yomi-worker\launcher.ps1"
    if ((Test-Path $new) -and $Self -and (Test-Path $Self) -and
        ((Get-FileHash $new).Hash -ne (Get-FileHash $Self).Hash)) {
        Copy-Item -Force $new $Self
        Write-Log "launcher updated from build $id; restarting it"
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Self -Hub $Hub -Token $Token -N $N -Root $Root -Mode $Mode -Role $Role -Jobs $Jobs -PauseSec $PauseSec -Scale $Scale
        exit $LASTEXITCODE
    }
    return $true
}

# ---------------------------------------------------------------------------------------------------- -Role check

$Reports = Join-Path $Root "reports"
$Pending = Join-Path $Reports "pending"
$Sent = Join-Path $Reports "sent"
$Work = Join-Path $Root "check-tmp"

# Runs the jobs (each @{name; exe; args; out}) at Idle priority, $Jobs at a time. Adds .code to each.
function Invoke-Jobs($list) {
    $running = New-Object System.Collections.ArrayList
    foreach ($j in $list) {
        while ($running.Count -ge [Math]::Max(1, $script:Jobs)) {
            Start-Sleep -Milliseconds 300
            foreach ($r in @($running)) { if ($r.p.HasExited) { $r.job.code = $r.p.ExitCode; $running.Remove($r) } }
        }
        $p = Start-Process -FilePath $j.exe -ArgumentList $j.args -WorkingDirectory (Split-Path -Parent $j.exe) `
            -RedirectStandardOutput $j.out -RedirectStandardError "$($j.out).err" -NoNewWindow -PassThru
        $null = $p.Handle   # keeps the exit code readable (Windows PowerShell)
        try { $p.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::Idle } catch { }
        [void]$running.Add(@{ p = $p; job = $j })
    }
    while ($running.Count -gt 0) {
        Start-Sleep -Milliseconds 300
        foreach ($r in @($running)) { if ($r.p.HasExited) { $r.job.code = $r.p.ExitCode; $running.Remove($r) } }
    }
}

function Read-Digests([string]$f) {
    $h = @{}
    if (Test-Path $f) { foreach ($l in [IO.File]::ReadAllLines($f)) { $x = $l.Split(' '); if ($x.Count -eq 2) { $h[$x[0]] = $x[1] } } }
    return $h
}

# The first move where the two builds part on one seed: replays it in both with --moveout.
function Find-FirstDiff([string]$set, [string]$seed, [string]$ref, [string]$test, [string]$refFlags, [string]$testFlags) {
    $fr = Join-Path $Work "mv-$set-$seed-ref.txt"; $ft = Join-Path $Work "mv-$set-$seed-test.txt"
    $list = @(
        @{ name = "ref"; exe = $ref; args = "enginebench --games 1 --seed $seed $refFlags --moveout `"$fr`""; out = "$fr.out" },
        @{ name = "test"; exe = $test; args = "enginebench --games 1 --seed $seed $testFlags --moveout `"$ft`""; out = "$ft.out" })
    Invoke-Jobs $list
    $m = @{ set = $set; seed = [long]$seed }
    if (-not (Test-Path $fr) -or -not (Test-Path $ft)) { $m.first_diff = "replay failed (exit codes $($list[0].code), $($list[1].code))"; return $m }
    $a = [IO.File]::ReadAllLines($fr); $b = [IO.File]::ReadAllLines($ft)
    $n = [Math]::Min($a.Count, $b.Count)
    for ($i = 0; $i -lt $n; $i++) {
        if ($a[$i] -ne $b[$i]) {
            # "seed move actor phase 'move' hash": the move index, then what each build did and the state it got
            $m.move = $i; $m.ref = $a[$i]; $m.test = $b[$i]
            if ($i -gt 0) { $m.before = $a[$i - 1] }
            return $m
        }
    }
    if ($a.Count -ne $b.Count) {
        $m.move = $n; $m.ref = $(if ($a.Count -gt $n) { $a[$n] } else { "(game over)" }); $m.test = $(if ($b.Count -gt $n) { $b[$n] } else { "(game over)" })
    } else { $m.first_diff = "the move by move replay agrees (the digest differs only in the batch run)" }
    return $m
}

# One round of checks on build $id; returns a report hashtable.
function Invoke-CheckRound([string]$id, [bool]$big) {
    $test = Join-Path $Versions "$id\yomi-worker\Yomi.Headless.exe"
    $ref = Join-Path $Versions "$id\yomi-check\Yomi.Headless.exe"
    if (Test-Path $Work) { Remove-Item -Recurse -Force $Work }
    New-Item -ItemType Directory -Force $Work | Out-Null
    if ($big) { $gR = 5000; $gA = 600; $gC = 600 } else { $gR = 1000; $gA = 120; $gC = 120 }
    $gR = [Math]::Max(1, [int]($gR * $Scale)); $gA = [Math]::Max(1, [int]($gA * $Scale)); $gC = [Math]::Max(1, [int]($gC * $Scale))
    $sR = Get-Random -Minimum 1000000 -Maximum 2000000000
    $sA = Get-Random -Minimum 1000000 -Maximum 2000000000
    $sC = Get-Random -Minimum 1000000 -Maximum 2000000000
    $t0 = Get-Date
    function D([string]$n) { return Join-Path $Work "$n.txt" }
    $list = @(
        @{ name = "aicheck"; exe = $ref; args = "aicheck --games $gC --seed $sC"; out = (D "aicheck.out") },
        @{ name = "ai-ref"; exe = $ref; args = "enginebench --games $gA --seed $sA --ai --digestout `"$(D 'ai-ref')`""; out = (D "ai-ref.out") },
        @{ name = "ai-test"; exe = $test; args = "enginebench --games $gA --seed $sA --ai --digestout `"$(D 'ai-test')`""; out = (D "ai-test.out") },
        @{ name = "prod-test"; exe = $test; args = "enginebench --games $gA --seed $sA --ai --fastai --digestout `"$(D 'prod-test')`""; out = (D "prod-test.out") },
        @{ name = "rand-ref"; exe = $ref; args = "enginebench --games $gR --seed $sR --digestout `"$(D 'rand-ref')`""; out = (D "rand-ref.out") },
        @{ name = "rand-test"; exe = $test; args = "enginebench --games $gR --seed $sR --digestout `"$(D 'rand-test')`""; out = (D "rand-test.out") })
    Invoke-Jobs $list
    $errors = New-Object System.Collections.ArrayList
    $mism = New-Object System.Collections.ArrayList
    foreach ($j in $list) {
        $bad = if ($j.name -eq "aicheck") { $j.code -ne 0 -and $j.code -ne 1 } else { $j.code -ne 0 }
        if ($bad) {
            $tail = ""
            if (Test-Path "$($j.out).err") { $tail = ((Get-Content "$($j.out).err" -Tail 3) -join " | ") }
            [void]$errors.Add(@{ check = $j.name; exit = $j.code; stderr = $tail })
        }
    }
    $sets = New-Object System.Collections.ArrayList
    foreach ($c in @(
            @{ set = "rand"; a = "rand-ref"; b = "rand-test"; games = $gR; seed = $sR; rf = ""; tf = "" },
            @{ set = "ai"; a = "ai-ref"; b = "ai-test"; games = $gA; seed = $sA; rf = "--ai"; tf = "--ai" },
            @{ set = "prod"; a = "ai-ref"; b = "prod-test"; games = $gA; seed = $sA; rf = "--ai"; tf = "--ai --fastai" })) {
        $x = Read-Digests (D $c.a); $y = Read-Digests (D $c.b)
        $diff = @()
        if ($x.Count -gt 0 -or $y.Count -gt 0) {
            $diff = @($x.Keys + $y.Keys | Sort-Object -Unique | Where-Object { $x[$_] -ne $y[$_] } | Sort-Object { [long]$_ })
        }
        [void]$sets.Add(@{ name = $c.set; games = $c.games; seed = $c.seed; compared = [Math]::Min($x.Count, $y.Count); differ = $diff.Count })
        foreach ($s in ($diff | Select-Object -First 3)) { [void]$mism.Add((Find-FirstDiff $c.set $s $ref $test $c.rf $c.tf)) }
        if ($diff.Count -gt 3) { [void]$mism.Add(@{ set = $c.set; more = $diff.Count - 3; seeds = @($diff | Select-Object -Skip 3 -First 20 | ForEach-Object { [long]$_ }) }) }
    }
    # aicheck: "game G move I phase P actor A: dll 'x' ours 'y'" lines and "N games, M AI decisions (...), D differ"
    $ac = @{ name = "aicheck"; games = $gC; seed = $sC; compared = 0; differ = 0 }
    if (Test-Path (D "aicheck.out")) {
        foreach ($l in [IO.File]::ReadAllLines((D "aicheck.out"))) {
            if ($l -match "^game (\d+) move (\d+) phase (\S+) actor (\d+): dll '(.*)' ours '(.*)'$") {
                if ($mism.Count -lt 30) { [void]$mism.Add(@{ set = "aicheck"; seed = [long]$sC + [long]$Matches[1]; move = [int]$Matches[2]; phase = $Matches[3]; actor = [int]$Matches[4]; ref = $Matches[5]; test = $Matches[6] }) }
            } elseif ($l -match "^(\d+) games, (\d+) AI decisions.*, (\d+) differ") {
                $ac.compared = [int]$Matches[1]; $ac.decisions = [long]$Matches[2]; $ac.differ = [int]$Matches[3]
            }
        }
    }
    [void]$sets.Add($ac)
    $seedsChecked = 0; foreach ($s in $sets) { $seedsChecked += $s.compared }
    return @{
        host = $env:COMPUTERNAME; role = "check"; build = $id; kind = $(if ($big) { "new build" } else { "background" })
        started = $t0.ToString("yyyy-MM-dd HH:mm:ss"); seconds = [int]((Get-Date) - $t0).TotalSeconds; rounds = 1
        seeds_checked = $seedsChecked; sets = @($sets); mismatches = @($mism); errors = @($errors)
    }
}

# Folds round $r into the running background report $a (same build).
function Merge-Report($a, $r) {
    if (-not $a) { return $r }
    $a.rounds += $r.rounds; $a.seconds += $r.seconds; $a.seeds_checked += $r.seeds_checked
    foreach ($s in $r.sets) {
        $t = $a.sets | Where-Object { $_.name -eq $s.name } | Select-Object -First 1
        if ($t) { $t.games += $s.games; $t.compared += $s.compared; $t.differ += $s.differ; $t.seed = "several" } else { $a.sets += $s }
    }
    $a.mismatches = @($a.mismatches + $r.mismatches)
    $a.errors = @($a.errors + $r.errors)
    return $a
}

function Save-Report($r) {
    New-Item -ItemType Directory -Force $Pending | Out-Null
    $r.ended = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $f = Join-Path $Pending ("{0:yyyyMMdd-HHmmss}-{1}.json" -f (Get-Date), $r.build)
    [IO.File]::WriteAllText($f, ($r | ConvertTo-Json -Depth 8 -Compress), (New-Object System.Text.UTF8Encoding($false)))
    $bad = @($r.mismatches).Count
    $line = "checked build {0} ({1}, {2} rounds): {3} seeds, {4} mismatches, {5} failed checks" -f $r.build, $r.kind, $r.rounds, $r.seeds_checked, $bad, @($r.errors).Count
    Write-Log $line
    if ($bad -gt 0) {
        $msg = "!!!!! ENGINE MISMATCH on build $($r.build): " + (($r.mismatches | Select-Object -First 3 | ForEach-Object { $_ | ConvertTo-Json -Compress -Depth 4 }) -join " ; ")
        Write-Log $msg
        Write-Host $msg -ForegroundColor Red
        try { Add-Content -Path (Join-Path $Root "MISMATCHES.log") -Value ("{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $msg) -Encoding UTF8 } catch { }
    }
}

# Sends the pending reports, oldest first; stops at the first that the hub does not take (no hub up).
function Send-Pending {
    if (-not (Test-Path $Pending)) { return }
    New-Item -ItemType Directory -Force $Sent | Out-Null
    foreach ($f in (Get-ChildItem $Pending -Filter *.json | Sort-Object Name)) {
        $wc = New-Object System.Net.WebClient
        try {
            $wc.Encoding = [System.Text.Encoding]::UTF8
            $wc.Headers.Add("Content-Type", "application/json")
            [void]$wc.UploadString("$Base/report?$Q", "POST", [IO.File]::ReadAllText($f.FullName))
            Move-Item -Force $f.FullName (Join-Path $Sent $f.Name)
        } catch {
            return
        } finally { $wc.Dispose() }
    }
    Get-ChildItem $Sent -Filter *.json | Sort-Object Name -Descending | Select-Object -Skip 200 |
        ForEach-Object { Remove-Item -Force $_.FullName -ErrorAction SilentlyContinue }
}

function Invoke-CheckLoop {
    Write-Log "started (engine checks): hub $Hub, $Jobs processes at Idle priority, root $Root"
    $current = ""; $agg = $null; $lastSent = Get-Date; $lastErr = ""; $wait = 5
    while ($true) {
        try {
            $id = Get-HubText "/build"
            if ($id -notmatch '^[0-9A-Fa-f]{16}$') { throw "the hub answered /build with '$id'" }
            if (-not (Test-Installed $id)) { Install-Build $id | Out-Null }
            if ($id -ne $current) {
                if ($agg) { Save-Report $agg; $agg = $null }
                Write-Log "checking build $id"
                $current = $id
            }
            $lastErr = ""
        } catch {
            $m = $_.Exception.Message
            if ($m -ne $lastErr) { Write-Log "hub ${Hub}: $m$(if ($current) { "; checking build $current meanwhile" })" }
            $lastErr = $m
        }
        if (-not $current) {
            # no hub yet: the newest build already here, if any
            $have = Get-ChildItem -Directory $Versions | Where-Object { $_.Name -match '^[0-9A-Fa-f]{16}$' -and (Test-Installed $_.Name) } |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($have) { $current = $have.Name; Write-Log "checking build $current (installed earlier)" }
        }
        if (-not $current) { Start-Sleep -Seconds $wait; $wait = [Math]::Min(60, $wait * 2); continue }
        $wait = 5
        $mark = Join-Path $Versions "$current\new-build-checked.txt"
        $big = -not (Test-Path $mark)
        try {
            $r = Invoke-CheckRound $current $big
            if ($big) {
                Save-Report $r
                Set-Content -Path $mark -Value (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
            } else {
                $agg = Merge-Report $agg $r
                if (@($r.mismatches).Count -gt 0 -or @($r.errors).Count -gt 0 -or ((Get-Date) - $lastSent).TotalMinutes -ge 30) {
                    Save-Report $agg; $agg = $null; $lastSent = Get-Date
                }
            }
        } catch {
            Write-Log "check round on build ${current} failed: $($_.Exception.Message) ($($_.InvocationInfo.PositionMessage -replace '\s+', ' '))"
            if (-not (Test-Installed $current)) { $current = "" }
        }
        Send-Pending
        Start-Sleep -Seconds $PauseSec
    }
}

if ($Role -eq "check") { Invoke-CheckLoop; exit 0 }

# --------------------------------------------------------------------------------------------------- -Role worker

Write-Log "started: hub $Hub, $N workers, root $Root"
$wait = 5
$lastRefused = ""
while ($true) {
    try {
        $id = Get-HubText "/build"
        if ($id -notmatch '^[0-9A-Fa-f]{16}$') { throw "the hub answered /build with '$id'" }
        $dir = Join-Path $Versions $id
        if (-not (Test-Installed $id)) { Install-Build $id | Out-Null }
        if ($lastRefused -eq $id) {
            # this very build was refused last time: the hub's id and its zip's disagree; do not spin
            Write-Log "build $id was refused by the hub last time; waiting $wait s"
            $lastRefused = ""
            throw "refused"
        }
        (Get-Item $dir).LastWriteTime = Get-Date
        $cuda = Get-Cuda
        if ($cuda) { $env:YOMI_CUDA_DIR = $cuda } else { Remove-Item Env:YOMI_CUDA_DIR -ErrorAction SilentlyContinue }
        Write-Log "running build $id ($N workers)"
        $t0 = Get-Date
        & (Join-Path $dir "yomi-worker\Yomi.Headless.exe") remote-workers --hub $Hub --token $Token --n $N --mode $(if ($cuda) { $Mode } else { "cpu" })
        $code = $LASTEXITCODE
        Write-Log "workers exited with code $code after $([int]((Get-Date) - $t0).TotalSeconds) s"
        if ($code -eq 3) {
            # the hub runs another build: look again at once
            if (((Get-Date) - $t0).TotalSeconds -lt 30) { $lastRefused = $id }
            $wait = 5
            continue
        }
        if ($code -eq 5) {
            # the hub serves downloads only (WORKERS=off): it takes no workers until that changes
            Write-Log "the hub takes no remote workers (serve-only); asking again in 10 minutes"
            $wait = 5
            Start-Sleep -Seconds 600
            continue
        }
    } catch {
        if ($_.Exception.Message -ne "refused") { Write-Log "hub ${Hub}: $($_.Exception.Message); retrying in $wait s" }
    }
    Start-Sleep -Seconds $wait
    $wait = [Math]::Min(60, $wait * 2)
}
