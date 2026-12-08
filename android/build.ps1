param(
    [string]$Sdk = $env:ANDROID_HOME,
    [string]$Jdk = $env:JAVA_HOME,
    [string]$Output = 'lingbot-map-debug.apk'
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = Split-Path $PSScriptRoot
$work = Join-Path $repo '.tooling/android-app'
if (-not $Sdk) {
    $profileDir = [Environment]::GetFolderPath('UserProfile')
    $Sdk = Join-Path $profileDir 'AppData/Local/Android/Sdk'
}
$buildTools = Join-Path $Sdk 'build-tools/36.0.0'
$platform = Join-Path $Sdk 'platforms/android-35/android.jar'
if (-not $Jdk) {
    $Jdk = @('C:/Program Files/Android/Android Studio/jbr', 'C:/Program Files/Android/Android Studio1/jbr') |
        Where-Object { Test-Path (Join-Path $_ 'bin/javac.exe') } | Select-Object -First 1
}
if (-not $Jdk -or -not (Test-Path $platform)) {
    throw 'A JDK with javac, Android SDK 35, and build-tools 36.0.0 are required.'
}
$env:JAVA_HOME = $Jdk
New-Item -ItemType Directory -Force $work | Out-Null
$classes = Join-Path $work 'classes.jar'
$dex = Join-Path $work 'dex'
New-Item -ItemType Directory -Force $dex | Out-Null
$compiled = Join-Path $work 'classes'
New-Item -ItemType Directory -Force $compiled | Out-Null
$vendor = Join-Path $work 'runtime'
New-Item -ItemType Directory -Force $vendor | Out-Null
$native = Join-Path $vendor 'lib'
$executorchAar = Join-Path $repo '.tooling/executorch-vulkan.aar'
$fbjniAar = Join-Path $repo '.tooling/fbjni.aar'
$nativeLoader = Join-Path $repo '.tooling/nativeloader.jar'
$kotlin = Get-ChildItem (Join-Path ([Environment]::GetFolderPath('UserProfile')) '.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/kotlin-stdlib/2.2.0') 
$stdlib = ($kotlin | Get-ChildItem -Filter 'kotlin-stdlib-2.2.0.jar' -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
$etClasses = Join-Path $vendor 'executorch.jar'
$fbjniClasses = Join-Path $vendor 'fbjni.jar'
function Copy-AarEntry($Archive, $Member, $Destination) {
    $zip = [IO.Compression.ZipFile]::OpenRead($Archive)
    try {
        $entry = $zip.GetEntry($Member)
        if (-not $entry) { throw "File missing from the AAR: $Member" }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $Destination, $true)
    } finally {
        $zip.Dispose()
    }
}
Copy-AarEntry $executorchAar 'classes.jar' $etClasses
Copy-AarEntry $fbjniAar 'classes.jar' $fbjniClasses
foreach ($abi in @('arm64-v8a', 'x86_64')) {
    $folder = Join-Path $native $abi
    New-Item -ItemType Directory -Force $folder | Out-Null
    Copy-AarEntry $executorchAar "jni/$abi/libexecutorch.so" (Join-Path $folder 'libexecutorch.so')
    foreach ($library in @('libfbjni.so', 'libc++_shared.so')) {
        Copy-AarEntry $fbjniAar "jni/$abi/$library" (Join-Path $folder $library)
    }
    if ($abi -eq 'arm64-v8a') {
        $validatedCxx = Join-Path $repo 'vulkan/runtime-arm64/libc++_shared.so'
        Copy-Item -LiteralPath $validatedCxx -Destination (Join-Path $folder 'libc++_shared.so') -Force
    }
}
$runtime = @($etClasses, $fbjniClasses, $nativeLoader, $stdlib)
if ($runtime.Where({-not $_ -or -not (Test-Path -LiteralPath $_)}).Length) {
    throw 'Missing Vulkan runtime Java dependencies.'
}
$source = @(Get-ChildItem (Join-Path $PSScriptRoot 'src') -Filter '*.java' | ForEach-Object FullName)
& "$Jdk/bin/javac.exe" --release 8 -cp ((@($platform) + $runtime) -join ';') -d $compiled @source
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "$Jdk/bin/jar.exe" cf $classes -C $compiled .
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "$buildTools/d8.bat" --min-api 29 --lib $platform --output $dex $classes @runtime
if ($LASTEXITCODE) { exit $LASTEXITCODE }

$res = Join-Path $work 'res.zip'
$unsigned = Join-Path $work 'unsigned.apk'
$aligned = Join-Path $work 'aligned.apk'
$apk = Join-Path $repo $Output
$assets = Join-Path $work 'assets'
New-Item -ItemType Directory -Force $assets | Out-Null
Copy-Item -LiteralPath (Join-Path $repo 'notebooks/lingbot-gpu.ipynb') -Destination $assets -Force
& "$buildTools/aapt2.exe" compile --dir (Join-Path $PSScriptRoot 'res') -o $res
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "$buildTools/aapt2.exe" link -I $platform --manifest (Join-Path $PSScriptRoot 'AndroidManifest.xml') -A $assets -o $unsigned $res
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "$Jdk/bin/jar.exe" uf $unsigned -C $dex classes.dex
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "$Jdk/bin/jar.exe" uf $unsigned -C $vendor lib
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "$buildTools/zipalign.exe" -f -p 4 $unsigned $aligned
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$key = Join-Path $work 'debug.keystore'
if (-not (Test-Path $key)) {
    $keyArgs = @('-genkeypair', '-keystore', $key, '-storepass', 'android', '-keypass', 'android',
        '-alias', 'androiddebugkey', '-dname', 'CN=Android Debug', '-keyalg', 'RSA', '-keysize', '2048', '-validity', '10000')
    & "$Jdk/bin/keytool.exe" @keyArgs
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& "$buildTools/apksigner.bat" sign --ks $key --ks-pass pass:android --out $apk $aligned
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& "$buildTools/apksigner.bat" verify $apk
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Write-Output $apk
