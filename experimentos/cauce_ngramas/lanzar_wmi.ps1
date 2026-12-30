$cmd = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Users\pksiam\mg_prueba\repo\experimentos\cauce_ngramas\vigilante_cauce.ps1'
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd }
Write-Output "RETURN=$($res.ReturnValue) PID=$($res.ProcessId)"
