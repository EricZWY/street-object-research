$w='E:\CodexWorkspace\StreetObject_DataPlan'
$ErrorActionPreference='Stop'
foreach($mode in @('prompt','full')){
 foreach($views in @('full','mixed')){
  $name="vistas_scale_v5_${mode}_${views}"
  $exit=Join-Path $w "runs\console_logs\$name.exit.txt"
  if(Test-Path -LiteralPath $exit){throw "Existing run $name"}
  Start-Process powershell.exe -ArgumentList @('-NoExit','-ExecutionPolicy','Bypass','-File',(Join-Path $w 'scripts\Start-ScaleRecall-v5.ps1'),'-Mode',$mode,'-Views',$views,'-RunName',$name)
  Write-Output "START $name"
  while(-not(Test-Path -LiteralPath $exit)){Start-Sleep -Seconds 3}
  if((Get-Content -LiteralPath $exit).Trim() -ne '0'){throw "FAILED $name"}
  & 'D:\Anaconda\envs\pytorch\python.exe' (Join-Path $w 'scripts\summarize_scale_v5.py') --workspace $w
  Write-Output "DONE $name"
 }
}
Write-Output 'ALL FOUR COMPLETED'
