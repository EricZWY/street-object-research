param([string]$Mode='prompt',[string]$Views='full',[int]$Epochs=30,[int]$SmokeSteps=0,[string]$RunName)
$w='E:\CodexWorkspace\StreetObject_DataPlan'
$Host.UI.RawUI.WindowTitle="Recall experiment $RunName"
& 'D:\Anaconda\envs\pytorch\python.exe' -u (Join-Path $w 'scripts\train_scale_recall_v5.py') --workspace $w --run-name $RunName --mode $Mode --views $Views --epochs $Epochs --lr 0.0002 --head-lr 0.00001 --eval-every 5 --reuse-split (Join-Path $w 'runs_ds\prepare_split_c160_ds') --smoke-steps $SmokeSteps 2>&1 | Tee-Object -FilePath (Join-Path $w "runs\console_logs\$RunName.log")
$rc=$LASTEXITCODE
Set-Content -LiteralPath (Join-Path $w "runs\console_logs\$RunName.exit.txt") $rc
Write-Host "FINISHED exit=$rc" -ForegroundColor Cyan
