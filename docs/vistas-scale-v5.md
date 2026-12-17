# 整图与混合尺度训练：以召回率为主

已完成 4/4 组；只有complete=true时本轮全部结束。

主指标：IoU≥0.5下最大二分图一对一匹配的类别无关候选召回率，候选按原始分数排序，阈值0.001，K=100/300/1000。不同类别重复框仍占预算；一框最多匹配一个GT。宏平均防止路灯实例主导；另报已见、未见宏召回和分类正确召回。AP仅辅助。

|组别|K100宏召回|K300宏召回|K1000宏召回|K1000微召回|已见宏召回|未见宏召回|AP50辅助|
|---|---:|---:|---:|---:|---:|---:|---:|
|vistas_scale_v5_prompt_full|58.27|72.78|83.33|76.66|85.24|80.27|22.17|
|vistas_scale_v5_prompt_mixed|58.97|72.76|82.67|76.07|83.60|81.18|22.05|
|vistas_scale_v5_full_full|56.04|67.46|69.98|69.19|75.49|61.18|19.46|
|vistas_scale_v5_full_mixed|60.02|71.95|76.82|78.79|82.40|67.91|25.79|

## 关键参数

|参数|设置|
|---|---|
|训练图/开发图|548/56，8已见/5未见|
|Epoch / Batch|30 / 1|
|提示学习率|0.0002|
|全参数参照网络学习率|0.00001|
|学习率衰减|线性降至初值10%|
|输入/切片/步长|960/1024/768|
|混合训练|50%整图＋50%均匀网格切片；相同更新次数|
|网络状态|prompt冻结；full训练所有可学习网络参数，DFL积分权重与BN运行统计固定|
|评测|真实全图＋切片，conf .001，NMS .7，每图1000候选|
|评测间隔|每5轮；固定末轮报告，不按AP选权重|

全参数参照用于已见类可训练性诊断，不能宣称保留开放词汇能力。混合训练包含空切片与所有正面积截断框；两种视图保持相同步数，但目标曝光数量不同。已有DS扩样评测代码实际缺少整图，旧报告不能作为本轮严格对照。固定56张开发集已被反复使用，正式validation未用。

每组run目录保留参数、每5轮checkpoint、召回预算曲线数据、固定4张整图和13个局部样本。VLM尚未接入，候选召回不是最终识别率。

![召回曲线](recall_curves.png)

## vistas_scale_v5_prompt_full
```json
{
  "manifest": {
    "categories": [
      "object--street-light",
      "object--junction-box",
      "object--trash-can",
      "object--fire-hydrant",
      "object--manhole",
      "object--catch-basin",
      "object--support--utility-pole",
      "object--sign--store",
      "object--cctv-camera",
      "object--bench",
      "object--mailbox",
      "object--bike-rack",
      "object--sign--information"
    ],
    "prompts": [
      "street light fixture",
      "electrical junction box",
      "trash can",
      "fire hydrant",
      "manhole cover",
      "storm drain",
      "utility pole",
      "store sign",
      "surveillance camera",
      "bench",
      "mailbox",
      "bicycle rack",
      "information sign"
    ],
    "mode": "prompt",
    "training_views": "full",
    "epochs": 30,
    "lr": 0.0002,
    "head_lr": null,
    "seed": 17,
    "image_size": 960,
    "batch": 1,
    "precision": "FP32",
    "train_selection": "160 images per seen class (SHA256 order, union), all annotated segments are seen classes, no crowd, excludes the fixed development images and byte-identical duplicates",
    "dev_selection": "the same 56 development images as runs/vistas_sweep_v2_highres",
    "official_validation_used": false
  },
  "optimizer": "AdamW",
  "optimizer_defaults": {
    "lr": 0.001,
    "betas": [
      0.9,
      0.999
    ],
    "eps": 1e-08,
    "weight_decay": 0,
    "amsgrad": false,
    "foreach": null,
    "maximize": false,
    "capturable": false,
    "differentiable": false,
    "fused": null
  },
  "param_groups": [
    {
      "lr": 0.0002,
      "names": [
        "seen_text_embeddings"
      ]
    }
  ],
  "loss_gains": {
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5
  },
  "scheduler": "linear decay 1.0 to 0.1 across 30 epochs",
  "warmup_steps": 0,
  "gradient_accumulation_steps": 1,
  "gradient_clip_norm": 10,
  "augmentation": "full or 50% full + 50% uniform grid 1024 crops; include all positive-area clipped boxes including truncated targets and empty crops; no color/flip augmentation",
  "num_workers": 0,
  "cpu_threads": 4,
  "cuda_memory_fraction": 0.6,
  "trainable_parameters": 4096,
  "frozen_detector_eval_mode": true,
  "BN_running_statistics": "frozen in both modes",
  "primary_metric": "one-to-one proposal R50 at K100/300/1000, score .001; seen/novel macro and micro; class-aware secondary",
  "checkpoint_sha256": "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
  "script_sha256": "4788ada8e04c694735870c28683e68f529816fd1cc2668741ee18c8a1806faea",
  "python": "3.11.5 | packaged by Anaconda, Inc. | (main, Sep 11 2023, 13:26:23) [MSC v.1916 64 bit (AMD64)]",
  "platform": "Windows-10-10.0.19045-SP0",
  "cuda_runtime": "12.1",
  "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU",
  "ultralytics": "8.3.93",
  "evaluation": {
    "imgsz": 960,
    "conf": 0.001,
    "nms_iou": 0.7,
    "max_det": 1000,
    "tile": 1024,
    "stride": 768
  },
  "checkpoint_selection": "last epoch; periodic development metrics are diagnostic, no early stopping"
}
```
## vistas_scale_v5_prompt_mixed
```json
{
  "manifest": {
    "categories": [
      "object--street-light",
      "object--junction-box",
      "object--trash-can",
      "object--fire-hydrant",
      "object--manhole",
      "object--catch-basin",
      "object--support--utility-pole",
      "object--sign--store",
      "object--cctv-camera",
      "object--bench",
      "object--mailbox",
      "object--bike-rack",
      "object--sign--information"
    ],
    "prompts": [
      "street light fixture",
      "electrical junction box",
      "trash can",
      "fire hydrant",
      "manhole cover",
      "storm drain",
      "utility pole",
      "store sign",
      "surveillance camera",
      "bench",
      "mailbox",
      "bicycle rack",
      "information sign"
    ],
    "mode": "prompt",
    "training_views": "mixed",
    "epochs": 30,
    "lr": 0.0002,
    "head_lr": null,
    "seed": 17,
    "image_size": 960,
    "batch": 1,
    "precision": "FP32",
    "train_selection": "160 images per seen class (SHA256 order, union), all annotated segments are seen classes, no crowd, excludes the fixed development images and byte-identical duplicates",
    "dev_selection": "the same 56 development images as runs/vistas_sweep_v2_highres",
    "official_validation_used": false
  },
  "optimizer": "AdamW",
  "optimizer_defaults": {
    "lr": 0.001,
    "betas": [
      0.9,
      0.999
    ],
    "eps": 1e-08,
    "weight_decay": 0,
    "amsgrad": false,
    "foreach": null,
    "maximize": false,
    "capturable": false,
    "differentiable": false,
    "fused": null
  },
  "param_groups": [
    {
      "lr": 0.0002,
      "names": [
        "seen_text_embeddings"
      ]
    }
  ],
  "loss_gains": {
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5
  },
  "scheduler": "linear decay 1.0 to 0.1 across 30 epochs",
  "warmup_steps": 0,
  "gradient_accumulation_steps": 1,
  "gradient_clip_norm": 10,
  "augmentation": "full or 50% full + 50% uniform grid 1024 crops; include all positive-area clipped boxes including truncated targets and empty crops; no color/flip augmentation",
  "num_workers": 0,
  "cpu_threads": 4,
  "cuda_memory_fraction": 0.6,
  "trainable_parameters": 4096,
  "frozen_detector_eval_mode": true,
  "BN_running_statistics": "frozen in both modes",
  "primary_metric": "one-to-one proposal R50 at K100/300/1000, score .001; seen/novel macro and micro; class-aware secondary",
  "checkpoint_sha256": "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
  "script_sha256": "27060e3132c55f663d09470cbac6e15798830a7ffeba8e376c1be261fffd46e0",
  "python": "3.11.5 | packaged by Anaconda, Inc. | (main, Sep 11 2023, 13:26:23) [MSC v.1916 64 bit (AMD64)]",
  "platform": "Windows-10-10.0.19045-SP0",
  "cuda_runtime": "12.1",
  "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU",
  "ultralytics": "8.3.93",
  "evaluation": {
    "imgsz": 960,
    "conf": 0.001,
    "nms_iou": 0.7,
    "max_det": 1000,
    "tile": 1024,
    "stride": 768
  },
  "checkpoint_selection": "last epoch; periodic development metrics are diagnostic, no early stopping"
}
```
## vistas_scale_v5_full_full
```json
{
  "manifest": {
    "categories": [
      "object--street-light",
      "object--junction-box",
      "object--trash-can",
      "object--fire-hydrant",
      "object--manhole",
      "object--catch-basin",
      "object--support--utility-pole",
      "object--sign--store",
      "object--cctv-camera",
      "object--bench",
      "object--mailbox",
      "object--bike-rack",
      "object--sign--information"
    ],
    "prompts": [
      "street light fixture",
      "electrical junction box",
      "trash can",
      "fire hydrant",
      "manhole cover",
      "storm drain",
      "utility pole",
      "store sign",
      "surveillance camera",
      "bench",
      "mailbox",
      "bicycle rack",
      "information sign"
    ],
    "mode": "full",
    "training_views": "full",
    "epochs": 30,
    "lr": 0.0002,
    "head_lr": 1e-05,
    "seed": 17,
    "image_size": 960,
    "batch": 1,
    "precision": "FP32",
    "train_selection": "160 images per seen class (SHA256 order, union), all annotated segments are seen classes, no crowd, excludes the fixed development images and byte-identical duplicates",
    "dev_selection": "the same 56 development images as runs/vistas_sweep_v2_highres",
    "official_validation_used": false
  },
  "optimizer": "AdamW",
  "optimizer_defaults": {
    "lr": 0.001,
    "betas": [
      0.9,
      0.999
    ],
    "eps": 1e-08,
    "weight_decay": 0,
    "amsgrad": false,
    "foreach": null,
    "maximize": false,
    "capturable": false,
    "differentiable": false,
    "fused": null
  },
  "param_groups": [
    {
      "lr": 0.0002,
      "names": [
        "seen_text_embeddings"
      ]
    },
    {
      "lr": 1e-05,
      "names": [
        "all_trainable_detector_parameters"
      ]
    }
  ],
  "loss_gains": {
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5
  },
  "scheduler": "linear decay 1.0 to 0.1 across 30 epochs",
  "warmup_steps": 0,
  "gradient_accumulation_steps": 1,
  "gradient_clip_norm": 10,
  "augmentation": "full or 50% full + 50% uniform grid 1024 crops; include all positive-area clipped boxes including truncated targets and empty crops; no color/flip augmentation",
  "num_workers": 0,
  "cpu_threads": 4,
  "cuda_memory_fraction": 0.6,
  "trainable_parameters": 12763960,
  "frozen_detector_eval_mode": false,
  "BN_running_statistics": "frozen in both modes",
  "primary_metric": "one-to-one proposal R50 at K100/300/1000, score .001; seen/novel macro and micro; class-aware secondary",
  "checkpoint_sha256": "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
  "script_sha256": "27060e3132c55f663d09470cbac6e15798830a7ffeba8e376c1be261fffd46e0",
  "python": "3.11.5 | packaged by Anaconda, Inc. | (main, Sep 11 2023, 13:26:23) [MSC v.1916 64 bit (AMD64)]",
  "platform": "Windows-10-10.0.19045-SP0",
  "cuda_runtime": "12.1",
  "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU",
  "ultralytics": "8.3.93",
  "evaluation": {
    "imgsz": 960,
    "conf": 0.001,
    "nms_iou": 0.7,
    "max_det": 1000,
    "tile": 1024,
    "stride": 768
  },
  "checkpoint_selection": "last epoch; periodic development metrics are diagnostic, no early stopping"
}
```
## vistas_scale_v5_full_mixed
```json
{
  "manifest": {
    "categories": [
      "object--street-light",
      "object--junction-box",
      "object--trash-can",
      "object--fire-hydrant",
      "object--manhole",
      "object--catch-basin",
      "object--support--utility-pole",
      "object--sign--store",
      "object--cctv-camera",
      "object--bench",
      "object--mailbox",
      "object--bike-rack",
      "object--sign--information"
    ],
    "prompts": [
      "street light fixture",
      "electrical junction box",
      "trash can",
      "fire hydrant",
      "manhole cover",
      "storm drain",
      "utility pole",
      "store sign",
      "surveillance camera",
      "bench",
      "mailbox",
      "bicycle rack",
      "information sign"
    ],
    "mode": "full",
    "training_views": "mixed",
    "epochs": 30,
    "lr": 0.0002,
    "head_lr": 1e-05,
    "seed": 17,
    "image_size": 960,
    "batch": 1,
    "precision": "FP32",
    "train_selection": "160 images per seen class (SHA256 order, union), all annotated segments are seen classes, no crowd, excludes the fixed development images and byte-identical duplicates",
    "dev_selection": "the same 56 development images as runs/vistas_sweep_v2_highres",
    "official_validation_used": false
  },
  "optimizer": "AdamW",
  "optimizer_defaults": {
    "lr": 0.001,
    "betas": [
      0.9,
      0.999
    ],
    "eps": 1e-08,
    "weight_decay": 0,
    "amsgrad": false,
    "foreach": null,
    "maximize": false,
    "capturable": false,
    "differentiable": false,
    "fused": null
  },
  "param_groups": [
    {
      "lr": 0.0002,
      "names": [
        "seen_text_embeddings"
      ]
    },
    {
      "lr": 1e-05,
      "names": [
        "all_trainable_detector_parameters"
      ]
    }
  ],
  "loss_gains": {
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5
  },
  "scheduler": "linear decay 1.0 to 0.1 across 30 epochs",
  "warmup_steps": 0,
  "gradient_accumulation_steps": 1,
  "gradient_clip_norm": 10,
  "augmentation": "full or 50% full + 50% uniform grid 1024 crops; include all positive-area clipped boxes including truncated targets and empty crops; no color/flip augmentation",
  "num_workers": 0,
  "cpu_threads": 4,
  "cuda_memory_fraction": 0.6,
  "trainable_parameters": 12763960,
  "frozen_detector_eval_mode": false,
  "BN_running_statistics": "frozen in both modes",
  "primary_metric": "one-to-one proposal R50 at K100/300/1000, score .001; seen/novel macro and micro; class-aware secondary",
  "checkpoint_sha256": "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792",
  "script_sha256": "27060e3132c55f663d09470cbac6e15798830a7ffeba8e376c1be261fffd46e0",
  "python": "3.11.5 | packaged by Anaconda, Inc. | (main, Sep 11 2023, 13:26:23) [MSC v.1916 64 bit (AMD64)]",
  "platform": "Windows-10-10.0.19045-SP0",
  "cuda_runtime": "12.1",
  "gpu": "NVIDIA GeForce RTX 3060 Laptop GPU",
  "ultralytics": "8.3.93",
  "evaluation": {
    "imgsz": 960,
    "conf": 0.001,
    "nms_iou": 0.7,
    "max_det": 1000,
    "tile": 1024,
    "stride": 768
  },
  "checkpoint_selection": "last epoch; periodic development metrics are diagnostic, no early stopping"
}
```